import argparse
import csv
import json
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from core import EMA, GaussianDiffusion, MiniUNet, count_parameters
from train.sample import save_image_grid


def get_device_info(device: torch.device) -> str:
    if device.type == "cuda":
        return f"CUDA ({torch.cuda.get_device_name(device)})"
    return f"CPU ({platform.processor() or platform.machine()})"


def resolve_data_dir(data_dir: str) -> Path:
    """
    解析 MNIST 数据目录：
    1) 若用户显式指定目录，或当前项目的 ./data/MNIST 已存在，则直接使用；
    2) 否则依次检查共享目录 ../_shared/datasets 与同级目录 ../mini-ddpm-mnist/data 是否已有 MNIST，避免重复下载；
    3) 若均不存在，则回退到 ./data 并触发下载。
    """
    target = Path(data_dir)
    if (target / "MNIST").exists():
        return target

    if data_dir == "data":
        for candidate in (
            Path("..") / "_shared" / "datasets",
            Path("..") / "mini-ddpm-mnist" / "data",
        ):
            if (candidate / "MNIST").exists():
                print(f"检测到已有 MNIST 数据，自动复用: {candidate.resolve()}")
                return candidate

    return target


def plot_loss_curve(steps: list[int], losses: list[float], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(steps, losses, alpha=0.35, label="Step Loss", linewidth=1.0)

    window = max(1, min(50, len(losses) // 5))
    if window > 1:
        kernel = np.ones(window) / window
        smooth = np.convolve(losses, kernel, mode="valid")
        ax.plot(steps[window - 1 :], smooth, linewidth=2.0, label=f"Moving Avg (w={window})")

    ax.set_xscale("log")
    ax.set_xlabel("Training Step (lg scale)")
    ax.set_ylabel("MSE Loss")
    ax.set_title("CFG DDPM Training Loss Curve (MNIST)")
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Classifier-Free Guidance (CFG) Mini-DDPM on MNIST")
    parser.add_argument("--epochs", type=int, default=40, help="训练轮数（正式训练建议 30-40）")
    parser.add_argument("--batch-size", type=int, default=128, help="批大小")
    parser.add_argument("--lr", type=float, default=2e-4, help="AdamW 初始学习率")
    parser.add_argument("--min-lr", type=float, default=1e-5, help="CosineAnnealingLR 最小学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW 权重衰减")
    parser.add_argument("--ema-decay", type=float, default=0.999, help="EMA 衰减率")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--p-uncond", type=float, default=0.1, help="CFG 训练时将真实标签替换为空条件的概率")
    parser.add_argument("--timesteps", type=int, default=1000, help="扩散总步数 T")
    parser.add_argument("--beta-start", type=float, default=1e-4, help="线性调度起始 beta")
    parser.add_argument("--beta-end", type=float, default=0.02, help="线性调度终止 beta")
    parser.add_argument("--base-channels", type=int, default=64, help="U-Net 基础通道数")
    parser.add_argument("--time-dim", type=int, default=256, help="时间步与类别嵌入维度")
    parser.add_argument("--sample-every", type=int, default=10, help="每隔 N 个 epoch 用 EMA 采样一张 0-9 进度图（0 关闭）")
    parser.add_argument("--sample-steps", type=int, default=50, help="过程采样使用的 DDIM 步数")
    parser.add_argument("--max-steps", type=int, default=None, help="最大训练步数上限（调试/冒烟用）")
    parser.add_argument("--smoke", action="store_true", help="本地 CPU 快速冒烟模式（6 步，存至 outputs/smoke 与 smoke 权重）")
    parser.add_argument("--data-dir", type=str, default="data", help="MNIST 数据目录（默认自动复用或下载至 ./data）")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 工作线程数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--save-path", type=str, default="model/ddpm_cfg_mnist.pt", help="模型权重保存路径")
    parser.add_argument("--out-dir", type=str, default="outputs", help="日志与图表输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.smoke:
        args.epochs = 1
        args.batch_size = 32
        args.max_steps = 6 if args.max_steps is None else args.max_steps
        args.sample_every = 0
        if args.save_path == "model/ddpm_cfg_mnist.pt":
            args.save_path = "model/ddpm_cfg_mnist_smoke.pt"
        if args.out_dir == "outputs":
            args.out_dir = "outputs/smoke"

    # 1. 随机种子与设备
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_info = get_device_info(device)
    print(f"使用设备: {device_info}")

    # 2. 数据加载与归一化到 [-1, 1]
    data_root = resolve_data_dir(args.data_dir)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    dataset = datasets.MNIST(
        root=str(data_root), train=True, download=True, transform=transform
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    # 3. 模型、EMA、扩散过程、优化器与余弦学习率调度器
    model_config = {
        "in_channels": 1,
        "out_channels": 1,
        "base_channels": args.base_channels,
        "time_dim": args.time_dim,
        "num_classes": 10,
    }
    diffusion_config = {
        "timesteps": args.timesteps,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
    }

    model = MiniUNet(**model_config).to(device)
    ema = EMA(model, decay=args.ema_decay, warmup=True)
    diffusion = GaussianDiffusion(**diffusion_config).to(device)

    num_params = count_parameters(model)
    print(
        f"CFG MiniUNet 参数量: {num_params:,} ({num_params / 1e6:.3f}M) | "
        f"p_uncond={args.p_uncond:.2f}, null_class_id={model.null_class_id}"
    )

    total_planned_steps = (
        args.max_steps
        if args.max_steps is not None
        else args.epochs * len(dataloader)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(total_planned_steps, 1), eta_min=args.min_lr
    )

    # 固定过程采样噪声与标签（0-9 每类 4 张），便于跨 epoch 直观对比收敛
    fixed_y = torch.arange(10, dtype=torch.long).repeat_interleave(4)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    fixed_xT = torch.randn((40, 1, 28, 28), generator=gen)

    # 4. 训练循环
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    loss_records: list[tuple[int, int, float, float, float]] = []
    global_step = 0
    start_time = time.perf_counter()
    stop_early = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses = []
        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}", leave=True)
        for x_0, y in pbar:
            x_0 = x_0.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            loss = diffusion.p_losses(
                model,
                x_0,
                y,
                p_uncond=args.p_uncond,
                null_class_id=model.null_class_id,
            )
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            global_step += 1
            loss_val = loss.item()
            current_lr = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - start_time
            epoch_losses.append(loss_val)
            loss_records.append((global_step, epoch, loss_val, current_lr, elapsed))
            pbar.set_postfix(step=global_step, loss=f"{loss_val:.4f}", lr=f"{current_lr:.1e}")

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_early = True
                break

        avg_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        print(
            f"[Epoch {epoch}/{args.epochs}] steps={global_step} | "
            f"avg_loss={avg_loss:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | "
            f"elapsed={time.perf_counter() - start_time:.1f}s"
        )

        # 定期用 EMA 权重生成进度图
        if args.sample_every > 0 and (epoch % args.sample_every == 0 or epoch == args.epochs):
            ema.ema_model.eval()
            samples = diffusion.sample_ddim(
                model=ema.ema_model,
                y=fixed_y,
                device=device,
                num_steps=args.sample_steps,
                eta=0.0,
                x_T=fixed_xT,
                batch_size=40,
                clip_x0=False,
                show_progress=False,
            )
            save_image_grid(
                samples,
                out_dir / f"progress_epoch_{epoch:03d}.png",
                nrow=4,
                title=f"Epoch {epoch} | EMA DDIM {args.sample_steps} steps (eta=0)",
                row_labels=[str(d) for d in range(10)],
            )

        if stop_early:
            print(f"已达到 --max-steps={args.max_steps}，提前结束训练。")
            break

    total_elapsed = time.perf_counter() - start_time

    # 5. 保存模型权重（同时保存 raw model 与 EMA）与训练元信息
    train_stats = {
        "device": device_info,
        "num_params": num_params,
        "epochs_configured": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": args.weight_decay,
        "ema_decay": args.ema_decay,
        "grad_clip": args.grad_clip,
        "p_uncond": args.p_uncond,
        "null_class_id": model.null_class_id,
        "seed": args.seed,
        "smoke": args.smoke,
        "total_steps": global_step,
        "elapsed_sec": round(total_elapsed, 2),
        "initial_loss": round(loss_records[0][2], 6) if loss_records else None,
        "final_loss": round(loss_records[-1][2], 6) if loss_records else None,
    }
    checkpoint = {
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "model_config": model_config,
        "diffusion_config": diffusion_config,
        "cfg_config": {
            "p_uncond": args.p_uncond,
            "null_class_id": model.null_class_id,
        },
        "train_stats": train_stats,
    }
    torch.save(checkpoint, save_path)

    # 6. 保存 loss.csv、train_meta.json 与损失曲线图
    csv_path = out_dir / "loss.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss", "lr", "elapsed_sec"])
        writer.writerows(loss_records)

    meta_path = out_dir / "train_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(train_stats, f, indent=2, ensure_ascii=False)

    curve_path = out_dir / "loss_curve.png"
    plot_loss_curve(
        [r[0] for r in loss_records],
        [r[2] for r in loss_records],
        curve_path,
    )

    print("\n=== 训练完成 ===")
    print(f"设备: {device_info}")
    print(f"总步数: {global_step} | 总耗时: {total_elapsed:.2f}s")
    print(f"初始 Loss: {loss_records[0][2]:.4f} -> 末步 Loss: {loss_records[-1][2]:.4f}")
    print(f"权重已保存: {save_path}")
    print(f"日志与曲线已保存: {csv_path}, {curve_path}, {meta_path}")


if __name__ == "__main__":
    main()

