import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from core import GaussianDiffusion, MiniUNet


def load_conditional_model(
    checkpoint_path: str | Path,
    device: torch.device,
    use_raw: bool = False,
) -> tuple[MiniUNet, str]:
    """加载条件 MiniUNet 权重，默认优先使用 EMA 权重。"""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_cfg = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    model = MiniUNet(**model_cfg).to(device)

    if isinstance(ckpt, dict):
        if not use_raw and "ema" in ckpt and isinstance(ckpt["ema"], dict) and "ema_model" in ckpt["ema"]:
            model.load_state_dict(ckpt["ema"]["ema_model"])
            weight_tag = "ema_model"
        elif "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            weight_tag = "raw_model"
        else:
            model.load_state_dict(ckpt)
            weight_tag = "state_dict"
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")

    model.eval()
    return model, weight_tag


def save_image_grid(
    images: torch.Tensor,
    out_path: Path,
    nrow: int,
    title: str,
    row_labels: list[str] | None = None,
) -> None:
    """将 [-1, 1] 张量 (N, 1, 28, 28) 保存为网格 PNG。"""
    imgs = ((images.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).numpy()
    n = imgs.shape[0]
    ncol = nrow
    nrows = math.ceil(n / ncol)

    fig, axes = plt.subplots(
        nrows,
        ncol,
        figsize=(ncol * 1.1, nrows * 1.1 + 0.5),
        squeeze=False,
    )
    for idx in range(nrows * ncol):
        r, c = divmod(idx, ncol)
        ax = axes[r][c]
        if idx < n:
            ax.imshow(imgs[idx, 0], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if row_labels is not None and c == 0 and r < len(row_labels):
            ax.set_ylabel(row_labels[r], rotation=0, labelpad=14, fontsize=10, va="center")

    fig.suptitle(title, fontsize=10 if ncol <= 5 else 12)
    plt.tight_layout(rect=(0, 0, 1, 0.94 if ncol <= 5 else 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CFG DDIM 采样脚本（支持单数字与 0-9 全网格）")
    parser.add_argument("--checkpoint", type=str, default="model/ddpm_cfg_mnist.pt")
    parser.add_argument("--digit", type=int, default=None, choices=range(10), help="指定生成单个数字 0-9")
    parser.add_argument("--grid-all", action="store_true", help="生成 0-9 每个数字各 per-class 张")
    parser.add_argument("--num-samples", type=int, default=16, help="单数字模式下的生成数量")
    parser.add_argument("--per-class", type=int, default=10, help="全网格模式下每个数字的生成数量")
    parser.add_argument("--steps", type=int, default=50, help="DDIM 采样步数")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM 随机性系数（0.0 为确定性采样）")
    parser.add_argument("--cfg-scale", type=float, default=2.0, help="CFG 引导强度 s（0=无条件, 1=普通条件, >1=增强引导）")
    parser.add_argument("--batch-size", type=int, default=128, help="分批采样 batch size")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子")
    parser.add_argument("--clip-x0", action="store_true", help="中间步对 pred_x0 做 [-1, 1] 截断（默认关闭，对齐原版 DDIM）")
    parser.add_argument("--use-raw", action="store_true", help="使用原始 model 权重而非 EMA 权重")
    parser.add_argument("--out", type=str, default=None, help="输出图片路径")
    parser.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动检测）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, weight_tag = load_conditional_model(args.checkpoint, device, use_raw=args.use_raw)
    diffusion = GaussianDiffusion().to(device)

    cfg_tag = f"cfg{args.cfg_scale:g}"
    use_single_digit = args.digit is not None and not args.grid_all
    if use_single_digit:
        y = torch.full((args.num_samples,), args.digit, dtype=torch.long)
        nrow = int(math.ceil(math.sqrt(args.num_samples)))
        row_labels = None
        out_path = Path(args.out) if args.out else Path(
            f"outputs/sample_digit{args.digit}_ddim{args.steps}_{cfg_tag}.png"
        )
        title = (
            f"Digit {args.digit} | DDIM {args.steps} steps, s={args.cfg_scale:g} "
            f"(eta={args.eta}, {weight_tag}, seed={args.seed})"
        )
    else:
        y = torch.arange(10, dtype=torch.long).repeat_interleave(args.per_class)
        nrow = args.per_class
        row_labels = [str(d) for d in range(10)]
        out_path = Path(args.out) if args.out else Path(
            f"outputs/sample_grid_ddim{args.steps}_{cfg_tag}.png"
        )
        title = (
            f"Digits 0-9 | DDIM {args.steps} steps, s={args.cfg_scale:g} "
            f"(eta={args.eta}, {weight_tag}, seed={args.seed})"
        )

    x_T = torch.randn((y.shape[0], 1, 28, 28), device=device)
    samples, timesteps = diffusion.sample_ddim(
        model=model,
        y=y,
        device=device,
        num_steps=args.steps,
        eta=args.eta,
        x_T=x_T,
        batch_size=args.batch_size,
        clip_x0=args.clip_x0,
        show_progress=True,
        return_timesteps=True,
        cfg_scale=args.cfg_scale,
        null_class_id=getattr(model, "null_class_id", 10),
    )

    save_image_grid(samples, out_path, nrow=nrow, title=title, row_labels=row_labels)
    print(f"Loaded weights: {weight_tag} | Device: {device}")
    print(f"DDIM timesteps (1-indexed, total={len(timesteps)}): {timesteps[:10]}{' ... ' + str(timesteps[-3:]) if len(timesteps) > 13 else ''}")
    print(f"Saved samples to: {out_path}")


if __name__ == "__main__":
    main()

