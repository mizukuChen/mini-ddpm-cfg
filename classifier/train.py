import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from classifier.eval_utils import evaluate_classifier_on_mnist_test
from classifier.net import MNISTClassifier
from core.unet import count_parameters
from train.train import get_device_info, resolve_data_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an independent MNIST CNN classifier in [-1, 1] space")
    parser.add_argument("--epochs", type=int, default=10, help="训练轮数（GPU 上 10 epoch 通常 >99.3% 测试准确率）")
    parser.add_argument("--batch-size", type=int, default=128, help="批大小")
    parser.add_argument("--lr", type=float, default=1e-3, help="AdamW 初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    parser.add_argument("--max-steps", type=int, default=None, help="最大训练步数（冒烟调试用）")
    parser.add_argument("--smoke", action="store_true", help="本地 CPU 快速冒烟模式")
    parser.add_argument("--data-dir", type=str, default="data", help="MNIST 数据目录")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader 工作线程数")
    parser.add_argument("--seed", type=int, default=123, help="独立随机种子（与扩散模型分开）")
    parser.add_argument("--save-path", type=str, default="model/mnist_classifier.pt", help="分类器权重保存路径")
    parser.add_argument("--meta-path", type=str, default="outputs/classifier_meta.json", help="分类器测试结果保存路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_test_samples = None
    if args.smoke:
        args.epochs = 1
        args.batch_size = 64
        args.max_steps = 6 if args.max_steps is None else args.max_steps
        max_test_samples = 256
        if args.save_path == "model/mnist_classifier.pt":
            args.save_path = "model/mnist_classifier_smoke.pt"
        if args.meta_path == "outputs/classifier_meta.json":
            args.meta_path = "outputs/smoke/classifier_meta.json"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_info = get_device_info(device)
    print(f"使用设备: {device_info}")

    data_root = resolve_data_dir(args.data_dir)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root=str(data_root), train=True, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = MNISTClassifier().to(device)
    num_params = count_parameters(model)
    print(f"MNISTClassifier 参数量: {num_params:,} ({num_params / 1e6:.3f}M)")

    total_steps = args.max_steps if args.max_steps is not None else args.epochs * len(train_loader)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(total_steps, 1))
    criterion = nn.CrossEntropyLoss()

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(args.meta_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    best_acc = -1.0
    best_eval = None
    best_state = None
    global_step = 0
    start_time = time.perf_counter()
    stop_early = False

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"Classifier Epoch {epoch}/{args.epochs}", leave=True)
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()

            global_step += 1
            n_batches += 1
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

            if args.max_steps is not None and global_step >= args.max_steps:
                stop_early = True
                break

        eval_res = evaluate_classifier_on_mnist_test(
            model,
            device=device,
            data_dir=str(data_root),
            batch_size=256,
            max_samples=max_test_samples,
        )
        test_acc = eval_res["overall_acc"]
        print(
            f"[Epoch {epoch}/{args.epochs}] train_loss={running_loss / max(n_batches, 1):.4f} | "
            f"MNIST test_acc={test_acc * 100:.2f}% ({eval_res['num_samples']} samples)"
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_eval = eval_res
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if stop_early:
            break

    elapsed = time.perf_counter() - start_time
    meta = {
        "device": device_info,
        "num_params": num_params,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "smoke": args.smoke,
        "total_steps": global_step,
        "elapsed_sec": round(elapsed, 2),
        "test_eval": best_eval,
    }
    torch.save({"model": best_state, "meta": meta}, save_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\n=== 独立分类器训练完成 ===")
    print(f"最佳真实 MNIST 测试集准确率: {best_acc * 100:.2f}% | 耗时: {elapsed:.2f}s")
    print(f"权重已保存: {save_path}")
    print(f"测试指标已保存: {meta_path}")


if __name__ == "__main__":
    main()

