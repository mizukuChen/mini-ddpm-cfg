import argparse
import csv
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import torch

from classifier import (
    compute_intraclass_feature_diversity,
    evaluate_classifier_on_mnist_test,
    evaluate_generated_samples,
    load_classifier,
)
from core import GaussianDiffusion
from train.sample import load_conditional_model, save_image_grid
from train.train import get_device_info


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def format_cfg_tag(scale: float) -> str:
    return f"{scale:g}".replace(".", "p")


def save_failure_grid(
    images: torch.Tensor,
    targets: torch.Tensor,
    preds: torch.Tensor,
    confs: torch.Tensor,
    out_path: Path,
    title: str,
    max_items: int = 40,
    ncol: int = 8,
) -> list[dict[str, Any]]:
    """导出分类器判定为错误的生成图，每张标注 T(目标)/P(预测)/置信度，便于人工检查。"""
    wrong_indices = (preds != targets).nonzero(as_tuple=False).squeeze(1).tolist()
    records = [
        {
            "sample_index": int(idx),
            "target": int(targets[idx].item()),
            "pred": int(preds[idx].item()),
            "conf": round(float(confs[idx].item()), 4),
        }
        for idx in wrong_indices
    ]

    if not wrong_indices:
        return records

    shown = wrong_indices[:max_items]
    n = len(shown)
    ncol_eff = min(ncol, n)
    nrows = math.ceil(n / ncol_eff)

    imgs = ((images[shown].detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).numpy()
    fig, axes = plt.subplots(
        nrows,
        ncol_eff,
        figsize=(ncol_eff * 1.45, nrows * 1.65 + 0.6),
        squeeze=False,
    )
    for pos in range(nrows * ncol_eff):
        r, c = divmod(pos, ncol_eff)
        ax = axes[r][c]
        if pos < n:
            idx = shown[pos]
            ax.imshow(imgs[pos, 0], cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title(
                f"#{idx} T:{int(targets[idx])} P:{int(preds[idx])}\n({confs[idx].item():.2f})",
                fontsize=8,
                pad=2,
            )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.suptitle(f"{title} (showing {n}/{len(wrong_indices)} errors)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return records


def save_cross_cfg_comparison(
    samples_by_scale: dict[float, torch.Tensor],
    scales_list: list[float],
    per_class: int,
    out_path: Path,
    samples_per_digit: int = 2,
) -> None:
    """
    展示同一批固定初始噪声与目标标签在不同 CFG 引导强度 s 下的生成演进。
    行：数字 0-9（每个数字展示 samples_per_digit 个固定噪声样本）；
    列：各引导强度 s。
    """
    k = min(samples_per_digit, per_class)
    nrows = 10
    ncols = len(scales_list) * k

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(ncols * 1.05 + 0.6, nrows * 1.05 + 0.7),
        squeeze=False,
    )
    for digit in range(10):
        base_idx = digit * per_class
        for s_idx, scale in enumerate(scales_list):
            imgs = (
                (
                    samples_by_scale[scale][base_idx : base_idx + k]
                    .detach()
                    .cpu()
                    .clamp(-1.0, 1.0)
                    + 1.0
                )
                * 0.5
            ).numpy()
            for j in range(k):
                col = s_idx * k + j
                ax = axes[digit][col]
                ax.imshow(imgs[j, 0], cmap="gray", vmin=0.0, vmax=1.0)
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if digit == 0:
                    ax.set_title(f"s={scale:g} #{j + 1}", fontsize=9)
                if col == 0:
                    ax.set_ylabel(str(digit), rotation=0, labelpad=12, fontsize=10, va="center")

    fig.suptitle("Same Initial Noise & Labels Across CFG Scales (Uncurated)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cfg_tradeoff_chart(cfg_results: list[dict[str, Any]], out_path: Path) -> None:
    scales = [r["cfg_scale"] for r in cfg_results]
    accs = [r["overall_acc"] * 100.0 for r in cfg_results]
    l2_dists = [r["mean_pairwise_l2"] for r in cfg_results]
    times = [r["median_time_sec"] for r in cfg_results]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.2))

    ax1.plot(scales, accs, marker="o", linewidth=2.0, color="#2563eb")
    for x, y in zip(scales, accs):
        ax1.annotate(f"{y:.2f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax1.set_xlabel("CFG Scale (s)")
    ax1.set_ylabel("Conditional Accuracy (%)")
    ax1.set_title("Accuracy vs. CFG Scale", pad=8)
    ax1.set_xticks(scales)
    ax1.set_ylim(0, 114)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.plot(scales, l2_dists, marker="^", linewidth=2.0, color="#059669")
    for x, y in zip(scales, l2_dists):
        ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
    ax2.set_xlabel("CFG Scale (s)")
    ax2.set_ylabel("Intra-class Pairwise L2 Distance")
    ax2.set_title("Feature Diversity vs. CFG Scale", pad=8)
    ax2.set_xticks(scales)
    ax2.margins(y=0.18)
    ax2.grid(True, linestyle="--", alpha=0.4)

    ax3.plot(scales, times, marker="s", linewidth=2.0, color="#dc2626")
    for x, y, nfe in zip(scales, times, [r["nfe_per_step"] for r in cfg_results]):
        ax3.annotate(f"{y:.2f}s\n({nfe}x)", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax3.set_xlabel("CFG Scale (s)")
    ax3.set_ylabel("Median Total Time (s)")
    ax3.set_title("Sampling Time (1x vs 2x NFE)", pad=8)
    ax3.set_xticks(scales)
    ax3.set_ylim(min(times) * 0.85, max(times) * 1.18)
    ax3.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_markdown_summary(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# CFG Guidance Scale Comparison Summary",
        "",
        f"- **Device**: {summary['device']}",
        f"- **Diffusion Checkpoint**: `{summary['diffusion_checkpoint']}` (`{summary['weight_tag']}`)",
        f"- **Classifier Checkpoint**: `{summary['classifier_checkpoint']}`",
        f"- **Real MNIST Test Accuracy**: **{summary['classifier_real_test']['overall_acc'] * 100:.2f}%** ({summary['classifier_real_test']['num_samples']} samples)",
        f"- **Sampling Protocol**: DDIM {summary['steps']} steps, eta={summary['eta']}, {summary['total_samples']} samples ({summary['per_class']} per class, shared `x_T` & `y`, seed={summary['seed']})",
        f"- **Timing Protocol**: batch_size={summary['batch_size']}, warmup={summary['warmup']}, repeats={summary['repeats']} (median reported)",
        "",
        "## Overall Results",
        "",
        "| CFG Scale (s) | NFE / Step | Total NFE | Overall Acc (%) | Errors / Total | Mean Intra-Class L2 | Mean Intra-Class Cos Dist | Median Time (s) | ms / Image |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in summary["results"]:
        lines.append(
            f"| {r['cfg_scale']:g} | {r['nfe_per_step']} | {r['total_nfe']} | "
            f"{r['overall_acc'] * 100:.2f} | {r['num_errors']} / {r['num_samples']} | "
            f"{r['mean_pairwise_l2']:.4f} | {r['mean_pairwise_cosine']:.4f} | "
            f"{r['median_time_sec']:.3f} | {r['median_ms_per_image']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class Conditional Accuracy (%)",
            "",
            "| CFG Scale (s) | " + " | ".join(str(d) for d in range(10)) + " |",
            "| ---: | " + " | ".join(["---:"] * 10) + " |",
        ]
    )
    for r in summary["results"]:
        vals = " | ".join(f"{r['per_class_acc'][str(d)] * 100:.1f}" for d in range(10))
        lines.append(f"| {r['cfg_scale']:g} | {vals} |")

    lines.extend(
        [
            "",
            "## Per-Class Intra-Class Feature Pairwise L2 Distance",
            "",
            "| CFG Scale (s) | " + " | ".join(str(d) for d in range(10)) + " |",
            "| ---: | " + " | ".join(["---:"] * 10) + " |",
        ]
    )
    for r in summary["results"]:
        vals = " | ".join(f"{r['per_class_l2'][str(d)]:.3f}" for d in range(10))
        lines.append(f"| {r['cfg_scale']:g} | {vals} |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CFG scales (e.g. s=0,1,2,4) under fixed DDIM steps")
    parser.add_argument("--checkpoint", type=str, default="model/ddpm_cfg_mnist.pt", help="CFG 扩散模型权重")
    parser.add_argument("--classifier-ckpt", type=str, default="model/mnist_classifier.pt", help="独立 MNIST 分类器权重")
    parser.add_argument("--cfg-scales", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0], help="对比的 CFG 引导强度列表")
    parser.add_argument("--steps", type=int, default=50, help="固定的 DDIM 采样步数")
    parser.add_argument("--per-class", type=int, default=100, help="每个类别生成的样本数（默认 100 -> 总计 1,000 张）")
    parser.add_argument("--eta", type=float, default=0.0, help="DDIM 随机性系数（默认 0.0 确定性）")
    parser.add_argument("--batch-size", type=int, default=128, help="各组共用的采样 batch size")
    parser.add_argument("--warmup", type=int, default=1, help="正式计时前的预热轮数")
    parser.add_argument("--repeats", type=int, default=3, help="每组引导强度重复计时次数（报告中位数）")
    parser.add_argument("--seed", type=int, default=2026, help="固定初始噪声 x_T 的随机种子")
    parser.add_argument("--clip-x0", action="store_true", help="中间步对 pred_x0 做 [-1, 1] 截断（默认关闭）")
    parser.add_argument("--use-raw", action="store_true", help="使用原始 model 权重而非 EMA 权重")
    parser.add_argument("--data-dir", type=str, default="data", help="MNIST 测试集目录")
    parser.add_argument("--out-dir", type=str, default="outputs/eval_cfg", help="评测结果与图表输出目录")
    parser.add_argument("--device", type=str, default=None, help="cuda 或 cpu（默认自动检测）")
    parser.add_argument("--smoke", action="store_true", help="本地 CPU 快速冒烟模式（每类 4 张、10 步）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    max_test_samples = None
    if args.smoke:
        args.steps = 10
        args.per_class = 4
        args.batch_size = 20
        args.warmup = 0
        args.repeats = 1
        max_test_samples = 256
        if args.checkpoint == "model/ddpm_cfg_mnist.pt":
            args.checkpoint = "model/ddpm_cfg_mnist_smoke.pt"
        if args.out_dir == "outputs/eval_cfg":
            args.out_dir = "outputs/smoke/eval_cfg"

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    device_info = get_device_info(device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== CFG 引导强度对比评测 ===")
    print(
        f"设备: {device_info} | DDIM steps={args.steps} | eta={args.eta} | "
        f"batch_size={args.batch_size} | warmup={args.warmup} | repeats={args.repeats}"
    )

    # 1. 加载固定 CFG 扩散模型与独立 MNIST 分类器
    model, weight_tag = load_conditional_model(args.checkpoint, device, use_raw=args.use_raw)
    null_class_id = getattr(model, "null_class_id", 10)
    diffusion = GaussianDiffusion().to(device)
    classifier, _ = load_classifier(args.classifier_ckpt, device)

    # 2. 首先在真实 MNIST 测试集上验证独立分类器准确率
    real_test_res = evaluate_classifier_on_mnist_test(
        classifier,
        device=device,
        data_dir=args.data_dir,
        batch_size=256,
        max_samples=max_test_samples,
    )
    print(
        f"独立分类器真实 MNIST 测试集准确率: {real_test_res['overall_acc'] * 100:.2f}% "
        f"({real_test_res['num_samples']} samples)"
    )

    # 3. 构造各组共用的初始噪声 x_T 与目标标签 y（每类 per_class 张，按 0..9 顺序排列）
    total_samples = 10 * args.per_class
    y_shared = torch.arange(10, dtype=torch.long).repeat_interleave(args.per_class)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    x_T_shared = torch.randn((total_samples, 1, 28, 28), generator=gen)
    timesteps_1idx = diffusion.get_ddim_timesteps(args.steps, one_indexed=True)

    # 全局稳态预热
    if args.warmup > 0:
        _ = diffusion.sample_ddim(
            model=model,
            y=y_shared,
            device=device,
            num_steps=min(10, args.steps),
            eta=args.eta,
            x_T=x_T_shared,
            batch_size=args.batch_size,
            clip_x0=args.clip_x0,
            show_progress=False,
            cfg_scale=2.0,
            null_class_id=null_class_id,
        )
        sync_device(device)

    cfg_results: list[dict[str, Any]] = []
    samples_by_scale: dict[float, torch.Tensor] = {}

    for cfg_scale in args.cfg_scales:
        nfe_per_step = 1 if cfg_scale in (0.0, 1.0) else 2
        total_nfe = args.steps * nfe_per_step
        cfg_tag = format_cfg_tag(cfg_scale)
        print(f"\n--- CFG Scale s={cfg_scale:g} (NFE/step={nfe_per_step}, DDIM {args.steps} steps) ---")

        for _ in range(args.warmup):
            _ = diffusion.sample_ddim(
                model=model,
                y=y_shared,
                device=device,
                num_steps=args.steps,
                eta=args.eta,
                x_T=x_T_shared,
                batch_size=args.batch_size,
                clip_x0=args.clip_x0,
                show_progress=False,
                cfg_scale=cfg_scale,
                null_class_id=null_class_id,
            )
            sync_device(device)

        run_times: list[float] = []
        samples = None
        for rep in range(args.repeats):
            sync_device(device)
            t0 = time.perf_counter()
            samples = diffusion.sample_ddim(
                model=model,
                y=y_shared,
                device=device,
                num_steps=args.steps,
                eta=args.eta,
                x_T=x_T_shared,
                batch_size=args.batch_size,
                clip_x0=args.clip_x0,
                show_progress=(rep == 0),
                cfg_scale=cfg_scale,
                null_class_id=null_class_id,
            )
            sync_device(device)
            elapsed = time.perf_counter() - t0
            run_times.append(elapsed)

        assert samples is not None
        median_time = statistics.median(run_times)
        samples_cpu = samples.detach().cpu()
        samples_by_scale[cfg_scale] = samples_cpu

        # 分类器评估条件准确率 + 类内倒数第二层特征成对距离
        eval_res = evaluate_generated_samples(
            classifier, samples_cpu, y_shared, device=device, batch_size=256
        )
        div_res = compute_intraclass_feature_diversity(
            classifier, samples_cpu, y_shared, device=device, batch_size=256
        )

        # 保存未筛选样本网格（每类取固定种子顺序前 min(10, per_class) 张）
        grid_k = min(10, args.per_class)
        grid_indices = [
            d * args.per_class + j for d in range(10) for j in range(grid_k)
        ]
        save_image_grid(
            samples_cpu[grid_indices],
            out_dir / f"uncurated_cfg{cfg_tag}.png",
            nrow=grid_k,
            title=(
                f"Uncurated Samples | s={cfg_scale:g}, DDIM {args.steps} steps "
                f"(Acc={eval_res['overall_acc'] * 100:.2f}%, L2={div_res['mean_pairwise_l2']:.2f})"
            ),
            row_labels=[str(d) for d in range(10)],
        )

        # 导出分类器判错样本拼图
        failure_records = save_failure_grid(
            images=samples_cpu,
            targets=y_shared,
            preds=eval_res["preds"],
            confs=eval_res["confs"],
            out_path=out_dir / f"failures_cfg{cfg_tag}.png",
            title=f"Misclassified Samples | s={cfg_scale:g}, DDIM {args.steps} steps",
        )

        entry = {
            "cfg_scale": cfg_scale,
            "nfe_per_step": nfe_per_step,
            "total_nfe": total_nfe,
            "num_samples": total_samples,
            "overall_acc": round(eval_res["overall_acc"], 6),
            "num_errors": len(failure_records),
            "per_class_acc": {k: round(v, 6) for k, v in eval_res["per_class_acc"].items()},
            "confusion_matrix": eval_res["confusion_matrix"],
            "feature_dim": div_res["feature_dim"],
            "mean_pairwise_l2": round(div_res["mean_pairwise_l2"], 6),
            "mean_pairwise_cosine": round(div_res["mean_pairwise_cosine"], 6),
            "per_class_l2": {k: round(v, 6) for k, v in div_res["per_class_l2"].items()},
            "per_class_cosine": {k: round(v, 6) for k, v in div_res["per_class_cosine"].items()},
            "run_times_sec": [round(t, 4) for t in run_times],
            "median_time_sec": round(median_time, 4),
            "median_ms_per_image": round(median_time * 1000.0 / total_samples, 3),
            "sample_failures_preview": failure_records[:40],
        }
        cfg_results.append(entry)
        print(
            f"Acc={eval_res['overall_acc'] * 100:.2f}% ({len(failure_records)} errors) | "
            f"IntraL2={div_res['mean_pairwise_l2']:.3f} | CosDist={div_res['mean_pairwise_cosine']:.4f} | "
            f"Median Time={median_time:.3f}s ({entry['median_ms_per_image']:.2f} ms/img)"
        )

    # 4. 保存跨引导强度横向对比图与权衡曲线图
    save_cross_cfg_comparison(
        samples_by_scale=samples_by_scale,
        scales_list=args.cfg_scales,
        per_class=args.per_class,
        out_path=out_dir / "comparison_cfg_0_9.png",
        samples_per_digit=min(2, args.per_class),
    )
    plot_cfg_tradeoff_chart(cfg_results, out_dir / "cfg_acc_diversity_tradeoff.png")

    # 5. 保存 JSON / CSV / Markdown 汇总报告
    summary = {
        "device": device_info,
        "diffusion_checkpoint": str(args.checkpoint),
        "weight_tag": weight_tag,
        "classifier_checkpoint": str(args.classifier_ckpt),
        "classifier_real_test": real_test_res,
        "steps": args.steps,
        "timesteps_1indexed": timesteps_1idx,
        "per_class": args.per_class,
        "total_samples": total_samples,
        "batch_size": args.batch_size,
        "eta": args.eta,
        "clip_x0": args.clip_x0,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "seed": args.seed,
        "results": cfg_results,
    }
    json_path = out_dir / "eval_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    csv_path = out_dir / "eval_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "cfg_scale",
                "nfe_per_step",
                "total_nfe",
                "overall_acc",
                "num_errors",
                "mean_pairwise_l2",
                "mean_pairwise_cosine",
                "median_time_sec",
                "median_ms_per_image",
                *[f"acc_digit_{d}" for d in range(10)],
                *[f"l2_digit_{d}" for d in range(10)],
            ]
        )
        for r in cfg_results:
            writer.writerow(
                [
                    f"{r['cfg_scale']:g}",
                    r["nfe_per_step"],
                    r["total_nfe"],
                    f"{r['overall_acc']:.6f}",
                    r["num_errors"],
                    f"{r['mean_pairwise_l2']:.6f}",
                    f"{r['mean_pairwise_cosine']:.6f}",
                    f"{r['median_time_sec']:.4f}",
                    f"{r['median_ms_per_image']:.3f}",
                    *[f"{r['per_class_acc'][str(d)]:.6f}" for d in range(10)],
                    *[f"{r['per_class_l2'][str(d)]:.6f}" for d in range(10)],
                ]
            )

    md_path = out_dir / "eval_summary.md"
    write_markdown_summary(summary, md_path)

    print("\n=== CFG 评测完成 ===")
    print(f"汇总文件: {json_path}, {csv_path}, {md_path}")
    print(f"对比图与失败图已保存至: {out_dir}")


if __name__ == "__main__":
    main()
