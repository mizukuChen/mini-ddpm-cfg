from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from classifier.net import MNISTClassifier
from train.train import resolve_data_dir


def load_classifier(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[MNISTClassifier, dict[str, Any]]:
    """加载已训练的独立 MNIST 分类器权重。"""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = MNISTClassifier().to(device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        meta = {k: v for k, v in ckpt.items() if k != "model"}
    else:
        model.load_state_dict(ckpt)
        meta = {}
    model.eval()
    return model, meta


@torch.no_grad()
def evaluate_classifier_on_mnist_test(
    model: nn.Module,
    device: torch.device,
    data_dir: str = "data",
    batch_size: int = 256,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """在真实 MNIST 测试集上评估独立分类器的总体准确率与逐类准确率。"""
    model.eval()
    data_root = resolve_data_dir(data_dir)
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )
    test_dataset = datasets.MNIST(
        root=str(data_root), train=False, download=True, transform=transform
    )
    if max_samples is not None and max_samples < len(test_dataset):
        test_dataset = Subset(test_dataset, list(range(max_samples)))

    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    correct_total = 0
    count_total = 0
    correct_per_class = [0] * 10
    count_per_class = [0] * 10

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        preds = model(x).argmax(dim=1)
        matches = preds == y
        correct_total += int(matches.sum().item())
        count_total += int(y.shape[0])
        for c in range(10):
            mask = y == c
            count_per_class[c] += int(mask.sum().item())
            correct_per_class[c] += int((matches & mask).sum().item())

    per_class_acc = {
        str(c): (correct_per_class[c] / count_per_class[c] if count_per_class[c] > 0 else 0.0)
        for c in range(10)
    }
    return {
        "num_samples": count_total,
        "overall_acc": correct_total / max(count_total, 1),
        "per_class_acc": per_class_acc,
    }


@torch.no_grad()
def evaluate_generated_samples(
    model: nn.Module,
    images: torch.Tensor,
    target_labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """
    用独立分类器评估生成样本的条件准确率。
    images: (N, 1, 28, 28) in [-1, 1]
    target_labels: (N,) in {0..9}
    """
    model.eval()
    n = images.shape[0]
    all_preds = []
    all_confs = []

    for start in range(0, n, batch_size):
        batch = images[start : start + batch_size].to(device).clamp(-1.0, 1.0)
        logits = model(batch)
        probs = F.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)
        all_preds.append(preds.cpu())
        all_confs.append(confs.cpu())

    preds = torch.cat(all_preds, dim=0)
    confs = torch.cat(all_confs, dim=0)
    targets = target_labels.detach().cpu().long()

    matches = preds == targets
    overall_acc = float(matches.float().mean().item())

    per_class_acc: dict[str, float] = {}
    confusion = [[0] * 10 for _ in range(10)]
    for t_val, p_val in zip(targets.tolist(), preds.tolist()):
        confusion[t_val][p_val] += 1

    for c in range(10):
        mask = targets == c
        total_c = int(mask.sum().item())
        per_class_acc[str(c)] = (
            float(matches[mask].float().mean().item()) if total_c > 0 else 0.0
        )

    return {
        "num_samples": n,
        "overall_acc": overall_acc,
        "per_class_acc": per_class_acc,
        "confusion_matrix": confusion,
        "preds": preds,
        "confs": confs,
    }


@torch.no_grad()
def compute_intraclass_feature_diversity(
    model: nn.Module,
    images: torch.Tensor,
    target_labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, Any]:
    """
    利用独立分类器倒数第二层的 128 维特征，计算同一目标类别内样本的平均成对距离：
    - pairwise L2 欧氏距离均值
    - pairwise 余弦距离均值（1 - cos_sim）
    用于量化 CFG 引导强度增大后同一数字的笔迹多样性变化。
    """
    model.eval()
    n = images.shape[0]
    feat_chunks = []
    for start in range(0, n, batch_size):
        batch = images[start : start + batch_size].to(device).clamp(-1.0, 1.0)
        feat_chunks.append(model.extract_features(batch).cpu())

    all_feats = torch.cat(feat_chunks, dim=0)
    targets = target_labels.detach().cpu().long()

    per_class_l2: dict[str, float] = {}
    per_class_cosine: dict[str, float] = {}
    valid_l2: list[float] = []
    valid_cos: list[float] = []

    for c in range(10):
        feats_c = all_feats[targets == c]
        if feats_c.shape[0] < 2:
            per_class_l2[str(c)] = 0.0
            per_class_cosine[str(c)] = 0.0
            continue

        l2_mean = float(torch.pdist(feats_c, p=2).mean().item())
        feats_norm = F.normalize(feats_c, p=2, dim=1)
        sim_mat = feats_norm @ feats_norm.T
        row_idx, col_idx = torch.triu_indices(
            feats_c.shape[0], feats_c.shape[0], offset=1
        )
        cos_dist_mean = float((1.0 - sim_mat[row_idx, col_idx]).mean().item())

        per_class_l2[str(c)] = l2_mean
        per_class_cosine[str(c)] = cos_dist_mean
        valid_l2.append(l2_mean)
        valid_cos.append(cos_dist_mean)

    return {
        "feature_dim": int(all_feats.shape[1]),
        "mean_pairwise_l2": sum(valid_l2) / max(len(valid_l2), 1),
        "mean_pairwise_cosine": sum(valid_cos) / max(len(valid_cos), 1),
        "per_class_l2": per_class_l2,
        "per_class_cosine": per_class_cosine,
    }

