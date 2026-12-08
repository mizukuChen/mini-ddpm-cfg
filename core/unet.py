import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """DDPM / Transformer 风格的正弦-余弦时间步位置编码。"""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb_scale
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResBlock(nn.Module):
    """DDPM 风格的 Pre-Activation ResBlock，接收融合后的条件向量 c = e_t + e_y（shift 注入）。"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int, groups: int = 8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch),
        )

        self.norm2 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)

        self.skip = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        # 将条件向量 (B, out_ch) 广播加到特征图 (B, out_ch, H, W)
        h = h + self.cond_proj(cond_emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SelfAttention2d(nn.Module):
    """用于 7x7 瓶颈层的轻量多头自注意力模块。"""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8):
        super().__init__()
        assert channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = nn.GroupNorm(groups, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        qkv = self.qkv(self.norm(x))  # (B, 3C, H, W)
        q, k, v = qkv.chunk(3, dim=1)

        # (B, num_heads, H*W, head_dim)
        q = q.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        k = k.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)
        v = v.view(b, self.num_heads, self.head_dim, h * w).transpose(2, 3)

        attn = F.scaled_dot_product_attention(q, k, v)  # (B, num_heads, H*W, head_dim)
        attn = attn.transpose(2, 3).contiguous().view(b, c, h, w)
        return x + self.proj(attn)


class UpsampleBlock(nn.Module):
    """最近邻 2x 上采样 + 3x3 卷积（避免转置卷积棋盘伪影）。"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.conv(x)


class MiniUNet(nn.Module):
    """
    面向 MNIST (28x28) 的轻量类别条件 U-Net 噪声预测网络（参数量约 4.20M）。
    空间尺度: 28x28 -> 14x14 -> 7x7 (bottleneck + Self-Attention) -> 14x14 -> 28x28
    通道数:   64    -> 128   -> 256                                -> 128   -> 64

    条件注入路径:
      - 时间分支: t (B,) -> Sinusoidal(64) -> Linear(64, 256) -> SiLU -> Linear(256, 256) -> e_t (B, 256)
      - 类别分支: y (B,) -> Embedding(num_classes + 1, 256) -> Linear(256, 256) -> e_y (B, 256)
        （0..9 为真实数字类别，索引 10 为独立空条件标记 ∅）
      - 融合条件: c = e_t + e_y (B, 256) -> 每个 ResBlock 内经 SiLU -> Linear(256, out_ch) 广播相加到特征图

    输入: x_t (B, 1, 28, 28), t (B,), y (B,)
    输出: pred_noise (B, 1, 28, 28)（无最终激活，直接预测无界高斯噪声）
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        time_dim: int = 256,
        num_classes: int = 10,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.null_class_id = num_classes
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # 时间步编码 MLP
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(c1),
            nn.Linear(c1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # 类别嵌入（额外预留 1 个独立空条件索引 null_class_id=num_classes）+ 线性投影到与时间步嵌入相同的维度
        self.class_emb = nn.Embedding(num_classes + 1, time_dim)
        self.class_proj = nn.Linear(time_dim, time_dim)

        # 图像分支输入投影
        self.in_conv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1)

        # Encoder: 28x28 -> 14x14 -> 7x7
        self.enc1 = ResBlock(c1, c1, time_dim)
        self.down1 = nn.Conv2d(c1, c1, kernel_size=3, stride=2, padding=1)

        self.enc2 = ResBlock(c1, c2, time_dim)
        self.down2 = nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1)

        # Bottleneck: 7x7
        self.mid1 = ResBlock(c2, c3, time_dim)
        self.mid_attn = SelfAttention2d(c3, num_heads=4)
        self.mid2 = ResBlock(c3, c3, time_dim)

        # Decoder: 7x7 -> 14x14 -> 28x28 (带 Skip Connection 拼接)
        self.up2 = UpsampleBlock(c3, c2)
        self.dec2 = ResBlock(c2 + c2, c2, time_dim)

        self.up1 = UpsampleBlock(c2, c1)
        self.dec1 = ResBlock(c1 + c1, c1, time_dim)

        # 输出头：无激活函数，直接预测高斯噪声 eps
        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
    ) -> torch.Tensor:
        if y.dim() != 1 or y.shape[0] != x.shape[0]:
            raise ValueError(
                f"Expected class labels y of shape ({x.shape[0]},), got {tuple(y.shape)}"
            )
        y_long = y.long()
        if not ((y_long >= 0).all() and (y_long <= self.num_classes).all()):
            raise ValueError(
                f"Class labels y must be in [0, {self.num_classes}], "
                f"got range [{int(y_long.min().item())}, {int(y_long.max().item())}]"
            )

        t_emb = self.time_mlp(t)
        y_emb = self.class_proj(self.class_emb(y_long))
        cond_emb = t_emb + y_emb

        # Encoder
        h0 = self.in_conv(x)            # (B, 64, 28, 28)
        h1 = self.enc1(h0, cond_emb)    # (B, 64, 28, 28)
        d1 = self.down1(h1)             # (B, 64, 14, 14)

        h2 = self.enc2(d1, cond_emb)    # (B, 128, 14, 14)
        d2 = self.down2(h2)             # (B, 128, 7, 7)

        # Bottleneck
        m = self.mid1(d2, cond_emb)     # (B, 256, 7, 7)
        m = self.mid_attn(m)            # (B, 256, 7, 7)
        m = self.mid2(m, cond_emb)      # (B, 256, 7, 7)

        # Decoder
        u2 = self.up2(m)                # (B, 128, 14, 14)
        u2 = self.dec2(torch.cat([u2, h2], dim=1), cond_emb)

        u1 = self.up1(u2)               # (B, 64, 28, 28)
        u1 = self.dec1(torch.cat([u1, h1], dim=1), cond_emb)

        return self.out_conv(F.silu(self.out_norm(u1)))


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总数。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

