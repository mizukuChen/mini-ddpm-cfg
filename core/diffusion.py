import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """
    按时间步索引 t (B,) 从一维预计算张量 a (T,) 中取值，
    并 reshape 成 (B, 1, 1, ...) 以便与形状为 x_shape 的图像张量做逐样本广播相乘。
    """
    batch_size = t.shape[0]
    out = a.gather(0, t)
    return out.view(batch_size, *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion(nn.Module):
    """
    类别条件 DDPM / DDIM 扩散过程（线性噪声调度）。
    说明：
    - 代码内部时间步采用 0-indexed: t_idx in {0, 1, ..., T-1}，
      对应数学公式中的 t in {1, 2, ..., T}（x_0 为原始图像，归一化至 [-1, 1]）。
    - 注意符号对应：Song et al. (DDIM) 论文中的 alpha_t 对应 Ho et al. (DDPM) 中的 alpha_bar_t，
      本代码统一用 alphas_cumprod 表示累计乘积 alpha_bar_t。
    """

    def __init__(
        self,
        timesteps: int = 1000,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        super().__init__()
        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", sqrt_alphas_cumprod)
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", sqrt_one_minus_alphas_cumprod
        )
        self.register_buffer("sqrt_recip_alphas", sqrt_recip_alphas)
        self.register_buffer("posterior_variance", posterior_variance)

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        前向一步加噪 q(x_t | x_0):
            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha_bar_t = extract(self.sqrt_alphas_cumprod, t, x_0.shape)
        sqrt_one_minus_alpha_bar_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_0.shape
        )
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise

    def p_losses(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        y: torch.Tensor,
        t: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
        p_uncond: float = 0.0,
        null_class_id: int = 10,
    ) -> torch.Tensor:
        """
        Classifier-Free Guidance (CFG) 噪声预测训练损失（MSE）：
            1) 随机采样 t ~ Uniform({0, ..., T-1})
            2) 随机采样 eps ~ N(0, I)，一步加噪得到 x_t
            3) 以概率 p_uncond 将样本标签 y 替换为空条件标记 null_class_id
            4) 用网络预测噪声 eps_theta(x_t, t, y_in)
            5) 计算预测噪声与真实噪声的 MSE
        """
        if not (0.0 <= p_uncond <= 1.0):
            raise ValueError(f"p_uncond must be in [0.0, 1.0], got {p_uncond}")

        if t is None:
            t = torch.randint(
                0, self.timesteps, (x_0.shape[0],), device=x_0.device, dtype=torch.long
            )
        if noise is None:
            noise = torch.randn_like(x_0)

        if p_uncond > 0.0:
            drop_mask = torch.rand(y.shape[0], device=y.device) < p_uncond
            y_in = torch.where(drop_mask, torch.full_like(y, null_class_id), y)
        else:
            y_in = y

        x_t = self.q_sample(x_0, t, noise=noise)
        pred_noise = model(x_t, t, y_in)
        return F.mse_loss(pred_noise, noise)

    def get_ddim_timesteps(self, num_steps: int, one_indexed: bool = False) -> list[int]:
        """
        构造 DDIM 采样实际走过的降序时间步子序列。
        - one_indexed=False（默认，代码内部索引）：0-indexed，含 T-1 与 0，如 10 步为 [999, 888, ..., 111, 0]。
        - one_indexed=True（面向人类/报告展示）：1-indexed，含 T 与 1，如 10 步为 [1000, 889, ..., 112, 1]。
        """
        if not (1 <= num_steps <= self.timesteps):
            raise ValueError(
                f"num_steps 必须在 [1, {self.timesteps}] 内，当前为 {num_steps}"
            )
        if num_steps == self.timesteps:
            seq_asc = list(range(self.timesteps))
        else:
            seq_asc = (
                torch.linspace(0, self.timesteps - 1, num_steps)
                .round()
                .long()
                .tolist()
            )
        seq_desc = list(reversed(seq_asc))
        if one_indexed:
            return [t + 1 for t in seq_desc]
        return seq_desc

    @torch.no_grad()
    def _sample_ddim_batch(
        self,
        model: nn.Module,
        x: torch.Tensor,
        y: torch.Tensor,
        seq_desc: list[int],
        eta: float,
        clip_x0: bool,
        show_progress: bool,
        cfg_scale: float = 1.0,
        null_class_id: int = 10,
    ) -> torch.Tensor:
        """
        对单个 batch 执行 DDIM 去噪，支持 Classifier-Free Guidance (CFG)：
            eps_cfg = eps_uncond + s * (eps_cond - eps_uncond)
        其中 s == 0.0 退化为空条件单次前向，s == 1.0 退化为条件单次前向，其余情况执行两次前向。
        """
        device = x.device
        batch_size = x.shape[0]
        y_null = (
            torch.full_like(y, null_class_id)
            if cfg_scale != 1.0
            else None
        )
        prev_desc = seq_desc[1:] + [-1]
        pairs = list(zip(seq_desc, prev_desc))
        if show_progress:
            pairs = tqdm(
                pairs,
                total=len(pairs),
                desc=f"DDIM ({len(seq_desc)} steps, s={cfg_scale:g})",
            )

        for t_curr, t_prev in pairs:
            t_tensor = torch.full((batch_size,), t_curr, device=device, dtype=torch.long)
            if cfg_scale == 0.0:
                pred_noise = model(x, t_tensor, y_null)
            elif cfg_scale == 1.0:
                pred_noise = model(x, t_tensor, y)
            else:
                eps_uncond = model(x, t_tensor, y_null)
                eps_cond = model(x, t_tensor, y)
                pred_noise = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

            alpha_bar_curr = self.alphas_cumprod[t_curr]
            alpha_bar_prev = (
                self.alphas_cumprod[t_prev]
                if t_prev >= 0
                else torch.tensor(1.0, device=device, dtype=alpha_bar_curr.dtype)
            )

            # 1) 反解前向重参数化公式，得到干净图像估计 x0_hat
            pred_x0 = (
                x - torch.sqrt(1.0 - alpha_bar_curr) * pred_noise
            ) / torch.sqrt(alpha_bar_curr)
            if clip_x0:
                pred_x0 = pred_x0.clamp(-1.0, 1.0)

            if t_prev < 0:
                x = pred_x0
                continue

            # 2) 更新到下一个保留时间点 t_prev（eta=0 时 sigma=0，为完全确定性轨迹）
            sigma = eta * torch.sqrt(
                (1.0 - alpha_bar_prev)
                / (1.0 - alpha_bar_curr)
                * (1.0 - alpha_bar_curr / alpha_bar_prev)
            )
            dir_xt = (
                torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0))
                * pred_noise
            )
            noise = torch.randn_like(x) if eta > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * pred_x0 + dir_xt + sigma * noise

        return x

    @torch.no_grad()
    def sample_ddim(
        self,
        model: nn.Module,
        y: torch.Tensor,
        device: torch.device,
        num_steps: int = 50,
        eta: float = 0.0,
        x_T: torch.Tensor | None = None,
        image_shape: tuple[int, int, int] = (1, 28, 28),
        batch_size: int | None = None,
        clip_x0: bool = False,
        show_progress: bool = True,
        return_timesteps: bool = False,
        cfg_scale: float = 1.0,
        null_class_id: int = 10,
    ) -> torch.Tensor | tuple[torch.Tensor, list[int]]:
        """
        Classifier-Free Guidance (CFG) DDIM 采样（默认 eta=0.0 确定性采样）。
        支持传入共享的初始噪声 x_T、标签 y、引导强度 cfg_scale 与可选 batch_size 分批采样。
        """
        if y.dim() != 1:
            raise ValueError(f"Expected 1D label tensor y, got shape {tuple(y.shape)}")

        total = y.shape[0]
        if x_T is not None:
            if x_T.shape[0] != total:
                raise ValueError(
                    f"x_T batch size ({x_T.shape[0]}) must match y length ({total})"
                )
            x_init = x_T
        else:
            x_init = torch.randn((total, *image_shape), device=device)

        seq_desc = self.get_ddim_timesteps(num_steps)

        if batch_size is None or batch_size >= total:
            samples = self._sample_ddim_batch(
                model=model,
                x=x_init.clone().to(device),
                y=y.to(device).long(),
                seq_desc=seq_desc,
                eta=eta,
                clip_x0=clip_x0,
                show_progress=show_progress,
                cfg_scale=cfg_scale,
                null_class_id=null_class_id,
            )
        else:
            chunks = []
            num_chunks = (total + batch_size - 1) // batch_size
            chunk_iter = range(0, total, batch_size)
            if show_progress:
                chunk_iter = tqdm(
                    chunk_iter,
                    total=num_chunks,
                    desc=f"DDIM ({num_steps} steps, s={cfg_scale:g}, bs={batch_size})",
                )
            for start in chunk_iter:
                end = min(start + batch_size, total)
                chunk_out = self._sample_ddim_batch(
                    model=model,
                    x=x_init[start:end].clone().to(device),
                    y=y[start:end].to(device).long(),
                    seq_desc=seq_desc,
                    eta=eta,
                    clip_x0=clip_x0,
                    show_progress=False,
                    cfg_scale=cfg_scale,
                    null_class_id=null_class_id,
                )
                chunks.append(chunk_out)
            samples = torch.cat(chunks, dim=0)

        if return_timesteps:
            return samples, [t + 1 for t in seq_desc]
        return samples

