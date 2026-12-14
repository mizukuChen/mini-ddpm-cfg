# mini-ddpm-cfg

基于 PyTorch 在 MNIST（0–9）上实现的 **Classifier-Free Guidance（CFG）去噪扩散模型**与多引导强度对比评测。模型在 [`mini-ddpm-conditional`](https://github.com/mizukuChen/mini-ddpm-conditional) 的轻量 U-Net 上将类别嵌入表扩展为 `0–9` 真实数字与独立空条件标记 `10`（总参数量 **4.200M**），训练时以 `p_uncond = 0.1` 随机丢弃类别条件，采样阶段在固定 **DDIM 50 步（$\eta=0$）** 下按 $\hat\epsilon_{\mathrm{cfg}} = \hat\epsilon_{\varnothing} + s(\hat\epsilon_y - \hat\epsilon_{\varnothing})$ 调节引导强度，并通过独立 MNIST 分类器（真实测试集准确率 **99.61%**）系统对比 **$s \in \{0, 1, 2, 4, 7, 10\}$** 下的条件准确率、倒数第二层 128 维特征类内成对距离与采样耗时。

完整实验分析、原理说明与可视化讨论请见实验报告：[REPORT.md](REPORT.md)。

> **Mini-DDPM 系列仓库导航**
> - 题目 1｜MNIST 无条件 DDPM：[mini-ddpm-mnist](https://github.com/mizukuChen/mini-ddpm-mnist)
> - 题目 2｜MNIST 类别条件 DDPM + DDIM：[mini-ddpm-conditional](https://github.com/mizukuChen/mini-ddpm-conditional)
> - 题目 3｜WebGPU 浏览器端部署：[mini-ddpm](https://github.com/mizukuChen/mini-ddpm)（[在线演示](https://mizukuChen.github.io/mini-ddpm/)）
> - 题目 4｜MNIST 无分类器引导（CFG）：**mini-ddpm-cfg**（当前仓库）
> - 题目 5–8｜CIFAR-10 VAE / LDM / 潜空间消融 / CFG：[mini-ddpm-cifar](https://github.com/mizukuChen/mini-ddpm-cifar)

---

## 1. 项目目录结构

```text
mini-ddpm-cfg/
├── core/               # 核心模块：unet.py (含空条件索引 10 的 MiniUNet), diffusion.py (CFG 训练 + DDIM 采样), ema.py
├── train/              # train.py (p_uncond 条件丢弃训练), sample.py (支持 --cfg-scale 采样), eval_cfg.py (多引导强度评测)
├── classifier/         # 独立 MNIST 分类器：net.py (含倒数第二层 extract_features), train.py, eval_utils.py
├── model/              # 正式权重：ddpm_cfg_mnist.pt, mnist_classifier.pt
├── outputs/            # 训练日志/曲线、outputs/eval_cfg/ 对比图表、汇总与失败图
├── REPORT.md           # 实验报告
├── requirements.txt    # 依赖清单
└── README.md           # 项目说明与复现指南
```

---

## 2. 环境配置

推荐使用 Conda（Python 3.11）：

```bash
conda create -n mini-ddpm python=3.11 -y
conda activate mini-ddpm

# 方式 A：本地仅 CPU 环境
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install matplotlib tqdm numpy pillow scipy

# 方式 B：云端已预装 GPU 版 PyTorch (2.x) 镜像（避免覆盖 CUDA 版 PyTorch）
pip install matplotlib tqdm numpy pillow scipy
```

---

## 3. 复现步骤

> 以下命令均在项目根目录 `mini-ddpm-cfg/` 下通过 `python -m` 运行，脚本自动检测 CUDA / CPU，并优先复用 `../_shared/datasets` 或同级 `../mini-ddpm-mnist/data` 中的 MNIST 数据集（若均不存在则自动下载至 `./data`）。

### 3.1 本地 CPU 快速冒烟验证
```bash
python -m train.train --smoke
python -m train.eval_cfg --smoke
```

### 3.2 正式训练
```bash
# 训练 CFG Mini-DDPM（40 epochs + EMA=0.999 + CosineLR + p_uncond=0.1，RTX 4090 约 9.7 分钟）
python -m train.train --epochs 40 --batch-size 128 --lr 2e-4 --ema-decay 0.999 --p-uncond 0.1 --sample-every 10 --num-workers 4
```

### 3.3 指定引导强度生成样本
```bash
# 单数字模式：指定数字 7，DDIM 50 步，CFG 引导强度 s=2.0（默认加载 EMA 权重）
python -m train.sample --digit 7 --num-samples 16 --steps 50 --cfg-scale 2.0 --seed 42

# 全类别网格模式：一次生成 0-9 每类 10 张（10×10 网格）
python -m train.sample --grid-all --per-class 10 --steps 50 --cfg-scale 2.0 --seed 42
```

### 3.4 复现 $s \in \{0, 1, 2, 4, 7, 10\}$ 全量对比评测
```bash
# 固定权重与 DDIM 50 步，共享 1,000 组初始噪声与标签（每类 100 张），预热 1 次 + 重复 5 次取中位数
python -m train.eval_cfg --cfg-scales 0 1 2 4 7 10 --steps 50 --per-class 100 --batch-size 128 --warmup 1 --repeats 5
```
运行完成后将在 `outputs/eval_cfg/` 下输出 `eval_summary.json` / `.csv` / `.md`、未筛选样本网格图、同噪声跨引导强度演进对比图、权衡曲线图与错判样本拼图。

---

## 4. 核心实验结果速览

- **CFG 模型规模**：`4,199,809` 参数（`4.200M`，`p_uncond=0.1`，`null_class_id=10`），RTX 4090 训练 `40 epochs / 18,720 steps`（`582.26 s`），MSE Loss 由 `1.2342 → 0.0200`
- **独立 MNIST 分类器**：复用题目 2 权重，真实 MNIST 测试集（10,000 张）准确率 **99.61%**
- **多引导强度对比结果**（RTX 4090，DDIM `50` 步，`eta=0.0`，`batch_size=128`，1,000 张/组，`warmup=1`，`repeats=5` 中位数）：

| CFG Scale ($s$) | NFE / 步 | 总 NFE | 总体准确率 (%) | 类内 L2 距离 | 类内余弦距离 | 中位耗时 (s) | ms / 图 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **0** | 1 | 50 | 9.70 | 56.3521 | 0.6227 | 1.868 | 1.87 |
| **1** | 1 | 50 | 96.60 | 31.8436 | 0.1606 | 1.875 | 1.88 |
| **2** | 2 | 100 | **100.00** | 25.7293 | 0.0817 | 3.734 | 3.73 |
| **4** | 2 | 100 | **100.00** | 22.7142 | 0.0588 | 3.736 | 3.74 |
| **7** | 2 | 100 | **100.00** | 21.1916 | 0.0509 | 3.796 | 3.80 |
| **10** | 2 | 100 | **100.00** | 20.2402 | 0.0472 | 3.742 | 3.74 |

**跨引导强度演进对比与权衡曲线：**

![同一批固定初始噪声跨 CFG 强度对比](outputs/eval_cfg/comparison_cfg_0_9.png)

![CFG 准确率、多样性与耗时权衡曲线](outputs/eval_cfg/cfg_acc_diversity_tradeoff.png)

---

## 参考资料
- Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance*. [arXiv:2207.12598](https://arxiv.org/abs/2207.12598)
- Ho, J., Jain, A., & Abbeel, P. (2020). *Denoising Diffusion Probabilistic Models* (DDPM). [arXiv:2006.11239](https://arxiv.org/abs/2006.11239)
- Song, J., Meng, C., & Ermon, S. (2020). *Denoising Diffusion Implicit Models* (DDIM). [arXiv:2010.02502](https://arxiv.org/abs/2010.02502)
