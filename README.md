# DF-SSGNO Core Project

这个目录是从主工程中抽出来的一个精简版可读工程，只保留三类核心算法文件：

1. 原版 DF-SSGNO
2. 基线模型：FNO、U-Net、IUFNO
3. Lite 轻量化版本：Lite Edge 和 Lite Edge Banded

目标不是替代主工程，而是把真正需要阅读和复用的核心算法单独放在一个直观目录里，避免在主工程的大量实验分支和原型之间来回跳转。

## 目录结构

- `dfssgno_core/original/`: 原版 DF-SSGNO 核心算法
- `dfssgno_core/baselines/`: 三个 baseline
- `dfssgno_core/lite/`: 轻量化版本
- `dfssgno_core/spectral/`: 共享谱工具
- `dfssgno_core/factory.py`: 统一构建入口

## 包含内容

### 原版 DF-SSGNO

- `dfssgno.py`
- `ifrk4.py`
- `pi_block.py`
- `spectral_linear.py`

### Baselines

- `fno.py`
- `unet.py`
- `iufno.py`

### Lite 轻量化版本

- `lite_edge.py`
- `lite_edge_banded.py`
- `structured_physics_linears.py`
- `structured_physics_utils.py`

## 设计原则

- 只保留当前阅读和复用最核心的算法文件
- 不把主工程里的所有实验原型整包复制过来
- 内部 import 全部改成 `dfssgno_core.*`，确保这是一个独立可读的小工程
- 原版 DF-SSGNO 这里保留了最新的 exact-path acceleration refresh 实现，也就是：
  - Pi block FFT 融合
  - eval/no_grad 推理态缓存

## 安装

在这个目录下执行：

```bash
pip install -e .
```

或者：

```bash
pip install -r requirements.txt
pip install -e .
```

依赖只需要：

- Python >= 3.11
- PyTorch

## 使用示例

```python
from dfssgno_core.factory import build_core_model

model = build_core_model("dfssgno", channel_count=1)
lite_model = build_core_model("lite_edge", channel_count=1)
baseline = build_core_model("fno", channel_count=1)
```

## 与主工程的关系

这个目录中的文件是从主工程抽取出来的可读镜像，不会自动和主工程双向同步。后续如果主工程里的核心算法继续演进，需要手动同步到这里。

## 训练与评测 demo

这个精简工程现在包含一个可直接运行的四 PDE demo 脚本：`scripts/demo_train_four_pdes.py`。

它会基于 `apebench` 的 physical scenarios 生成四类 PDE 数据，训练当前仓库里的 PyTorch 模型，并输出：

- checkpoint / history / metadata
- rollout nRMSE 曲线
- 长期物理量曲线（RMS、能量、enstrophy、mass 等）
- 能谱演化图和最终能谱对比图
- 单模型 summary 报告和多模型 comparison 报告

直接运行：

```bash
python scripts/demo_train_four_pdes.py
```

一次跑多个模型并自动生成 cross-model comparison：

```bash
python scripts/demo_train_four_pdes.py --model-types dfssgno fno unet iufno lite_edge lite_edge_banded
```

默认输出目录：

- `runs/apebench_four_pdes/<model_type>/...`
- `reports/apebench_four_pdes/<model_type>/summary.md`
- `reports/apebench_four_pdes/comparison.md`

如果你只想在仓库里保留最终正式报告，通常只需要保留 `comparison.md` 和各模型的 `summary.md`，训练产生的 `runs/...` 与中间图表产物适合本地保存、不建议提交。

如果只想跑部分 PDE，例如 Kolmogorov 和 KS：

```bash
python scripts/demo_train_four_pdes.py --pdes kolmogorov_2d kuramoto_sivashinsky_1d
```

如果想复用已生成结果并跳过已有任务：

```bash
python scripts/demo_train_four_pdes.py --skip-existing
```

如果只想复用已有 checkpoint 重新评估和刷新图表、summary、comparison：

```bash
python scripts/demo_train_four_pdes.py --reuse-training-artifacts
```

## Lite 模型说明

当前仓库里的 lite 路线现在分成两层：

- 历史保留的 Kolmogorov 专用原型：`DFSSGNOKolmogorovLiteEdgePrototype` / `DFSSGNOKolmogorovLiteEdgeBandedPrototype`
- 训练脚本里默认调用的通用 structured lite：`lite_edge` / `lite_edge_banded`

通用 structured lite 会按 PDE 自动切换结构化线性骨架：

- Kolmogorov 2D / Decaying Turbulence 2D：2D viscous linear skeleton
- Burgers 2D：2-channel 2D viscous linear skeleton
- Kuramoto-Sivashinsky 1D：1D KS linear skeleton

因此 `lite_edge` 和 `lite_edge_banded` 已经可以直接参加四 PDE 对比，不再局限于 Kolmogorov 2D。

## Included results

This standalone clean repository already contains one formal four-PDE DF-SSGNO result bundle:

- `reports/formal_four_pdes/dfssgno/`
- `reports/formal_four_pdes/comparison.md`
- `reports/formal_four_pdes/comparison.json`
- `runs/formal_four_pdes/dfssgno/`

## GitHub 发布

这个目录现在已经是一个更适合单独上传的最小项目形态，额外补了：

- `requirements.txt`
- `.gitignore`
- `scripts/smoke_test_models.py`
- `scripts/export_standalone_repo.py`

你可以先在这个目录下运行：

```bash
python scripts/smoke_test_models.py
```

如果你要把它作为新仓库上传，建议把这个目录单独复制到一个新的仓库根目录，然后执行：

```bash
git init
git add .
git commit -m "Initial clean DF-SSGNO core release"
```

也可以先用导出脚本把当前 clean project 复制到仓库外的一个独立目录：

```bash
python scripts/export_standalone_repo.py --out /absolute/path/to/dfssgno-core
```

当前环境里没有可直接使用的 GitHub CLI 登录能力，所以我不能在这一步替你自动创建远端 GitHub 仓库并 push，但本地项目结构已经按独立仓库准备好了。