<div align="center">

# `vramfit`

**1 秒启动、零权重下载、零外部依赖的 LLM / VLM / 视觉微调显存估算器、硬件适配矩阵与 OOM 诊断工具。**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-238636.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml/badge.svg)](https://github.com/llwwx/vramfit/actions/workflows/ci.yml)

[English](README.md) · **简体中文**

<br/>

<img src="assets/terminal-demo.svg" alt="vramfit 终端演示：硬件适配矩阵与 OOM 处方引擎" width="100%"/>

</div>

---

## 为什么选择 `vramfit`？

市面上大多数工具（如 `llmfit` 或 KV-Cache 计算器）只关心**推理显存**。而**训练与微调的 OOM 根因完全不同**：优化器状态、FP32 主权重、梯度缓存、Eager Attention 平方级膨胀、大词表交叉熵 Logits 显存尖峰、DPO 参考模型副本，以及高分辨率/高光谱视觉 Patch 立方体。

`vramfit` 在 **5 毫秒内**回答核心问题：**“这套微调配置会不会 OOM？打开哪些参数刚好能塞进我的显卡？”**——且**零第三方运行时依赖**、**零权重下载**。

- **零依赖、瞬时启动**：纯 Python 3.10+ 标准库实现，不依赖 `torch`、`transformers`、`safetensors` 或 `rich`。可在登录节点、本地笔记本或 CI 流水线中用 `uvx vramfit` / `pipx run vramfit` 秒开。
- **零权重下载**：支持 **29 个内置主流预设**、裸参数规模估算（`7b`、`1.5b`、`350m`）、本地 `config.json`，以及 HuggingFace Hub `config.json` 轻量拉取（2.5s 超时、本地缓存 `~/.cache/vramfit/configs/`，原生支持 `HF_ENDPOINT` 国内镜像与 `HF_TOKEN`）。
- **大词表 FP32 Logits 尖峰与 `--chunked-ce`（Liger-Kernel）**：单独拆分展示 `Vocab Logits Peak` `(B, S, V)` 显存尖峰——以 Qwen2.5（`vocab=152,064`, `B=4, S=4096`）为例，标准 Cross-Entropy 会产生约 **13.9 GB** 瞬时尖峰；开启 `--chunked-ce` 后可无损压缩 **>95%**。
- **DPO 参考模型 vs PEFT 适配器共享**：精确区分 **Full DPO**（需额外冻结参考模型副本 + 2× 激活批次）与 **DPO-LoRA / DPO-QLoRA**（TRL 通过关闭适配器共享基座权重，参考模型额外显存为 0）。
- **多模态 VLM 与遥感高光谱视觉建模**：支持 `--image-size`、`--patch-size` 与 `--in-channels`（如 13 波段 Sentinel-2 或 100+ 波段高光谱 HSI 立方体），动态精确计算 Conv2d Patch Embedding 参数/梯度增量、输入立方体激活与视觉 Token 数量。
- **反事实 OOM 处方引擎 + `--export` 一键导出**：自动模拟低损耗省显存开关、生成最小可行组合方案（及多卡 ZeRO-3 方案），并一键导出可直接运行的 **LLaMA-Factory**、**TRL**、**TorchTune** 和 **Accelerate** 训练配置/命令。

---

## 快速开始

```bash
# 无需安装，直接运行（uv / pipx）
uvx vramfit
pipx run vramfit

# 或通过 pip 安装
pip install vramfit
```

直接运行 `vramfit`（或 `vramfit matrix`），自动探测本机 GPU（Windows/Linux `nvidia-smi`、Apple Silicon 统一内存 `sysctl` 或 AMD `rocm-smi`），立即生成全尺寸**硬件适配矩阵**与二分搜索得到的**最大安全上下文长度（Max Seq）**：

```bash
vramfit                                    # 自动探测本机 GPU 并输出硬件适配矩阵
vramfit matrix --vram 24 --category llm    # 指定 24 GB 显存（仅看 LLM）
vramfit matrix --vram 80 --gpus 4 --zero 3 # 4 卡 80 GB + ZeRO-3 适配矩阵
```

---

## 常用实战命令

### 1. 大词表 LLM 微调与 Liger-Kernel（`--chunked-ce`）
```bash
# 诊断 Qwen2.5-7B 在长上下文大 Batch 下的 Logits OOM 尖峰
vramfit qwen2.5-7b --method lora --batch-size 4 --seq-len 4096 --vram 24

# 开启融合分块交叉熵（Liger-Kernel）+ 梯度检查点
vramfit qwen2.5-7b --method lora --batch-size 4 --seq-len 4096 --chunked-ce --grad-checkpointing --vram 24
```

### 2. DPO 偏好对齐（全量 DPO vs 共享基座 QLoRA DPO）
```bash
# 全量 DPO（2x 激活批次 + 冻结参考模型副本）
vramfit llama-3.1-8b --method dpo --grad-checkpointing --vram 80

# DPO-QLoRA（复用 4-bit 基座作为参考模型，省去双份权重）
vramfit llama-3.1-8b --method dpo-qlora --grad-checkpointing --chunked-ce --vram 16
```

### 3. 高分辨率 VLM 与遥感高光谱 Vision 微调
```bash
# Qwen2.5-VL-7B：每样本 2 张 768px 图像 + 解冻视觉编码器
vramfit qwen2.5-vl-7b --method qlora --images-per-sample 2 --image-size 768 --train-vision --ckpt --vram 24

# 100 波段高光谱 ViT-Large（512×512, patch=16, batch=8）
vramfit vit-large --method full --image-size 512 --patch-size 16 --in-channels 100 --batch-size 8 --vram 16
```

### 4. 一键导出训练配置 / 启动命令（`--export`）
```bash
# 导出 LLaMA-Factory YAML（配合 --quiet 可直接重定向保存）
vramfit qwen2.5-7b -m qlora --ckpt --chunked-ce --export llamafactory --quiet > train_config.yaml

# 导出 TRL / TorchTune / Accelerate 启动命令
vramfit qwen2.5-vl-7b -m dpo-qlora --ckpt --chunked-ce --export trl
vramfit llama-3.1-8b -m full --ckpt --chunked-ce --gpus 4 --zero 3 --export torchtune
vramfit mistral-7b -m lora --ckpt --gpus 2 --zero 2 --export accelerate
```

### 5. 任意 HuggingFace 仓库、裸参数规模与 CI 显存门禁
```bash
# 任意 HuggingFace 模型（仅拉取 config.json，支持 HF_ENDPOINT 镜像）
HF_ENDPOINT=https://hf-mirror.com vramfit Qwen/Qwen2.5-Coder-14B-Instruct --method qlora --ckpt --vram 16

# 裸参数规模启发式估算（GQA + SwiGLU 架构缩放）
vramfit 12b --method qlora --ckpt --seq-len 4096 --vram 16

# 机器可读 JSON + CI OOM 门禁（超显存返回退出码 1）
vramfit qwen2.5-7b -m qlora --ckpt --chunked-ce --vram 16 --fail-on-oom --json
```

---

## 解析显存建模概览

所有分量均以字节精确计算并以二进制 GiB（$1024^3$ 字节，与 `nvidia-smi` 一致）展示。完整推导见 [ARCHITECTURE.md](ARCHITECTURE.md)。

| 显存分量 | 建模细节 |
|---|---|
| **模型权重** | `bf16`/`fp16`（2 B/p）、`fp32`（4 B/p）、`8-bit`（线性层 1.05 B/p + 词嵌入/lm_head 2 B/p）、`4-bit NF4`（线性层 0.56 B/p + 未量化词嵌入/lm_head/Norm 保持 16-bit） |
| **DPO 参考权重** | Full `dpo` 分配 1× 冻结副本；`dpo-lora` / `dpo-qlora` 为 `0 GB`（适配器切换共享基座） |
| **LoRA 适配器** | 基于 GQA `(h, h_kv, h_ffn, r, targets)` 精确推导每层参数量，以 `fp32`（4 B/p）存储 |
| **梯度与优化器** | 混合精度全参（2B 梯度 + 12B AdamW 主权重/一二阶矩；8-bit AdamW 2.1B；Paged 0.6B；SGD 8B；Adafactor 4B）或仅作用于 `P_lora` |
| **激活值** | Megatron-LM GQA + SwiGLU 逐层公式、FlashAttention-2 $O(S)$ vs Eager $O(S^2)$、梯度检查点（$L$ 边界 + 1.5 层重计算）、DPO $2B$ 样本翻倍 |
| **词表 Logits 尖峰** | 标准 CE：$B_{\text{eff}} S_{\text{eff}} V (b_a + 4)$；`--chunked-ce`（Liger-Kernel）自适应分块，尖峰降低 **>85%** |
| **视觉 / 高光谱** | 精确 Conv2d Patch Embedding 增量 $(C_{\text{new}} p_{\text{new}}^2 - C_0 p_0^2) H_v$、位置编码增量、输入立方体与 Conv2d 反向缓存及视觉 Token 数 |
| **ZeRO 与运行时开销** | ZeRO-1（优化器 $/N$）、ZeRO-2（优化器+梯度 $/N$）、ZeRO-3（全分片 $/N$ + 单层 All-Gather）、CPU 卸载、CUDA 上下文与 PyTorch 分配器碎片 |

---

## 内置预设模型（29 个）

运行 `vramfit --list-presets` 查看完整列表：

- **LLM（19 个）**：`smollm2-135m`、`qwen2.5-0.5b/1.5b/3b/7b/14b/32b/72b`、`qwen3-8b/32b`、`llama-3.2-1b/3b`、`llama-3.1-8b/70b`、`llama-3.3-70b`、`deepseek-r1-distill-7b/32b`、`mistral-7b`、`gemma-2-9b`
- **生成式 VLM（5 个）**：`paligemma2-3b`、`qwen2.5-vl-3b`、`qwen2.5-vl-7b`、`llava-1.5-7b`、`internvl2.5-8b`
- **视觉与多模态主干（5 个）**：`vit-base`、`swin-large`、`vit-large`、`vit-huge`、`clip-vit-l-14`

---

## 本地开发与测试

```bash
git clone https://github.com/llwwx/vramfit.git
cd vramfit
uv sync --extra dev

# 代码检查、单元测试、Hypothesis 属性测试与经验基准校准测试
uv run ruff check src tests scripts
uv run pytest -v

# 重新生成终端演示 SVG
uv run python scripts/generate_demo_svg.py
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
