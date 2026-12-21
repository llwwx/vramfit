# vramfit · 训练显存估算器

**训练前估算显存，定位 OOM 风险并比较省显存配置。**

[![CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/vramfit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-stdlib-only-0A7E8C)](pyproject.toml)

[English](README.md) · **简体中文**

从 LLM、VLM 到视觉与高光谱模型，vramfit 用解析内存模型分解权重、梯度、优化器、激活与词表 Logits 的峰值显存。不下载模型权重，不需要 PyTorch 或真实 GPU；远程模型仅在需要时获取配置。

- 硬件适配矩阵：比较模型、显存预算与上下文长度。
- 支持 Full / LoRA / QLoRA / DPO，计算多卡 ZeRO 分片和视觉输入开销。
- 给出可检查的缓解方案、JSON 输出及训练工具配置导出。

<p align="center"><img src="assets/terminal-demo.svg" alt="Actual vramfit terminal demonstration" width="860"></p>
## 安装与快速验证

~~~bash
git clone https://github.com/llwwx/vramfit.git
cd vramfit
python -m pip install .
~~~

~~~bash
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --offline --no-color
vramfit matrix --vram 24 --category llm --offline
~~~

~~~text
[ FITS COMFORTABLY ]  10.03 GB / 16.00 GB (62.7%)  —  5.97 GB headroom
Estimated Peak / GPU       10.03G
~~~
第一条指令的实际输出摘录；这是估算值，不代表实测训练峰值。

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

### 4. 导出训练配置 / 启动命令模板（`--export`）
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


## 边界与排查

实际峰值随框架版本、内核、激活检查点、分布式通信和数据长度变化；模型预设与裸参数估算可能偏离真实架构。没有检测到 GPU 时将显示参考预算，按目标显卡传入 `--vram`。导出配置是起点，应核实框架参数和数据路径后进行小批次实测。

## 贡献

报告估算偏差时附模型配置、完整命令、软硬件版本、实测峰值及测量口径。运行 `python -m pip install ".[dev]"`、`python -m pytest`。

[提交问题](https://github.com/llwwx/vramfit/issues) · [MIT 许可证](LICENSE)
