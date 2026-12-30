<img src="assets/banner.zh-CN.svg" alt="vramfit · 预约显卡前，先算清批量和显存" width="100%">

[English](README.md) · **简体中文** · [CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml) · [许可](LICENSE)

**离线估算单卡训练显存，比较梯度检查点的影响，把目标批量精确分配到显卡与累积步。**

[一分钟规划](#一分钟规划每次更新使用的-24-个样本) · [为什么需要 vramfit？](#为什么需要-vramfit) · [快速上手](#快速上手) · [解读结果](#解读结果) · [输入、输出与退出码](#输入输出与退出码) · [发布前验证](#发布前验证)

## 一分钟规划每次更新使用的 24 个样本

用一张 16 GB 显卡微调模型时，如何保持每次优化器更新使用 24 个样本？在仓库根目录用 Python 3.10 或更新版本运行以下命令。内置模型预设和手动显存预算让这次估算可以离线完成，无需显卡。

```bash
python -m pip install .
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --target-batch 24 --offline --no-color
```

```text
Batch plan: 3 samples/GPU x 1 GPU x 8 accumulation steps = 24
[ TIGHT FIT ]  15.52 GB / 16.00 GB (97.0%)  —  0.48 GB headroom (fragmentation risk)
```

<img src="assets/concept.zh-CN.svg" alt="单卡每次更新 24 个样本，16 GB 预算下按 3 × 8 组织，估算余量为 0.48 GB。预算改为 14 GB 后得到 2 × 12。" width="100%">

这是命令的实际输出摘录。估算余量只有 0.48 GB。把预算改为 `--vram 14`，给其他进程留出 2 GB 后，方案变为每卡 2 个样本、累积 12 次。两种方案都需要实测训练峰值。


## 为什么需要 vramfit？

模型权重放得下，激活却可能耗尽显存。加长序列会改变 logits 峰值，优化器分片又只影响部分开销。预约 GPU 试跑前，先逐项检查显存构成。

| 需要做的决定 | 查看依据 |
| --- | --- |
| 保持每次更新的样本量 | 在[批量规划](#精确分配全局批量)中对照卡数、单卡批量和累积步数。 |
| 解释显存为什么不足 | 先看[显存模型](#解析显存建模概览)中的激活和 logits 两项。 |
| 尝试其他起点 | 从[内置预设](#内置预设模型29-个)中挑选模型比较。 |

## 快速上手

```bash
git clone https://github.com/llwwx/vramfit.git
cd vramfit
python -m pip install .
```

```bash
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --offline --no-color
vramfit matrix --vram 24 --category llm --offline
```

```text
[ FITS COMFORTABLY ]  10.03 GB / 16.00 GB (62.7%)  —  5.97 GB headroom
Estimated Peak / GPU       10.03G
```
以上是第一条指令的实际输出摘录。扩大训练规模前，请用显存峰值实测结果核对估算。

<img src="assets/demo.zh-CN.svg" alt="单卡批量为 1 时，打开梯度检查点将估算峰值从 17.72 GB 降至 10.03 GB。" width="100%">

图中两次估算都使用内置模型、手动指定的 16 GB 预算、每卡批量 1、bf16 和 2048 个词元。仅第二次开启 `--ckpt`。`--fail-on-oom` 让首次超预算估算返回退出码 1。另见[完整终端示例](assets/terminal-demo.svg)。

## 解读结果

梯度检查点用额外计算换取更少的驻留激活。估算的激活项从 8.49G 降至 1.27G，总量还包含其他组件和预留开销。确定实际限额前应实测一个训练步骤。

```python
from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, TrainConfig
from vramfit.resolver import resolve_model

arch = resolve_model("qwen2.5-7b", offline=True)
gpu = HardwareSpec("Example", 16.0, backend="manual")
config = TrainConfig(method="qlora", grad_checkpointing=True)
result = estimate_vram(arch, config, gpu)
assert round(result.per_gpu_gb, 2) == 10.03
```

安装后可将这条命令加入 CI，检查示例是否通过。

```bash
python -m vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --offline --fail-on-oom --json
```

## 输入、输出与退出码

| 项目 | 约束 |
| --- | --- |
| `--offline` | 使用内置预设或已有缓存配置，无需下载模型权重。 |
| `--vram` | 指定每卡预算，使不同环境的估算可以复核。 |
| `--json` / `--fail-on-oom` | 读取 `breakdown.fit_status`。超预算时可让任务失败。 |

`0` 成功 · `1` 启用 `--fail-on-oom` 后估算超预算，或目标批量无法在预算内实现 · `2` 输入无效或无法解析模型。

开启梯度检查点后 `breakdown` 的部分字段

```json
{"per_gpu_gb": 10.032, "gpu_vram_gb": 16.0, "utilization_pct": 62.7, "headroom_gb": 5.968, "fit_status": "FITS COMFORTABLY"}
```

## 精确分配全局批量

每卡批量 × 数据并行卡数 × 梯度累积步数 = 每次更新的总样本数。DPO 按偏好样本对计数。以下命令保持每次更新使用 24 个样本，在两张卡上分摊计算并生成 LLaMA-Factory 配置模板。

```bash
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --gpus 2 --target-batch 24 --offline --export llamafactory --json
```

报告中的 `batch_plan` 对象如下。导出的每卡批量和梯度累积步数分别为 `3` 和 `4`。

```json
{"target_batch": 24, "num_gpus": 2, "batch_size": 3, "grad_accum": 4, "feasible": true}
```

- `--target-batch` 用于单个模型，不能与 `--batch-size` 或 `--grad-accum` 并用。目标为 1 到 2,147,483,647 的整数，须能被卡数整除。
- 规划器固定训练方法、序列长度和卡数，选出能整分目标且未超预算的最大每卡批量，包含 `TIGHT FIT`。预算按每卡总显存计算，其他任务占用的显存需自行扣除。
- 即使每卡 1 个样本仍超预算时，`batch_plan.feasible` 为 `false`。报告保留最小批量的诊断，退出码为 `1`，不生成配置。`--export ... --quiet` 在这种情况下只写标准错误流。
- 手动指定批量的模式保持原有 JSON 结构。采纳调整每卡批量的建议时，用建议中的两个参数替换 `--target-batch`。使用导出模板前，请确认实际进程数、训练框架选项和数据路径。

Python 中可接续上文 `arch`、`config` 和 `gpu` 的定义运行以下示例。

```python
from vramfit.planner import plan_batch

plan = plan_batch(arch, config, gpu, target_batch=24)
assert plan.feasible and plan.config.effective_batch_size == 24
```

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
# Hugging Face 仓库（仅拉取 config.json 并缓存，可用 HF_ENDPOINT 指定镜像）
vramfit Qwen/Qwen2.5-Coder-14B-Instruct --method qlora --ckpt --vram 16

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
uv sync --locked --extra dev

# 代码检查、单元测试、Hypothesis 属性测试与经验基准校准测试
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# 重新生成终端演示 SVG
uv run python scripts/generate_demo_svg.py
```

## 边界与排查

实际峰值随框架版本、内核、激活检查点、分布式通信和数据长度变化；模型预设与裸参数估算可能偏离真实架构。没有检测到 GPU 时将显示参考预算，按目标显卡传入 `--vram`。导出配置是起点，应核实框架参数和数据路径后进行小批次实测。

## 贡献

报告估算偏差时附模型配置、完整命令、软硬件版本、实测峰值及测量口径。运行 `python -m pip install ".[dev]"`、`python -m pytest`。

[提交问题](https://github.com/llwwx/vramfit/issues) · [MIT 许可证](LICENSE)

## 发布前验证

<img src="assets/badges.zh-CN.svg" height="22" alt="vramfit 0.1.0 · Python · 标准库 · Ruff">

在独立环境中，从干净的仓库根目录运行。完整平台组合见 [CI 配置](.github/workflows/ci.yml)。

```bash
python -m pip install ".[dev]" build "ruff==0.17.7"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## 开源许可

[MIT](LICENSE)
