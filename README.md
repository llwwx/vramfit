# vramfit

**Estimate training VRAM before launching a fine-tuning run.**

[![CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/llwwx/vramfit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-238636)](LICENSE)
[![Runtime](https://img.shields.io/badge/Runtime-stdlib-only-0A7E8C)](pyproject.toml)

**English** · [简体中文](README.zh-CN.md)

Analyze model weights, gradients, optimizer states, activation memory and vocabulary-logit spikes for LLM, VLM, vision and hyperspectral fine-tuning. No weight download, PyTorch or actual GPU required; remote models fetch only configuration if requested.

- Hardware Fit Matrix compares model, VRAM budget and context length.
- Full, LoRA, QLoRA and DPO modeling with ZeRO sharding and visual input costs.
- Counterfactual mitigation suggestions, JSON reports and training-framework export.

<p align="center"><img src="assets/terminal-demo.svg" alt="Actual vramfit terminal demonstration" width="860"></p>
## Install and verify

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
Actual output excerpt from the first command. These are analytical estimates, not measured GPU peaks.

## Real-World Recipes

### 1. LLM QLoRA / LoRA + Liger-Kernel (`--chunked-ce`)
```bash
# Diagnose a large-vocab OOM spike on Qwen2.5-7B
vramfit qwen2.5-7b --method lora --batch-size 4 --seq-len 4096 --vram 24

# Apply Fused / Chunked Cross-Entropy (Liger-Kernel) + Gradient Checkpointing
vramfit qwen2.5-7b --method lora --batch-size 4 --seq-len 4096 --chunked-ce --grad-checkpointing --vram 24
```

### 2. DPO Fine-Tuning (Full vs. Shared-Base QLoRA)
```bash
# Full DPO (2x activation batch + frozen reference model copy)
vramfit llama-3.1-8b --method dpo --grad-checkpointing --vram 80

# DPO-QLoRA (shares 4-bit base model as ref via adapter disabling)
vramfit llama-3.1-8b --method dpo-qlora --grad-checkpointing --chunked-ce --vram 16
```

### 3. High-Resolution VLM & Hyperspectral Remote-Sensing Vision
```bash
# Qwen2.5-VL-7B with 2 high-res images/sample and trainable vision tower
vramfit qwen2.5-vl-7b --method qlora --images-per-sample 2 --image-size 768 --train-vision --ckpt --vram 24

# 100-band Hyperspectral ViT-Large (512x512, patch 16, batch 8)
vramfit vit-large --method full --image-size 512 --patch-size 16 --in-channels 100 --batch-size 8 --vram 16
```

### 4. Export Training Config Templates (`--export`)
```bash
# LLaMA-Factory YAML (pipe directly with --quiet)
vramfit qwen2.5-7b -m qlora --ckpt --chunked-ce --export llamafactory --quiet > train_config.yaml

# TRL, TorchTune, or Accelerate commands
vramfit qwen2.5-vl-7b -m dpo-qlora --ckpt --chunked-ce --export trl
vramfit llama-3.1-8b -m full --ckpt --chunked-ce --gpus 4 --zero 3 --export torchtune
vramfit mistral-7b -m lora --ckpt --gpus 2 --zero 2 --export accelerate
```

### 5. Any HuggingFace Repo, Raw Parameter Size, or CI Gate
```bash
# Any HuggingFace config.json (zero weight downloads, cached locally)
vramfit Qwen/Qwen2.5-Coder-14B-Instruct --method qlora --ckpt --vram 16

# Raw parameter count heuristic (GQA SwiGLU scaling)
vramfit 12b --method qlora --ckpt --seq-len 4096 --vram 16

# Machine-readable JSON + CI OOM gate (exits with code 1 if OOM)
vramfit qwen2.5-7b -m qlora --ckpt --chunked-ce --vram 16 --fail-on-oom --json
```

---

## Analytical Memory Model

All values are computed in bytes and reported in binary gigabytes (GiB, $1024^3$ bytes, matching `nvidia-smi`). See [ARCHITECTURE.md](ARCHITECTURE.md) for complete derivations.

| Component | Modeled Behavior |
|---|---|
| **Model Weights** | `bf16`/`fp16` (2 B/p), `fp32` (4 B/p), `8-bit` (1.05 B/p linear + 2 B/p embed/head), `4-bit NF4` (0.56 B/p linear + 2 B/p unquantized embeddings, untied `lm_head`, norms) |
| **Ref Model Weights** | Full `dpo`: 1× frozen base copy; `dpo-lora` / `dpo-qlora`: `0 GB` (shared base via adapter disabling) |
| **LoRA Adapters** | Exact per-layer count from GQA `(h, h_kv, h_ffn, r, targets)` in `fp32` (4 B/param) |
| **Gradients & Optimizer** | Mixed-precision Full FT (`2B` grad + `12B` AdamW master/m/v; `2.1B` 8-bit AdamW; `0.6B` paged; `8B` SGD; `4B` Adafactor) or PEFT-only (`P_lora`) |
| **Activations** | Megatron-LM GQA + SwiGLU per-layer formula, FlashAttention-2 $O(S)$ vs. eager $O(S^2)$, Gradient Checkpointing ($L$ boundaries + 1.5 recomputed layer), DPO $2B$ pair doubling |
| **Vocab Logits Peak** | Standard CE: $B_{\text{eff}} S_{\text{eff}} V (b_a + 4)$; `--chunked-ce` (Liger-Kernel): adaptive token chunking collapsing peak by **>85%** |
| **Vision / Hyperspectral** | Exact Conv2d patch-embed delta $(C_{\text{new}} p_{\text{new}}^2 - C_0 p_0^2) H_v$, positional embed delta, input cube + Conv2d backward buffers, visual token count |
| **ZeRO & Overhead** | ZeRO-1 (opt $/N$), ZeRO-2 (opt+grad $/N$), ZeRO-3 (opt+grad+weights $/N$ + 1-layer gather), CPU offload, CUDA context + PyTorch caching allocator fragmentation |

---

## Built-in Presets (29 Models)

Run `vramfit --list-presets` to inspect all 29 built-in models:

- **LLMs (19)**: `smollm2-135m`, `qwen2.5-0.5b/1.5b/3b/7b/14b/32b/72b`, `qwen3-8b/32b`, `llama-3.2-1b/3b`, `llama-3.1-8b/70b`, `llama-3.3-70b`, `deepseek-r1-distill-7b/32b`, `mistral-7b`, `gemma-2-9b`
- **Generative VLMs (5)**: `paligemma2-3b`, `qwen2.5-vl-3b`, `qwen2.5-vl-7b`, `llava-1.5-7b`, `internvl2.5-8b`
- **Vision & Multimodal Backbones (5)**: `vit-base`, `swin-large`, `vit-large`, `vit-huge`, `clip-vit-l-14`

---

## Development & Testing

```bash
git clone https://github.com/llwwx/vramfit.git
cd vramfit
uv sync --extra dev

# Lint, unit tests, Hypothesis property tests, and empirical calibration suite
uv run ruff check src tests scripts
uv run pytest -v

# Regenerate the terminal demo SVG
uv run python scripts/generate_demo_svg.py
```


## Scope & troubleshooting

Actual peaks vary with framework versions, kernels, checkpointing, communication and sequence lengths. Raw-size estimates may differ from real architectures. If no GPU is detected, use an explicit `--vram` rather than the reference fallback; verify export templates against your stack, then measure a small batch.

## Contributing

Report model config, complete command, software/hardware versions, measured peak and measurement method. Run `python -m pip install ".[dev]"` and `python -m pytest`.

[Report an issue](https://github.com/llwwx/vramfit/issues) · [MIT License](LICENSE)
