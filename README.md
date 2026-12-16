<div align="center">

# `vramfit`

**1-second, zero-download, zero-dependency VRAM estimator, Hardware Fit Matrix & OOM advisor for LLM, VLM, and Vision fine-tuning.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20runtime-238636.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml/badge.svg)](https://github.com/llwwx/vramfit/actions/workflows/ci.yml)

**English** · [简体中文](README.zh-CN.md)

<br/>

<img src="assets/terminal-demo.svg" alt="vramfit terminal demo showing Hardware Fit Matrix and OOM Advisor" width="100%"/>

</div>

---

## Why `vramfit`?

Inference calculators (like `llmfit` or KV-cache tools) answer *"can I run this model?"*. **Training and fine-tuning fail in completely different ways**: optimizer states, FP32 master weights, gradient buffers, quadratic eager attention, huge vocabulary cross-entropy logits spikes, DPO reference copies, and high-resolution multimodal patch cubes.

`vramfit` answers **"will my training run OOM—and what exact flags make it fit?"** in **<5 ms**, with **zero external runtime dependencies** and **zero weight downloads**.

- **Zero Dependencies, Instant Startup**: Pure Python 3.10+ stdlib—no `torch`, `transformers`, `safetensors`, or `rich`. Ideal for `uvx vramfit` or `pipx run vramfit` on login nodes, laptops, or CI runners.
- **Zero Weight Downloads**: Resolves architectures from **29 built-in presets**, raw parameter sizes (`7b`, `1.5b`, `350m`), local `config.json` files, or a 2.5s-timeout HuggingFace Hub `config.json` fetch (cached under `~/.cache/vramfit/configs/`, supporting `HF_ENDPOINT` mirrors & `HF_TOKEN`).
- **Large-Vocab FP32 Logits Spike & `--chunked-ce` (Liger-Kernel)**: Explicitly isolates `Vocab Logits Peak` `(B, S, V)` in FP32—for Qwen2.5 (`vocab=152,064`, `B=4, S=4096`), standard cross-entropy spikes by **~13.9 GB**; `--chunked-ce` collapses it by **>95%** with zero accuracy loss.
- **DPO Reference Model vs. PEFT Adapter Sharing**: Accurately distinguishes **Full DPO** (requires a frozen reference model copy + 2× activation batch) from **DPO-LoRA / DPO-QLoRA** (shares base weights via TRL adapter disabling—0 extra ref weight memory).
- **VLM & Multispectral / Hyperspectral Vision Scaling**: Supports `--image-size`, `--patch-size`, and `--in-channels` (e.g., 13-band Sentinel-2 or 100+ band HSI cubes), scaling Conv2d patch-embedding parameter/gradient deltas, input cube activations, and visual token counts dynamically.
- **Counterfactual OOM Prescription Engine + `--export`**: Simulates low-friction optimization switches, builds minimal combined recipes (or multi-GPU ZeRO-3 plans), and exports ready-to-run configs for **LLaMA-Factory**, **TRL**, **TorchTune**, and **Accelerate**.

---

## Quickstart

```bash
# Run instantly without installing (uv / pipx)
uvx vramfit
pipx run vramfit

# Or install globally
pip install vramfit
```

Run bare `vramfit` (or `vramfit matrix`) to auto-detect your local GPU (`nvidia-smi` on Windows/Linux, Apple Silicon unified memory via `sysctl`, or AMD `rocm-smi`) and display the **Hardware Fit Matrix** with binary-searched **Max Safe Context Length**:

```bash
vramfit                                    # Instant Hardware Fit Matrix for your local GPU
vramfit matrix --vram 24 --category llm    # Target a 24 GB RTX 4090 (LLMs only)
vramfit matrix --vram 80 --gpus 4 --zero 3 # 4x A100/H100 ZeRO-3 fit matrix
```

---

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

### 4. Export Ready-to-Run Training Configs (`--export`)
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

## License

MIT License — see [LICENSE](LICENSE).
