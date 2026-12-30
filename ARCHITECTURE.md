# `vramfit` Architecture

`vramfit` is a Python CLI with no third-party runtime dependencies that analytically estimates peak GPU VRAM usage for LLM, VLM, and Vision/Remote-Sensing fine-tuning (Full FT, LoRA, QLoRA, DPO), renders an instant **Hardware Fit Matrix** across model scales, prescribes actionable OOM fixes, and exports ready-to-run training configs/commands.

## Design Goals

1. **Instant Startup (<150ms)**: Zero third-party runtime dependencies—strictly Python 3.10+ standard library. No `torch`, `transformers`, `safetensors`, or `rich` imports at runtime.
2. **Zero Weight Downloads**: Model architecture is resolved purely from 29 built-in presets, empirical Transformer scaling heuristics (e.g., `7b`, `350m`), local `config.json` files, or a lightweight 2.5s-timeout fetch of HuggingFace Hub `config.json` cached under `~/.cache/vramfit/configs/`.
3. **Physically Grounded Math**: Goes beyond naive `bytes * params` heuristics by modeling:
   - Exact GQA attention + SwiGLU / standard MLP parameter and LoRA adapter counts.
   - Real-world 4-bit NF4 quantization behavior (quantizing Transformer linear weights to ~0.56 bytes/param while keeping embeddings, `lm_head`, and layer norms in `bf16`/`fp16`).
   - Activation memory with/without FlashAttention-2 ($O(S)$ vs $O(S^2)$) and with/without Gradient Checkpointing ($O(L \cdot B \cdot S \cdot h) + 1\text{-layer recompute}$).
   - **Separated Vocab Logits Peak (`logits_gb`)** and **Fused / Chunked Cross-Entropy (`--chunked-ce` / `--liger-kernel`)**: explicitly surfaces the `(B, S, V)` FP32 cross-entropy logits spike (critical for large-vocab models like Qwen2.5 `V=152,064` and Gemma-2 `V=256,000`) and models >85% reduction via adaptive token-chunked fused CE.
   - **Custom Vision / Remote Sensing / Hyperspectral Geometry (`--image-size`, `--patch-size`, `--in-channels`)**: dynamically recalculates patch-embedding Conv2d parameter/gradient/optimizer deltas, positional embeddings, raw input cube + Conv2d backward buffers, and visual token counts `(image_size // patch_size)^2 / spatial_merge_size^2`.
   - DPO pair doubling ($2 \times B$ for chosen + rejected) and reference model sharing (Full DPO requires a frozen reference copy; LoRA/QLoRA DPO shares the base model via adapter disabling).
   - Multi-GPU DeepSpeed ZeRO-1/2/3 sharding and CPU optimizer offload.
   - CUDA context + PyTorch caching allocator fragmentation overhead.
4. **Instant Hardware Fit Matrix (`vramfit` / `vramfit matrix`)**: Evaluates curated models across LLM (`135M`–`72B`), VLM, and Vision categories across 4 standardized training profiles (`Full FT`, `LoRA`, `QLoRA`, `DPO-QLoRA`) and binary-searches the **Max Safe Context Length (`512`–`64k`)** within 90% of GPU VRAM.
5. **Ready-to-Run Command Exporter (`--export`)**: Generates copy-pasteable `llamafactory` YAML, `trl`, `torchtune`, and `accelerate` commands matching the exact `TrainConfig` and official HuggingFace repo IDs.

## Module Layout

```text
src/vramfit/
├── __init__.py    # Package metadata (__version__)
├── models.py      # Dataclasses: VisionConfig, ModelArch, TrainConfig, HardwareSpec, VRAMBreakdown, Suggestion
├── hardware.py    # Local GPU auto-detection (nvidia-smi, macOS sysctl, rocm-smi) + manual --vram override
├── resolver.py    # 3-tier zero-download model resolver (29 presets -> param heuristics -> local/HF Hub config.json + disk cache)
├── estimator.py   # Core analytical VRAM math engine (weights, ref, adapters, grads, opt, activations, logits, hyperspectral vision, overhead)
├── planner.py     # Exact effective batch planning and smaller per-device batch choices
├── advisor.py     # Counterfactual OOM prescription engine (incl. --chunked-ce priority & combined recipe builder)
├── matrix.py      # Hardware Fit Matrix board + binary-search max safe context length & JSON output
├── exporter.py    # Ready-to-run training config/command exporter (llamafactory, trl, torchtune, accelerate)
├── renderer.py    # ANSI terminal bar chart, breakdown table, fit badge, NO_COLOR/ASCII fallback, and --json serializer
└── cli.py         # Backward-compatible CLI router (`vramfit`, `vramfit matrix`, `vramfit <model> [flags]`)
```

## Data Flow

```text
CLI Args (cli.py)
   │
   ├──> Matrix Mode (`vramfit` or `vramfit matrix`)
   │       └──> HardwareSpec (hardware.py) -> compute_matrix (matrix.py) -> render_matrix / JSON
   │
   └──> Single-Model Mode (`vramfit <model> [flags]`)
           ├──> HardwareSpec (hardware.py)
           ├──> ModelArch    (resolver.py: 29 presets -> param regex -> local/HF Hub config.json cache)
           └──> TrainConfig  (method, precision, opt, bs, seq, ckpt, fa2, chunked_ce, vision overrides, zero)
                   │
                   ▼
           VRAMBreakdown (estimator.py: weights + ref + lora + grads + opt + activations + logits + overhead)
                   │
                   ├──> If OOM or TIGHT FIT ──> list[Suggestion] (advisor.py)
                   ├──> If --export <fmt>   ──> export_command (exporter.py)
                   ▼
           Terminal ANSI Report / Export Block / JSON (renderer.py)
```

## Exact batch planning

`--target-batch N` runs between model resolution and reporting. For `G` data-parallel devices, each device must contribute `N / G` examples per optimizer update. The division must be exact. DPO counts preference pairs here and still models both sequences in the estimator.

`plan_batch` enumerates the divisors of `N / G` in descending order and reuses `estimate_vram` for each candidate. It accepts the first candidate with an unrounded fit decision of `FITS COMFORTABLY` or `TIGHT FIT`. The device count, sharding stage, architecture and training method are fixed. This search checks at most 46,340 candidate factors for the largest supported target of 2,147,483,647. Only divisors require memory estimates.

The chosen `TrainConfig` drives reporting, advice and export. An infeasible request exposes the estimate for a micro-batch of one, with `batch_plan.feasible` false and no export. In ordinary manual mode the JSON shape stays unchanged.

## Analytical Memory Equations

All memory values are computed in bytes and reported in binary gigabytes (GiB, $1024^3$ bytes, displayed as `GB` to match GPU vendor conventions and `nvidia-smi` MiB/1024).

### 1. Static Model Weights & Custom Vision Patch Embedding Delta
- **Full / LoRA**: $P_{\text{eff}} \times b_w$, where $b_w \in \{2, 4\}$.
- **QLoRA (4-bit NF4 + double quant)**: $P_{\text{unquant}} \times 2 + P_{\text{quant}} \times 0.56$ bytes.
- **Custom Vision / Hyperspectral**: overriding `--in-channels`, `--patch-size`, or `--image-size` updates $P_{\text{eff}}$ by:
  $$\Delta P = (C_{\text{new}} p_{\text{new}}^2 - C_0 p_0^2) H_v + (N_{\text{patch,new}} - N_{\text{patch},0}) H_v$$
  and scales raw input + Conv2d backward activation buffers proportionally to $B_{\text{eff}} \cdot C_{\text{new}} \cdot R^2 \cdot b_a$.

### 2. Gradients & Optimizer States (on $P_{\text{train}}$)
- **Full FT (`bf16`/`fp16` mixed precision)**: Gradients $2 P_{\text{train}}$; `adamw` $12 P_{\text{train}}$, `adamw_8bit` $2.1 P_{\text{train}}$, `paged_adamw_8bit` $0.6 P_{\text{train}}$, `sgd` $8 P_{\text{train}}$, `adafactor` $4 P_{\text{train}}$.
- **LoRA / QLoRA**: $P_{\text{train}} = P_{\text{lora}}$ (gradients $4 P_{\text{lora}}$, `adamw` $8 P_{\text{lora}}$, `adamw_8bit` $2.1 P_{\text{lora}}$).
- **ZeRO Sharding** across $N_{\text{gpu}}$ GPUs: Stage 1 shards optimizer; Stage 2 shards optimizer + gradients; Stage 3 shards optimizer + gradients + weights (+ 1-layer all-gather buffer).

### 3. Activations & Vocab Logits Peak (`--chunked-ce`)
With $B_{\text{eff}} = 2B$ for DPO variants and $B_{\text{eff}} = B$ otherwise:
- **Per-layer saved activations (FlashAttention-2)**:
  $$M_{\text{layer}} = B_{\text{eff}} S b_a (5h + 2h_{kv} + k_{\text{mlp}} h_{\text{ffn}}) + 4 B_{\text{eff}} S a$$
- **Eager attention penalty (`--no-flash-attn`)**: $+ B_{\text{eff}} a S^2 (2 b_a + 1)$ per layer.
- **Gradient checkpointing**: $L \cdot B_{\text{eff}} S h b_a + 1.5 M_{\text{layer}}$.
- **Vocab Logits Peak (`logits_gb`)**:
  - Standard Cross-Entropy: $M_{\text{logits}} = B_{\text{eff}} \cdot S_{\text{eff}} \cdot V \cdot (b_a + 4)$.
  - Chunked / Fused CE (`--chunked-ce` / `--liger-kernel`): computes CE in adaptive token chunks $C = \min(B_{\text{eff}} S_{\text{eff}}, \max(128, \lfloor 1024 / \max(1, \lfloor V/32000 \rfloor) \rfloor))$, collapsing $M_{\text{logits}}$ to $\min(C \cdot V \cdot 4,\ 0.14 \cdot M_{\text{logits}})$ (>85% reduction on large-vocab models).

### 4. Fit Status Thresholds
- **OOM**: $\text{per\_gpu\_gb} > \text{gpu\_vram\_gb}$
- **TIGHT FIT**: $\text{utilization} \ge 85\%$ or $\text{headroom} < 1.0\text{ GB}$
- **FITS COMFORTABLY**: otherwise
