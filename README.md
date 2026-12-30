<img src="assets/banner.svg" alt="vramfit · Plan a batch before reserving a GPU" width="100%">

**English** · [简体中文](README.zh-CN.md) · [CI](https://github.com/llwwx/vramfit/actions/workflows/ci.yml) · [License](LICENSE)

**Estimate training memory per GPU offline, compare checkpointing and split a target batch across devices and accumulation steps.**

[One-minute plan](#plan-24-examples-per-update-in-one-minute) · [Why vramfit?](#why-vramfit) · [Quick start](#quick-start) · [Reading the result](#reading-the-result) · [Input, output and exit codes](#input-output-and-exit-codes) · [Release checks](#release-checks)

## Plan 24 examples per update in one minute

How do you keep 24 training examples per optimizer update on one 16 GB GPU? From this checkout with Python 3.10 or newer, run the commands below. The built-in preset and manual budget let you estimate offline without a GPU.

```bash
python -m pip install .
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --target-batch 24 --offline --no-color
```

```text
Batch plan: 3 samples/GPU x 1 GPU x 8 accumulation steps = 24
[ TIGHT FIT ]  15.52 GB / 16.00 GB (97.0%)  —  0.48 GB headroom (fragmentation risk)
```

<img src="assets/concept.svg" alt="One GPU, 24 samples per update. A 16 GB budget yields 3 × 8 with 0.48 GB estimated headroom. At 14 GB the plan changes to 2 × 12." width="100%">

This output excerpt leaves only 0.48 GB of estimated headroom. Use `--vram 14` to reserve 2 GB for other processes. The plan becomes 2 samples per GPU with 12 accumulation steps. Measure a real training step before relying on either estimate.


## Why vramfit?

Weights can fit while activations exhaust the device. A long sequence changes the logits peak. A sharded optimizer changes only some terms. Inspect the component breakdown before reserving a GPU for a trial.

| Decision | What to inspect |
| --- | --- |
| Keep a fixed number of examples per update | Compare device count, microbatch size and accumulation in the [batch plan](#split-a-global-batch-exactly). |
| Explain why a configuration runs out of memory | Start with the activation and logits terms in the [memory model](#analytical-memory-model). |
| Choose another starting point | Compare options from the [built-in presets](#built-in-presets-29-models). |

## Quick start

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
The excerpt shows the first command’s analytical estimate. Confirm it with a measured GPU peak before scaling up.

<img src="assets/demo.svg" alt="The estimated peak falls from 17.72 to 10.03 GB when gradient checkpointing is enabled at batch size 1." width="100%">

Both runs in the figure use the built-in model, a manual 16 GB budget, batch size 1, bf16 and 2048 tokens. Only the second enables `--ckpt`. `--fail-on-oom` turns the first estimate into exit code 1. See the [full terminal example](assets/terminal-demo.svg).

## Reading the result

Checkpointing trades extra computation for fewer stored activations. The estimated activation term drops from 8.49G to 1.27G. The total includes other components and an overhead allowance. Measure a real training step before setting production limits.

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

After installing the package, this command can gate a CI job.

```bash
python -m vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --offline --fail-on-oom --json
```

## Input, output and exit codes

| Item | Contract |
| --- | --- |
| `--offline` | Use a built-in preset or an available cached config. No weight download is required. |
| `--vram` | Set an explicit per-device budget for reproducible estimates. |
| `--json` / `--fail-on-oom` | Read `breakdown.fit_status` and make the OOM estimate fail a job. |

`0` success · `1` OOM with `--fail-on-oom` or no feasible batch plan · `2` invalid input or unresolved model.

Selected fields from `breakdown` with checkpointing enabled

```json
{"per_gpu_gb": 10.032, "gpu_vram_gb": 16.0, "utilization_pct": 62.7, "headroom_gb": 5.968, "fit_status": "FITS COMFORTABLY"}
```

## Split a global batch exactly

Multiply samples per device by data-parallel devices and gradient accumulation steps to get the global batch. DPO counts preference pairs. This example keeps 24 examples per update across two devices and exports a LLaMA-Factory configuration template.

```bash
vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --gpus 2 --target-batch 24 --offline --export llamafactory --json
```

The `batch_plan` object below gives the same per-device batch and accumulation count as the export.

```json
{"target_batch": 24, "num_gpus": 2, "batch_size": 3, "grad_accum": 4, "feasible": true}
```

- `--target-batch` takes a single model and cannot be combined with `--batch-size` or `--grad-accum`. The integer target must be between 1 and 2,147,483,647 and divisible by the number of devices.
- The planner holds the training method, sequence length and device count fixed. It chooses the largest exact per-device batch within budget, including `TIGHT FIT`. The budget uses total per-device memory. Deduct memory used by other jobs yourself.
- If one sample per device already exceeds memory, `batch_plan.feasible` is `false`. The report shows the minimum-batch diagnosis, exits with code `1` and omits the export. In this case `--export ... --quiet` writes only to stderr.
- Manual mode keeps the original JSON layout. To use a manual batch recommendation, replace `--target-batch` with both suggested flags. Check the number of worker processes, framework options and data paths before using export templates.

In Python, reuse `arch`, `config` and `gpu` from the previous example.

```python
from vramfit.planner import plan_batch

plan = plan_batch(arch, config, gpu, target_batch=24)
assert plan.feasible and plan.config.effective_batch_size == 24
```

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
# Fetch and cache only config.json. Set HF_ENDPOINT to choose an alternate endpoint.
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
uv sync --locked --extra dev

# Lint, unit tests, Hypothesis property tests, and empirical calibration suite
uv run ruff check .
uv run ruff format --check .
uv run pytest -v

# Regenerate the terminal demo SVG
uv run python scripts/generate_demo_svg.py
```

## Scope & troubleshooting

Actual peaks vary with framework versions, kernels, checkpointing, communication and sequence lengths. Raw-size estimates may differ from real architectures. If no GPU is detected, use an explicit `--vram` rather than the reference fallback; verify export templates against your stack, then measure a small batch.

## Contributing

Report model config, complete command, software/hardware versions, measured peak and measurement method. Run `python -m pip install ".[dev]"` and `python -m pytest`.

[Report an issue](https://github.com/llwwx/vramfit/issues) · [MIT License](LICENSE)

## Release checks

<img src="assets/badges.svg" height="22" alt="vramfit 0.1.0 · Python · stdlib · Ruff">

Run from a fresh checkout in an isolated environment. See the [workflow](.github/workflows/ci.yml) for the full platform matrix.

```bash
python -m pip install ".[dev]" build "ruff==0.17.7"
ruff check .
ruff format --check .
python -m pytest -v
python -m build
python tools/check_release.py dist
```

## License

[MIT](LICENSE)
