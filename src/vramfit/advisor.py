"""OOM prescription engine: counterfactual simulations of actionable switches."""

from __future__ import annotations

from dataclasses import replace

from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, ModelArch, Suggestion, TrainConfig, VRAMBreakdown
from vramfit.planner import smaller_batch

_GPU_TIERS_GB = (16, 24, 32, 40, 48, 80, 96, 141, 192)


def _make_suggestion(
    title: str,
    cli_flag: str,
    impact: str,
    base_total: float,
    new_bd: VRAMBreakdown,
    is_combo: bool = False,
    combo_flags: list[str] | None = None,
    suggested_config: TrainConfig | None = None,
) -> Suggestion:
    saved = max(0.0, round(base_total - new_bd.per_gpu_gb, 3))
    return Suggestion(
        title=title,
        cli_flag=cli_flag,
        new_total_gb=new_bd.per_gpu_gb,
        saved_gb=saved,
        fits=new_bd.fit_status != "OOM",
        fit_status=new_bd.fit_status,
        impact=impact,
        is_combo=is_combo,
        combo_flags=combo_flags or [],
        suggested_config=suggested_config,
    )


def _candidate_single_switches(
    arch: ModelArch,
    config: TrainConfig,
    breakdown: VRAMBreakdown,
) -> list[tuple[int, str, str, str, TrainConfig]]:
    """Return (priority, title, cli_flag, impact, modified_config) tuples.

    Lower priority integer = lower friction / higher preference.
    """
    candidates: list[tuple[int, str, str, str, TrainConfig]] = []

    if not config.flash_attn:
        candidates.append(
            (
                1,
                "Enable FlashAttention-2 / SDPA",
                "--flash-attn",
                "Reduces attention memory. Confirm that the device supports the selected kernel.",
                replace(config, flash_attn=True),
            )
        )

    if not config.chunked_ce and breakdown.logits_gb > 1.0:
        candidates.append(
            (
                2,
                "Enable Fused / Chunked Cross-Entropy (Liger-Kernel)",
                "--chunked-ce",
                f"Reduces the estimated {breakdown.logits_gb:.2f} GB logits peak. Requires compatible kernels.",
                replace(config, chunked_ce=True),
            )
        )

    if config.precision == "fp32":
        candidates.append(
            (
                2,
                "Switch precision to bf16",
                "--precision bf16",
                "2x smaller weights/activations & faster Tensor Cores; standard for modern LLMs.",
                replace(config, precision="bf16"),
            )
        )

    if not config.grad_checkpointing:
        candidates.append(
            (
                3,
                "Enable Gradient Checkpointing",
                "--grad-checkpointing",
                "Recomputes activations during backward passes, trading time for memory.",
                replace(config, grad_checkpointing=True),
            )
        )

    if config.batch_size > 1:
        reduced = smaller_batch(config)
        candidates.append(
            (
                4,
                f"Reduce micro batch size ({config.batch_size} -> {reduced.batch_size}) with grad accum",
                f"--batch-size {reduced.batch_size} --grad-accum {reduced.grad_accum}",
                f"Preserves {config.effective_batch_size} examples per optimizer step. More accumulation may slow training.",
                reduced,
            )
        )

    if config.optimizer == "adamw":
        candidates.append(
            (
                5,
                "Use 8-bit AdamW optimizer",
                "--optimizer adamw_8bit",
                "Near-identical convergence (bitsandbytes); cuts optimizer memory ~75-80%.",
                replace(config, optimizer="adamw_8bit"),
            )
        )

    if config.method == "full":
        candidates.append(
            (
                6,
                "Switch Full FT to LoRA",
                "--method lora",
                "Freezes base weights and trains low-rank adapters; dramatic grad/optimizer savings.",
                replace(config, method="lora", quant_bits=None),
            )
        )
        candidates.append(
            (
                7,
                "Switch Full FT to 4-bit QLoRA",
                "--method qlora",
                "4-bit NF4 base weights + LoRA adapters; ~70% less weight memory, near-LoRA quality.",
                replace(config, method="qlora", quant_bits=None),
            )
        )
    elif config.method == "lora":
        candidates.append(
            (
                6,
                "Switch LoRA to 4-bit QLoRA",
                "--method qlora",
                "4-bit NF4 base weights + bf16 LoRA adapters; slight dequant overhead (~15%).",
                replace(config, method="qlora", quant_bits=None),
            )
        )
    elif config.method == "dpo":
        candidates.append(
            (
                6,
                "Switch Full DPO to DPO-LoRA (shared ref model)",
                "--method dpo-lora",
                "Shares base weights as reference via adapter disabling; eliminates ref model copy + full optimizer.",
                replace(config, method="dpo-lora", quant_bits=None),
            )
        )
        candidates.append(
            (
                7,
                "Switch Full DPO to 4-bit DPO-QLoRA",
                "--method dpo-qlora",
                "4-bit shared base model + LoRA adapters; massive VRAM reduction.",
                replace(config, method="dpo-qlora", quant_bits=None),
            )
        )
    elif config.method == "dpo-lora":
        candidates.append(
            (
                6,
                "Switch DPO-LoRA to 4-bit DPO-QLoRA",
                "--method dpo-qlora",
                "4-bit NF4 shared base weights; cuts base model memory ~60-70%.",
                replace(config, method="dpo-qlora", quant_bits=None),
            )
        )

    if arch.modality != "vision" and config.seq_len > 512:
        new_seq = max(512, config.seq_len // 2)
        candidates.append(
            (
                8,
                f"Reduce sequence length ({config.seq_len} -> {new_seq})",
                f"--seq-len {new_seq}",
                "Linearly reduces activations & logits peak; truncates longer samples.",
                replace(config, seq_len=new_seq),
            )
        )

    if config.is_lora and (config.lora_rank > 8 or config.lora_targets == "all-linear"):
        if config.lora_targets == "all-linear":
            candidates.append(
                (
                    9,
                    "Restrict LoRA targets to q_proj/v_proj only",
                    "--lora-targets qv",
                    "Smaller adapter/grad/optimizer footprint; slightly lower expressivity than all-linear.",
                    replace(config, lora_targets="qv"),
                )
            )
        if config.lora_rank > 8:
            candidates.append(
                (
                    10,
                    f"Lower LoRA rank ({config.lora_rank} -> 8)",
                    "--lora-rank 8",
                    "Halves adapter params and optimizer states.",
                    replace(config, lora_rank=8),
                )
            )

    if not config.offload_optimizer:
        candidates.append(
            (
                11,
                "Offload optimizer states to CPU RAM",
                "--offload-optimizer",
                "Frees GPU optimizer memory; increases PCIe transfer latency per step.",
                replace(config, offload_optimizer=True),
            )
        )

    if config.num_gpus > 1 and config.zero_stage < 3:
        next_zero = 3 if config.zero_stage == 2 else 2
        candidates.append(
            (
                5,
                f"Enable DeepSpeed ZeRO-{next_zero} across {config.num_gpus} GPUs",
                f"--zero {next_zero}",
                "Shards optimizer/grads" + ("/weights" if next_zero == 3 else "") + " across GPUs.",
                replace(config, zero_stage=next_zero),
            )
        )

    return candidates


def _build_combined_recipe(
    arch: ModelArch,
    config: TrainConfig,
    hardware: HardwareSpec,
    base_total: float,
) -> Suggestion | None:
    """Greedily apply low-friction switches until the workload fits on the target hardware."""
    cur = config
    flags: list[str] = []

    def _apply(flag: str, **kwargs: object) -> VRAMBreakdown:
        nonlocal cur
        cur = replace(cur, **kwargs)
        flags.append(flag)
        return estimate_vram(arch, cur, hardware)

    bd = estimate_vram(arch, cur, hardware)

    # Zero-quality-loss switches first
    if bd.fit_status == "OOM" and not cur.flash_attn:
        bd = _apply("--flash-attn", flash_attn=True)
    if bd.fit_status == "OOM" and not cur.chunked_ce and bd.logits_gb > 1.0:
        bd = _apply("--chunked-ce", chunked_ce=True)
    if bd.fit_status == "OOM" and cur.precision == "fp32":
        bd = _apply("--precision bf16", precision="bf16")
    if bd.fit_status == "OOM" and not cur.grad_checkpointing:
        bd = _apply("--grad-checkpointing", grad_checkpointing=True)
    if bd.fit_status == "OOM" and cur.batch_size > 1:
        bd = _apply(
            f"--batch-size 1 --grad-accum {cur.grad_accum * cur.batch_size}",
            batch_size=1,
            grad_accum=cur.grad_accum * cur.batch_size,
        )
    if bd.fit_status == "OOM" and cur.optimizer == "adamw" and not cur.is_lora:
        bd = _apply("--optimizer adamw_8bit", optimizer="adamw_8bit")

    # Method step-down if still OOM
    if bd.fit_status == "OOM":
        if cur.method == "full":
            bd = _apply("--method lora", method="lora", quant_bits=None)
            if bd.fit_status == "OOM":
                flags[-1] = "--method qlora"
                cur = replace(cur, method="qlora", quant_bits=None)
                bd = estimate_vram(arch, cur, hardware)
        elif cur.method == "lora":
            bd = _apply("--method qlora", method="qlora", quant_bits=None)
        elif cur.method == "dpo":
            bd = _apply("--method dpo-lora", method="dpo-lora", quant_bits=None)
            if bd.fit_status == "OOM":
                flags[-1] = "--method dpo-qlora"
                cur = replace(cur, method="dpo-qlora", quant_bits=None)
                bd = estimate_vram(arch, cur, hardware)
        elif cur.method == "dpo-lora":
            bd = _apply("--method dpo-qlora", method="dpo-qlora", quant_bits=None)

    # Sequence length step-down if still OOM (non-vision)
    if bd.fit_status == "OOM" and arch.modality != "vision" and cur.seq_len > 512:
        for target_seq in (2048, 1024, 512):
            if target_seq < cur.seq_len:
                new_cur = replace(cur, seq_len=target_seq)
                test_bd = estimate_vram(arch, new_cur, hardware)
                cur = new_cur
                bd = test_bd
                if flags and flags[-1].startswith("--seq-len "):
                    flags[-1] = f"--seq-len {target_seq}"
                else:
                    flags.append(f"--seq-len {target_seq}")
                if bd.fit_status != "OOM":
                    break

    # If single GPU still OOMs (e.g. 70B on 16GB), recommend multi-GPU ZeRO-3 or larger GPU tier
    if bd.fit_status == "OOM":
        for gpus in (2, 4, 8):
            if gpus <= cur.num_gpus:
                continue
            multi_cfg = replace(cur, num_gpus=gpus, zero_stage=3)
            multi_bd = estimate_vram(arch, multi_cfg, hardware)
            if multi_bd.fit_status != "OOM":
                combo = [*flags, f"--gpus {gpus}", "--zero 3"]
                return _make_suggestion(
                    title=f"Minimum recipe: scale to {gpus}x GPUs with ZeRO-3",
                    cli_flag=" ".join(combo),
                    impact=(
                        f"ZeRO-3 uses {gpus} GPUs. This changes the effective batch from "
                        f"{config.effective_batch_size} to {multi_cfg.effective_batch_size}."
                    ),
                    base_total=base_total,
                    new_bd=multi_bd,
                    is_combo=True,
                    combo_flags=combo,
                    suggested_config=multi_cfg,
                )

        for tier in _GPU_TIERS_GB:
            if tier > hardware.total_vram_gb and bd.per_gpu_gb <= tier * 0.92:
                combo = [*flags, f"--vram {tier}"]
                return _make_suggestion(
                    title=f"Requires larger GPU (~{tier} GB VRAM) even with lean recipe",
                    cli_flag=" ".join(combo),
                    impact=f"Leanest single-GPU config still needs {bd.per_gpu_gb:.1f} GB (target a {tier} GB GPU or multi-GPU ZeRO-3).",
                    base_total=base_total,
                    new_bd=bd,
                    is_combo=True,
                    combo_flags=combo,
                    suggested_config=cur,
                )
        return None

    if len(flags) <= 1:
        return None

    return _make_suggestion(
        title="Combined recipe to fit on this GPU",
        cli_flag=" ".join(flags),
        impact="Applies minimal sequence of switches to fit within available VRAM.",
        base_total=base_total,
        new_bd=bd,
        is_combo=True,
        combo_flags=flags,
        suggested_config=cur,
    )


def advise(
    arch: ModelArch,
    config: TrainConfig,
    hardware: HardwareSpec,
    breakdown: VRAMBreakdown,
    max_suggestions: int = 5,
) -> list[Suggestion]:
    """Generate ranked actionable prescriptions when a configuration is OOM or TIGHT FIT."""
    if breakdown.fit_status == "FITS COMFORTABLY":
        return []

    base_total = breakdown.per_gpu_gb
    min_meaningful_saving = max(0.20, base_total * 0.03)

    evaluated: list[tuple[int, int, float, Suggestion]] = []
    for priority, title, flag, impact, cand_cfg in _candidate_single_switches(
        arch, config, breakdown
    ):
        new_bd = estimate_vram(arch, cand_cfg, hardware)
        saved = base_total - new_bd.per_gpu_gb
        if saved < min_meaningful_saving:
            continue
        sug = _make_suggestion(
            title,
            flag,
            impact,
            base_total,
            new_bd,
            suggested_config=cand_cfg,
        )
        fit_rank = 0 if sug.fits else 1
        evaluated.append((fit_rank, priority, -saved, sug))

    evaluated.sort(key=lambda x: (x[0], x[1], x[2]))
    results = [item[3] for item in evaluated[:max_suggestions]]

    # If OOM and no single switch achieves a fit, prepend a combined recipe
    if breakdown.fit_status == "OOM" and not any(s.fits for s in results):
        combo = _build_combined_recipe(arch, config, hardware, base_total)
        if combo is not None:
            results = [combo, *results[: max(0, max_suggestions - 1)]]

    return results
