"""Unit tests for the analytical VRAM estimator and OOM advisor."""

from __future__ import annotations

import pytest

from vramfit.advisor import advise
from vramfit.estimator import compute_lora_params, estimate_vram
from vramfit.models import HardwareSpec, TrainConfig
from vramfit.resolver import resolve_model


def _gpu(vram_gb: float, num_gpus: int = 1) -> HardwareSpec:
    return HardwareSpec(
        name=f"Test GPU {vram_gb:g}GB",
        total_vram_gb=vram_gb,
        num_gpus=num_gpus,
        backend="manual",
    )


def test_qwen25_7b_lora_exact_param_count() -> None:
    arch = resolve_model("qwen2.5-7b")
    cfg_all = TrainConfig(method="lora", lora_rank=16, lora_targets="all-linear")
    cfg_qkv = TrainConfig(method="lora", lora_rank=16, lora_targets="qkv")
    cfg_qv = TrainConfig(method="lora", lora_rank=16, lora_targets="qv")

    # Verified exact PEFT count for Qwen2.5-7B r=16 all-linear: 40,370,176
    assert compute_lora_params(arch, cfg_all) == 40_370_176
    assert compute_lora_params(arch, cfg_qv) < compute_lora_params(arch, cfg_qkv)
    assert compute_lora_params(arch, cfg_qkv) < compute_lora_params(arch, cfg_all)


def test_qwen25_7b_qlora_fits_16gb_with_checkpointing() -> None:
    arch = resolve_model("qwen2.5-7b")
    cfg = TrainConfig(
        method="qlora",
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=1,
        seq_len=2048,
        grad_checkpointing=True,
        flash_attn=True,
    )
    bd = estimate_vram(arch, cfg, _gpu(16.0))
    assert 7.5 <= bd.per_gpu_gb <= 12.0
    assert bd.fit_status == "FITS COMFORTABLY"
    assert bd.model_weights_gb > 4.5  # NF4 + unquantized 152k vocab embeddings/lm_head
    assert advise(arch, cfg, _gpu(16.0), bd) == []


def test_qwen25_7b_qlora_oom_without_ckpt_advises_checkpointing() -> None:
    arch = resolve_model("qwen2.5-7b")
    cfg = TrainConfig(
        method="qlora",
        precision="bf16",
        optimizer="adamw",
        batch_size=1,
        seq_len=2048,
        grad_checkpointing=False,
        flash_attn=True,
    )
    hw = _gpu(16.0)
    bd = estimate_vram(arch, cfg, hw)
    assert bd.fit_status == "OOM"

    sugs = advise(arch, cfg, hw, bd)
    assert len(sugs) >= 1
    ckpt_sugs = [s for s in sugs if s.cli_flag == "--grad-checkpointing"]
    assert ckpt_sugs, "Advisor should recommend --grad-checkpointing"
    assert ckpt_sugs[0].fits is True
    assert ckpt_sugs[0].saved_gb > 5.0


def test_full_ft_vs_adamw_8bit_and_lora() -> None:
    arch = resolve_model("qwen2.5-7b")
    hw80 = _gpu(80.0)

    full_adamw = estimate_vram(
        arch,
        TrainConfig(method="full", optimizer="adamw", grad_checkpointing=True),
        hw80,
    )
    full_8bit = estimate_vram(
        arch,
        TrainConfig(method="full", optimizer="adamw_8bit", grad_checkpointing=True),
        hw80,
    )
    lora_bf16 = estimate_vram(
        arch,
        TrainConfig(method="lora", optimizer="adamw", grad_checkpointing=True),
        hw80,
    )

    assert full_adamw.per_gpu_gb > 100.0
    assert full_adamw.fit_status == "OOM"
    assert full_8bit.per_gpu_gb < 60.0
    assert full_8bit.fit_status == "FITS COMFORTABLY"
    assert lora_bf16.per_gpu_gb < 22.0


def test_dpo_variants_ref_model_and_doubled_activations() -> None:
    arch = resolve_model("qwen2.5-7b")
    hw = _gpu(80.0)

    lora_bd = estimate_vram(arch, TrainConfig(method="lora", batch_size=1, seq_len=1024), hw)
    dpo_full_bd = estimate_vram(arch, TrainConfig(method="dpo", batch_size=1, seq_len=1024), hw)
    dpo_lora_bd = estimate_vram(
        arch, TrainConfig(method="dpo-lora", batch_size=1, seq_len=1024), hw
    )
    dpo_qlora_bd = estimate_vram(
        arch, TrainConfig(method="dpo-qlora", batch_size=1, seq_len=1024), hw
    )

    # Full DPO allocates a frozen reference model copy equal to base weights
    assert dpo_full_bd.ref_model_weights_gb == pytest.approx(dpo_full_bd.model_weights_gb, rel=1e-2)
    # LoRA / QLoRA DPO share base weights -> 0 extra ref model weights
    assert dpo_lora_bd.ref_model_weights_gb == 0.0
    assert dpo_qlora_bd.ref_model_weights_gb == 0.0
    # DPO doubles activation batch size relative to standard LoRA
    assert dpo_lora_bd.activations_gb > lora_bd.activations_gb * 1.8
    assert dpo_qlora_bd.per_gpu_gb < dpo_lora_bd.per_gpu_gb < dpo_full_bd.per_gpu_gb


def test_eager_attention_quadratic_memory_penalty() -> None:
    arch = resolve_model("llama-3.1-8b")
    hw = _gpu(80.0)

    fa_bd = estimate_vram(
        arch,
        TrainConfig(method="lora", seq_len=4096, batch_size=1, flash_attn=True),
        hw,
    )
    eager_bd = estimate_vram(
        arch,
        TrainConfig(method="lora", seq_len=4096, batch_size=1, flash_attn=False),
        hw,
    )
    # At seq=4096 across 32 layers / 32 heads, eager attention adds >40 GB of score matrices
    assert eager_bd.activations_gb > fa_bd.activations_gb + 30.0


def test_zero_stages_monotonic_reduction() -> None:
    arch = resolve_model("llama-3.1-8b")
    hw = _gpu(80.0, num_gpus=4)

    peaks = [
        estimate_vram(
            arch,
            TrainConfig(method="full", num_gpus=4, zero_stage=stage, grad_checkpointing=True),
            hw,
        ).per_gpu_gb
        for stage in (0, 1, 2, 3)
    ]
    assert peaks[0] > peaks[1] > peaks[2] > peaks[3]


def test_optimizer_offload_reduces_gpu_memory() -> None:
    arch = resolve_model("qwen2.5-7b")
    hw = _gpu(80.0)
    no_offload = estimate_vram(arch, TrainConfig(method="full", offload_optimizer=False), hw)
    with_offload = estimate_vram(arch, TrainConfig(method="full", offload_optimizer=True), hw)
    assert with_offload.optimizer_states_gb <= 0.06
    assert no_offload.per_gpu_gb - with_offload.per_gpu_gb > 70.0


def test_vlm_and_vision_models() -> None:
    hw = _gpu(24.0)

    vlm = resolve_model("qwen2.5-vl-7b")
    vlm_frozen = estimate_vram(
        vlm,
        TrainConfig(
            method="qlora", grad_checkpointing=True, images_per_sample=1, freeze_vision=True
        ),
        hw,
    )
    vlm_unfrozen = estimate_vram(
        vlm,
        TrainConfig(
            method="qlora", grad_checkpointing=True, images_per_sample=2, freeze_vision=False
        ),
        hw,
    )
    assert vlm_unfrozen.trainable_params > vlm_frozen.trainable_params
    assert vlm_unfrozen.activations_gb > vlm_frozen.activations_gb

    vit = resolve_model("vit-base")
    vit_bd = estimate_vram(vit, TrainConfig(method="full", batch_size=32), hw)
    assert vit_bd.fit_status == "FITS COMFORTABLY"
    assert vit_bd.per_gpu_gb < 10.0

    clip = resolve_model("clip-vit-l-14")
    clip_bd = estimate_vram(clip, TrainConfig(method="full", batch_size=16, seq_len=2048), hw)
    # Dual-encoder CLIP caps text seq_len at 77 -> fits easily on 24 GB
    assert clip_bd.fit_status == "FITS COMFORTABLY"


def test_advisor_builds_combined_recipe_for_severe_oom() -> None:
    arch = resolve_model("qwen2.5-7b")
    hw = _gpu(16.0)
    cfg = TrainConfig(method="full", batch_size=4, seq_len=2048, grad_checkpointing=False)
    bd = estimate_vram(arch, cfg, hw)
    assert bd.fit_status == "OOM"

    sugs = advise(arch, cfg, hw, bd)
    combos = [s for s in sugs if s.is_combo]
    assert combos, "Expected a combined recipe when no single switch fits"
    assert combos[0].fits is True
    assert "--grad-checkpointing" in combos[0].cli_flag
    assert "--method qlora" in combos[0].cli_flag


def test_advisor_recommends_multi_gpu_when_70b_exceeds_single_16gb() -> None:
    arch = resolve_model("llama-3.1-70b")
    hw = _gpu(16.0)
    cfg = TrainConfig(method="qlora", grad_checkpointing=True, seq_len=1024)
    bd = estimate_vram(arch, cfg, hw)
    assert bd.fit_status == "OOM"

    sugs = advise(arch, cfg, hw, bd)
    combos = [s for s in sugs if s.is_combo]
    assert combos
    assert "--zero 3" in combos[0].cli_flag
    assert "--gpus" in combos[0].cli_flag


def test_chunked_ce_collapses_large_vocab_logits_without_altering_weights() -> None:
    arch = resolve_model("qwen2.5-7b")
    hw = _gpu(24.0)

    std_cfg = TrainConfig(
        method="lora",
        batch_size=4,
        seq_len=4096,
        grad_checkpointing=True,
        chunked_ce=False,
    )
    chunked_cfg = TrainConfig(
        method="lora",
        batch_size=4,
        seq_len=4096,
        grad_checkpointing=True,
        chunked_ce=True,
    )
    std_bd = estimate_vram(arch, std_cfg, hw)
    chunked_bd = estimate_vram(arch, chunked_cfg, hw)

    # Standard CE on Qwen2.5 (V=152064, B=4, S=4096) produces a huge >9 GB logits spike
    assert std_bd.logits_gb > 9.0
    # Chunked CE collapses logits spike by >85%
    assert chunked_bd.logits_gb < std_bd.logits_gb * 0.15
    # Model weights, LoRA adapters, gradients, and optimizer states are untouched
    assert chunked_bd.model_weights_gb == std_bd.model_weights_gb
    assert chunked_bd.lora_adapters_gb == std_bd.lora_adapters_gb
    assert chunked_bd.gradients_gb == std_bd.gradients_gb
    assert chunked_bd.optimizer_states_gb == std_bd.optimizer_states_gb

    # Advisor recommends --chunked-ce as a high-priority prescription when logits_gb > 1.0
    sugs = advise(arch, std_cfg, hw, std_bd)
    ce_sugs = [s for s in sugs if s.cli_flag == "--chunked-ce"]
    assert ce_sugs, "Advisor should prescribe --chunked-ce when logits_gb > 1.0 GB"
    assert ce_sugs[0].saved_gb > 8.0


def test_custom_vision_image_size_patch_size_and_hyperspectral_channels() -> None:
    hw = _gpu(24.0)

    # VLM high-res image scaling: 1024px > 448px
    vlm = resolve_model("qwen2.5-vl-7b")
    vlm_448 = estimate_vram(
        vlm,
        TrainConfig(method="qlora", grad_checkpointing=True, image_size=448),
        hw,
    )
    vlm_1024 = estimate_vram(
        vlm,
        TrainConfig(method="qlora", grad_checkpointing=True, image_size=1024),
        hw,
    )
    assert vlm_1024.activations_gb > vlm_448.activations_gb
    assert vlm_1024.per_gpu_gb > vlm_448.per_gpu_gb

    # Pure Vision hyperspectral scaling: 128 channels > 3 RGB channels, smaller patch > larger patch
    vit = resolve_model("vit-large")
    rgb_bd = estimate_vram(
        vit,
        TrainConfig(method="full", batch_size=8, image_size=512, patch_size=16, in_channels=3),
        hw,
    )
    hsi_bd = estimate_vram(
        vit,
        TrainConfig(method="full", batch_size=8, image_size=512, patch_size=16, in_channels=128),
        hw,
    )
    finer_patch_bd = estimate_vram(
        vit,
        TrainConfig(method="full", batch_size=8, image_size=512, patch_size=8, in_channels=3),
        hw,
    )
    assert hsi_bd.total_params > rgb_bd.total_params + 25_000_000
    assert hsi_bd.model_weights_gb > rgb_bd.model_weights_gb
    assert hsi_bd.activations_gb > rgb_bd.activations_gb
    assert hsi_bd.per_gpu_gb > rgb_bd.per_gpu_gb
    assert finer_patch_bd.activations_gb > rgb_bd.activations_gb * 2.5
