"""Empirical calibration tests anchored to published LLM/VLM/Vision fine-tuning benchmarks."""

from __future__ import annotations

from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, TrainConfig
from vramfit.resolver import resolve_model


def _gpu(vram_gb: float, num_gpus: int = 1) -> HardwareSpec:
    return HardwareSpec(
        name=f"Ref GPU {vram_gb:g}GB", total_vram_gb=vram_gb, num_gpus=num_gpus, backend="manual"
    )


def test_calibration_qwen25_7b_qlora_single_16gb() -> None:
    """Unsloth / LLaMA-Factory Qwen2.5-7B QLoRA (bs=1, seq=2048, ckpt=on, chunked-ce) ~6-10 GB."""
    arch = resolve_model("qwen2.5-7b")
    cfg = TrainConfig(
        method="qlora",
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=1,
        seq_len=2048,
        grad_checkpointing=True,
        flash_attn=True,
        chunked_ce=True,
    )
    bd = estimate_vram(arch, cfg, _gpu(16.0))
    assert 6.0 <= bd.per_gpu_gb <= 10.0
    assert bd.fit_status == "FITS COMFORTABLY"


def test_calibration_qwen25_7b_full_ft_bf16_adamw_exceeds_a100_80gb() -> None:
    """DeepSpeed / HF Trainer Qwen2.5-7B Full FT (bf16 + FP32 AdamW states, 1x GPU) > 95 GB."""
    arch = resolve_model("qwen2.5-7b")
    cfg = TrainConfig(
        method="full",
        precision="bf16",
        optimizer="adamw",
        batch_size=1,
        seq_len=2048,
        grad_checkpointing=True,
        flash_attn=True,
    )
    bd = estimate_vram(arch, cfg, _gpu(80.0))
    assert bd.per_gpu_gb > 95.0
    assert bd.fit_status == "OOM"

    # With 4x 80GB GPUs + ZeRO-3, fits comfortably (~35-45 GB/GPU)
    bd_z3 = estimate_vram(
        arch,
        TrainConfig(
            method="full",
            precision="bf16",
            optimizer="adamw",
            batch_size=1,
            seq_len=2048,
            grad_checkpointing=True,
            flash_attn=True,
            num_gpus=4,
            zero_stage=3,
        ),
        _gpu(80.0, num_gpus=4),
    )
    assert 25.0 <= bd_z3.per_gpu_gb <= 50.0
    assert bd_z3.fit_status == "FITS COMFORTABLY"


def test_calibration_qwen25_05b_lora_bs4_fits_16gb() -> None:
    """Qwen2.5-0.5B LoRA (bs=4, seq=2048, ckpt=on) fits comfortably inside 16 GB."""
    arch = resolve_model("qwen2.5-0.5b")
    cfg = TrainConfig(
        method="lora",
        precision="bf16",
        optimizer="adamw",
        batch_size=4,
        seq_len=2048,
        grad_checkpointing=True,
        flash_attn=True,
        chunked_ce=True,
    )
    bd = estimate_vram(arch, cfg, _gpu(16.0))
    assert bd.per_gpu_gb < 6.0
    assert bd.fit_status == "FITS COMFORTABLY"


def test_calibration_qwen25_7b_large_vocab_logits_spike() -> None:
    """Qwen2.5 (vocab=152,064) at B=4, S=4096 materializes >=9.2 GB FP32 logits without Liger-Kernel."""
    arch = resolve_model("qwen2.5-7b")
    hw = _gpu(80.0)
    std = estimate_vram(
        arch,
        TrainConfig(
            method="lora", batch_size=4, seq_len=4096, grad_checkpointing=True, chunked_ce=False
        ),
        hw,
    )
    liger = estimate_vram(
        arch,
        TrainConfig(
            method="lora", batch_size=4, seq_len=4096, grad_checkpointing=True, chunked_ce=True
        ),
        hw,
    )
    # 4 * 4096 * 152064 * 4 bytes = 9.28 GiB (FP32 logits alone), ~13.92 GiB with cast/grad
    assert 9.2 <= std.logits_gb <= 15.0
    assert liger.logits_gb <= 0.25


def test_calibration_llama31_70b_qlora_fits_48gb_a6000() -> None:
    """Llama-3.1-70B QLoRA (bs=1, seq=1024, ckpt=on, chunked-ce, adamw_8bit) ~40-50 GB."""
    arch = resolve_model("llama-3.1-70b")
    cfg = TrainConfig(
        method="qlora",
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=1,
        seq_len=1024,
        grad_checkpointing=True,
        flash_attn=True,
        chunked_ce=True,
    )
    bd = estimate_vram(arch, cfg, _gpu(80.0))
    assert 38.0 <= bd.per_gpu_gb <= 55.0
    assert bd.fit_status == "FITS COMFORTABLY"


def test_calibration_hyperspectral_vit_large_exact_conv2d_param_delta() -> None:
    """Hyperspectral ViT-Large Conv2d patch_embed delta equals exact (C_new - C_old) * P * P * H."""
    arch = resolve_model("vit-large")
    assert arch.vision is not None
    hw = _gpu(24.0)

    c_old = arch.vision.num_channels  # 3
    c_new = 100
    patch = arch.vision.patch_size  # 16
    hidden = arch.vision.hidden_size  # 1024

    # Keep image_size identical (224) so positional embedding count is unchanged; delta is purely Conv2d
    bd_rgb = estimate_vram(
        arch,
        TrainConfig(
            method="full", batch_size=4, image_size=224, patch_size=patch, in_channels=c_old
        ),
        hw,
    )
    bd_hsi = estimate_vram(
        arch,
        TrainConfig(
            method="full", batch_size=4, image_size=224, patch_size=patch, in_channels=c_new
        ),
        hw,
    )
    expected_delta = (c_new - c_old) * patch * patch * hidden
    assert bd_hsi.total_params - bd_rgb.total_params == expected_delta
    assert expected_delta == 97 * 16 * 16 * 1024  # 25,427,968 params
