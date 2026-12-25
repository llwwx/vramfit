"""Property-based tests using Hypothesis to verify analytical VRAM invariants."""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from vramfit.advisor import advise
from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, TrainConfig
from vramfit.resolver import resolve_from_param_count, resolve_model

_METHODS = st.sampled_from(["full", "lora", "qlora", "dpo", "dpo-lora", "dpo-qlora"])
_PRECISIONS = st.sampled_from(["bf16", "fp16", "fp32"])
_OPTIMIZERS = st.sampled_from(["adamw", "adamw_8bit", "paged_adamw_8bit", "sgd", "adafactor"])
_LORA_TARGETS = st.sampled_from(["qv", "qkv", "all-linear"])
_LLM_PRESETS = st.sampled_from(
    [
        "smollm2-135m",
        "qwen2.5-0.5b",
        "qwen2.5-1.5b",
        "qwen2.5-7b",
        "llama-3.1-8b",
        "qwen2.5-14b",
        "qwen2.5-72b",
    ]
)
_VISION_PRESETS = st.sampled_from(["vit-base", "vit-large", "vit-huge", "swin-large"])


def _gpu(vram_gb: float, num_gpus: int = 1) -> HardwareSpec:
    return HardwareSpec(
        name="Hypothesis GPU", total_vram_gb=vram_gb, num_gpus=num_gpus, backend="manual"
    )


@settings(max_examples=120, deadline=None)
@given(
    params_m=st.floats(min_value=10.0, max_value=200_000.0, allow_nan=False, allow_infinity=False),
    batch_size=st.integers(min_value=1, max_value=128),
    seq_len=st.integers(min_value=64, max_value=65536),
    method=_METHODS,
    precision=_PRECISIONS,
    optimizer=_OPTIMIZERS,
    zero_stage=st.integers(min_value=0, max_value=3),
    num_gpus=st.integers(min_value=1, max_value=8),
    grad_ckpt=st.booleans(),
    flash_attn=st.booleans(),
    chunked_ce=st.booleans(),
    vram_gb=st.floats(min_value=4.0, max_value=192.0, allow_nan=False, allow_infinity=False),
)
def test_invariant_non_negativity_finiteness_and_sum(
    params_m: float,
    batch_size: int,
    seq_len: int,
    method: str,
    precision: str,
    optimizer: str,
    zero_stage: int,
    num_gpus: int,
    grad_ckpt: bool,
    flash_attn: bool,
    chunked_ce: bool,
    vram_gb: float,
) -> None:
    spec = f"{params_m / 1000.0:.3f}b" if params_m >= 1000.0 else f"{params_m:.1f}m"
    arch = resolve_from_param_count(spec)
    assert arch is not None

    cfg = TrainConfig(
        method=method,
        precision=precision,
        optimizer=optimizer,
        batch_size=batch_size,
        seq_len=seq_len,
        grad_checkpointing=grad_ckpt,
        flash_attn=flash_attn,
        chunked_ce=chunked_ce,
        zero_stage=zero_stage,
        num_gpus=num_gpus,
    )
    bd = estimate_vram(arch, cfg, _gpu(vram_gb, num_gpus=num_gpus))

    components = [
        bd.model_weights_gb,
        bd.ref_model_weights_gb,
        bd.lora_adapters_gb,
        bd.gradients_gb,
        bd.optimizer_states_gb,
        bd.activations_gb,
        bd.logits_gb,
        bd.cuda_overhead_gb,
    ]
    for c in components:
        assert math.isfinite(c)
        assert c >= 0.0

    assert math.isfinite(bd.total_gb) and bd.total_gb > 0.0
    assert math.isfinite(bd.per_gpu_gb) and bd.per_gpu_gb == bd.total_gb
    assert abs(sum(components) - bd.total_gb) < 0.05


@settings(max_examples=80, deadline=None)
@given(
    preset=_VISION_PRESETS,
    batch_size=st.integers(min_value=1, max_value=64),
    in_channels=st.integers(min_value=1, max_value=256),
    image_size=st.sampled_from([112, 224, 384, 512, 768, 1024]),
    method=st.sampled_from(["full", "lora", "qlora"]),
    precision=_PRECISIONS,
)
def test_invariant_vision_hyperspectral_non_negative_and_sum(
    preset: str,
    batch_size: int,
    in_channels: int,
    image_size: int,
    method: str,
    precision: str,
) -> None:
    arch = resolve_model(preset)
    cfg = TrainConfig(
        method=method,
        precision=precision,
        batch_size=batch_size,
        image_size=image_size,
        in_channels=in_channels,
    )
    bd = estimate_vram(arch, cfg, _gpu(24.0))
    components = [
        bd.model_weights_gb,
        bd.ref_model_weights_gb,
        bd.lora_adapters_gb,
        bd.gradients_gb,
        bd.optimizer_states_gb,
        bd.activations_gb,
        bd.logits_gb,
        bd.cuda_overhead_gb,
    ]
    assert all(math.isfinite(c) and c >= 0.0 for c in components)
    assert abs(sum(components) - bd.total_gb) < 0.05


@settings(max_examples=80, deadline=None)
@given(
    preset=_LLM_PRESETS,
    b1=st.integers(min_value=1, max_value=16),
    b_delta=st.integers(min_value=1, max_value=16),
    s1=st.integers(min_value=64, max_value=8192),
    s_delta=st.integers(min_value=64, max_value=8192),
    r1=st.sampled_from([4, 8, 16, 32]),
    r_mult=st.sampled_from([2, 4]),
    precision=_PRECISIONS,
    optimizer=_OPTIMIZERS,
)
def test_invariant_monotonicity_batch_seq_lora_method_and_switches(
    preset: str,
    b1: int,
    b_delta: int,
    s1: int,
    s_delta: int,
    r1: int,
    r_mult: int,
    precision: str,
    optimizer: str,
) -> None:
    arch = resolve_model(preset)
    hw = _gpu(80.0)

    # Batch size monotonicity
    base = TrainConfig(
        method="lora",
        precision=precision,
        optimizer=optimizer,
        batch_size=b1,
        seq_len=s1,
        lora_rank=r1,
    )
    bd_b1 = estimate_vram(arch, base, hw)
    bd_b2 = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "batch_size": b1 + b_delta}), hw)
    assert bd_b2.total_gb >= bd_b1.total_gb

    # Sequence length monotonicity
    bd_s2 = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "seq_len": s1 + s_delta}), hw)
    assert bd_s2.total_gb >= bd_b1.total_gb

    # LoRA rank monotonicity
    bd_r2 = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "lora_rank": r1 * r_mult}), hw)
    assert bd_r2.total_gb >= bd_b1.total_gb

    # Method ordering: qlora <= lora <= full (matched optimizer/precision/seq/batch)
    bd_qlora = estimate_vram(
        arch,
        TrainConfig(
            method="qlora", precision=precision, optimizer=optimizer, batch_size=b1, seq_len=s1
        ),
        hw,
    )
    bd_lora = estimate_vram(
        arch,
        TrainConfig(
            method="lora", precision=precision, optimizer=optimizer, batch_size=b1, seq_len=s1
        ),
        hw,
    )
    bd_full = estimate_vram(
        arch,
        TrainConfig(
            method="full", precision=precision, optimizer=optimizer, batch_size=b1, seq_len=s1
        ),
        hw,
    )
    assert bd_qlora.total_gb <= bd_lora.total_gb <= bd_full.total_gb

    # Memory-saving switches: grad_checkpointing, flash_attn, chunked_ce
    bd_ckpt_on = estimate_vram(
        arch, TrainConfig(**{**base.to_dict(), "grad_checkpointing": True}), hw
    )
    bd_ckpt_off = estimate_vram(
        arch, TrainConfig(**{**base.to_dict(), "grad_checkpointing": False}), hw
    )
    assert bd_ckpt_on.total_gb <= bd_ckpt_off.total_gb

    bd_fa_on = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "flash_attn": True}), hw)
    bd_fa_off = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "flash_attn": False}), hw)
    assert bd_fa_on.total_gb <= bd_fa_off.total_gb

    bd_ce_on = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "chunked_ce": True}), hw)
    bd_ce_off = estimate_vram(arch, TrainConfig(**{**base.to_dict(), "chunked_ce": False}), hw)
    assert bd_ce_on.total_gb <= bd_ce_off.total_gb


@settings(max_examples=60, deadline=None)
@given(
    preset=_VISION_PRESETS,
    img1=st.sampled_from([112, 224, 384, 512]),
    img_add=st.sampled_from([64, 128, 256]),
    ch1=st.integers(min_value=1, max_value=100),
    ch_add=st.integers(min_value=1, max_value=128),
    method=st.sampled_from(["full", "lora", "qlora"]),
)
def test_invariant_vision_image_size_and_in_channels_monotonicity(
    preset: str,
    img1: int,
    img_add: int,
    ch1: int,
    ch_add: int,
    method: str,
) -> None:
    arch = resolve_model(preset)
    hw = _gpu(24.0)

    bd_base = estimate_vram(
        arch,
        TrainConfig(method=method, batch_size=4, image_size=img1, in_channels=ch1),
        hw,
    )
    bd_bigger_img = estimate_vram(
        arch,
        TrainConfig(method=method, batch_size=4, image_size=img1 + img_add, in_channels=ch1),
        hw,
    )
    bd_more_ch = estimate_vram(
        arch,
        TrainConfig(method=method, batch_size=4, image_size=img1, in_channels=ch1 + ch_add),
        hw,
    )
    assert bd_bigger_img.total_gb >= bd_base.total_gb
    assert bd_more_ch.total_gb >= bd_base.total_gb


@settings(max_examples=60, deadline=None)
@given(
    preset=_LLM_PRESETS,
    num_gpus=st.integers(min_value=2, max_value=8),
    method=_METHODS,
    precision=_PRECISIONS,
    optimizer=_OPTIMIZERS,
)
def test_invariant_zero_stage_monotonicity(
    preset: str,
    num_gpus: int,
    method: str,
    precision: str,
    optimizer: str,
) -> None:
    arch = resolve_model(preset)
    hw = _gpu(80.0, num_gpus=num_gpus)
    totals = [
        estimate_vram(
            arch,
            TrainConfig(
                method=method,
                precision=precision,
                optimizer=optimizer,
                grad_checkpointing=True,
                num_gpus=num_gpus,
                zero_stage=z,
            ),
            hw,
        ).total_gb
        for z in (0, 1, 2, 3)
    ]
    assert totals[3] <= totals[2] <= totals[1] <= totals[0]


@settings(max_examples=80, deadline=None)
@given(
    preset=_LLM_PRESETS,
    method=_METHODS,
    batch_size=st.sampled_from([1, 2, 4, 8]),
    seq_len=st.sampled_from([1024, 2048, 4096]),
    grad_ckpt=st.booleans(),
    flash_attn=st.booleans(),
    chunked_ce=st.booleans(),
    vram_gb=st.sampled_from([8.0, 16.0, 24.0, 48.0, 80.0]),
)
def test_invariant_advisor_soundness(
    preset: str,
    method: str,
    batch_size: int,
    seq_len: int,
    grad_ckpt: bool,
    flash_attn: bool,
    chunked_ce: bool,
    vram_gb: float,
) -> None:
    arch = resolve_model(preset)
    hw = _gpu(vram_gb)
    cfg = TrainConfig(
        method=method,
        batch_size=batch_size,
        seq_len=seq_len,
        grad_checkpointing=grad_ckpt,
        flash_attn=flash_attn,
        chunked_ce=chunked_ce,
    )
    bd = estimate_vram(arch, cfg, hw)
    suggestions = advise(arch, cfg, hw, bd)

    for sug in suggestions:
        assert sug.suggested_config is not None
        recomputed = estimate_vram(arch, sug.suggested_config, hw)
        assert abs(recomputed.per_gpu_gb - sug.new_total_gb) < 1e-6
        if sug.fits:
            assert recomputed.per_gpu_gb <= hw.total_vram_gb
            assert recomputed.fit_status != "OOM"
