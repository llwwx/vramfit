"""Plan exact batches across modalities and check the CLI and exported recipes."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vramfit.advisor import advise
from vramfit.cli import main
from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, TrainConfig
from vramfit.planner import MAX_TARGET_BATCH, plan_batch, smaller_batch
from vramfit.resolver import resolve_model

ARCH = resolve_model("qwen2.5-7b", offline=True)
GPU = HardwareSpec("Example", 16.0, backend="manual")
RECIPE = TrainConfig(method="qlora", grad_checkpointing=True)
FLAGS = ["qwen2.5-7b", "-m", "qlora", "--ckpt", "--vram", "16", "--offline"]


def test_largest_exact_batch_even_when_an_inexact_larger_one_fits() -> None:
    result = plan_batch(ARCH, RECIPE, GPU, 10)
    # Three would fit in memory but cannot partition ten examples evenly.
    assert estimate_vram(ARCH, replace(RECIPE, batch_size=3), GPU).fit_status == "TIGHT FIT"
    assert result.feasible
    assert result.config == replace(RECIPE, batch_size=2, grad_accum=5)
    assert result.breakdown == estimate_vram(ARCH, result.config, GPU)
    assert RECIPE.batch_size == RECIPE.grad_accum == 1


def test_prime_batch_and_single_sample_boundary() -> None:
    assert plan_batch(ARCH, RECIPE, GPU, 7).config.grad_accum == 7
    assert plan_batch(ARCH, RECIPE, GPU, 1).config == RECIPE
    assert plan_batch(ARCH, RECIPE, GPU, MAX_TARGET_BATCH).config.grad_accum == MAX_TARGET_BATCH
    tiny = replace(GPU, total_vram_gb=1.0)
    result = plan_batch(ARCH, RECIPE, tiny, 24)
    assert not result.feasible
    assert result.config.batch_size == 1
    assert result.breakdown.fit_status == "OOM"


def test_fit_uses_unrounded_peak_for_boundary_decisions() -> None:
    # Both budgets display 10.03 GB and both peaks display 10.032 GB.
    above = plan_batch(ARCH, RECIPE, replace(GPU, total_vram_gb=10.0319), 1)
    below = plan_batch(ARCH, RECIPE, replace(GPU, total_vram_gb=10.0315), 1)
    assert above.breakdown.per_gpu_gb == below.breakdown.per_gpu_gb == 10.032
    assert above.breakdown.gpu_vram_gb == below.breakdown.gpu_vram_gb == 10.03
    assert above.feasible and not below.feasible


@settings(max_examples=100, deadline=None)
@given(
    name=st.sampled_from(["qwen2.5-7b", "qwen2.5-vl-7b", "vit-large"]),
    local=st.integers(1, 64),
    devices=st.integers(1, 4),
    budget=st.integers(1, 100),
    zero=st.integers(0, 3),
    method=st.sampled_from(["full", "lora", "qlora", "dpo-qlora"]),
)
def test_plans_match_exhaustive_search(
    name: str, local: int, devices: int, budget: int, zero: int, method: str
) -> None:
    arch = resolve_model(name, offline=True)
    hardware = replace(GPU, total_vram_gb=budget, num_gpus=devices)
    config = replace(RECIPE, method=method, num_gpus=devices, zero_stage=zero)
    plan = plan_batch(arch, config, hardware, local * devices)
    candidates = [
        size
        for size in range(1, local + 1)
        if local % size == 0
        and estimate_vram(arch, replace(config, batch_size=size), hardware).fit_status != "OOM"
    ]
    assert plan.feasible == bool(candidates)
    assert plan.config.batch_size == max(candidates, default=1)
    assert plan.config.effective_batch_size == local * devices
    assert plan.config == replace(
        config, batch_size=plan.config.batch_size, grad_accum=plan.config.grad_accum
    )


@pytest.mark.parametrize(
    ("batch", "accum", "micro", "steps"),
    [(5, 1, 1, 5), (5, 2, 2, 5), (9, 1, 3, 3), (8, 3, 4, 6), (7, 4, 2, 14)],
)
def test_oom_reduction_preserves_examples_per_step(
    batch: int, accum: int, micro: int, steps: int
) -> None:
    config = replace(RECIPE, batch_size=batch, grad_accum=accum, num_gpus=2)
    reduced = smaller_batch(config)
    assert reduced == replace(config, batch_size=micro, grad_accum=steps)
    assert reduced.effective_batch_size == config.effective_batch_size
    options = advise(ARCH, config, GPU, estimate_vram(ARCH, config, GPU), max_suggestions=50)
    assert any(s.suggested_config == reduced for s in options)


@pytest.mark.parametrize(
    ("target", "gpus"),
    [(0, 1), (-1, 2), (3, 2), (2, 0), (True, 1), (5, True), (MAX_TARGET_BATCH + 1, 1)],
)
def test_invalid_partitions_raise_in_python_api(target: int, gpus: int) -> None:
    with pytest.raises(ValueError):
        plan_batch(ARCH, replace(RECIPE, num_gpus=gpus), GPU, target)


@pytest.mark.parametrize(
    "args",
    [
        ["matrix", "--target-batch", "2"],
        ["--target-batch", "4"],
        ["--list-presets", "--target-batch", "1"],
        ["--detect-gpu", "--target-batch", "1"],
        ["org/model", "--target-batch", "7", "--gpus", "2"],
        ["org/model", "--target-batch", "8", "-b", "1"],
        ["org/model", "--target-batch", "8", "--grad-accum", "1"],
        ["org/model", "--target-batch", "0"],
        ["org/model", "--target-batch", str(MAX_TARGET_BATCH + 1)],
    ],
)
def test_invalid_requests_fail_before_model_lookup(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with patch("vramfit.cli.resolve_model") as lookup:
        assert main([*args, "--vram", "16"]) == 2
        lookup.assert_not_called()
    output = capsys.readouterr()
    assert not output.out
    assert "--target-batch" in output.err


@pytest.mark.parametrize(
    ("fmt", "batch_flag", "accum_flag"),
    [
        ("llamafactory", "per_device_train_batch_size: 3", "gradient_accumulation_steps: 4"),
        ("trl", "--per_device_train_batch_size 3", "--gradient_accumulation_steps 4"),
        ("accelerate", "--per_device_train_batch_size 3", "--gradient_accumulation_steps 4"),
        ("torchtune", "batch_size=3", "gradient_accumulation_steps=4"),
    ],
)
def test_json_and_exports_agree_with_selected_plan(
    fmt: str, batch_flag: str, accum_flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [*FLAGS, "--target-batch", "24", "--gpus", "2", "--export", fmt]
    assert main([*args, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["batch_plan"] == {
        "target_batch": 24,
        "num_gpus": 2,
        "batch_size": 3,
        "grad_accum": 4,
        "feasible": True,
    }
    assert report["config"]["grad_accum"] == 4
    assert report["breakdown"]["fit_status"] == "TIGHT FIT"
    content = report["export"]["content"]
    assert batch_flag in content and accum_flag in content
    if fmt == "llamafactory":
        assert "deepspeed:" not in content
    if fmt == "torchtune":
        assert "#" not in content
    assert main([*args, "--quiet"]) == 0
    assert capsys.readouterr().out.strip() == content.strip()


def test_infeasible_plan_fails_without_emitting_unusable_export(
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = ["qwen2.5-7b", "--vram", "1", "--target-batch", "8", "--offline", "--export", "trl"]
    assert main([*args, "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["batch_plan"]["feasible"] is False
    assert "export" not in report
    assert main([*args, "--quiet"]) == 1
    output = capsys.readouterr()
    assert not output.out and "No config exported" in output.err
    assert main([*args, "--no-color"]) == 1
    assert "Target 8 infeasible" in capsys.readouterr().out


def test_text_plan_and_manual_mode_compatibility(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([*FLAGS, "--target-batch", "24", "--no-color"]) == 0
    assert "3 samples/GPU x 1 GPU x 8 accumulation steps = 24" in capsys.readouterr().out
    assert main([*FLAGS, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "batch_plan" not in report
    assert report["config"]["batch_size"] == report["config"]["grad_accum"] == 1


@pytest.mark.parametrize("extra", [["--vram", "5e-324"], ["--seq-len", "9" * 400]])
def test_overflow_is_a_usage_error_not_invalid_json(
    extra: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main([*FLAGS, *extra, "--json"]) == 2
    output = capsys.readouterr()
    assert not output.out and "error:" in output.err
