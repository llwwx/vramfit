"""Unit and integration tests for hardware detection, renderer, and CLI."""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import pytest

from vramfit.cli import main
from vramfit.hardware import (
    _detect_amd_rocm,
    _detect_apple_silicon,
    _detect_nvidia,
    detect_hardware,
)

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def test_cli_fits_comfortably_text_and_no_color(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "qwen2.5-7b",
            "--method",
            "qlora",
            "--grad-checkpointing",
            "--optimizer",
            "adamw_8bit",
            "--vram",
            "16",
            "--no-color",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "FITS COMFORTABLY" in out
    assert "Model Weights" in out
    assert not _ANSI_RE.search(out)


def test_cli_no_color_env_var(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    rc = main(["smollm2-135m", "--method", "full", "--vram", "16"])
    assert rc == 0
    out = capsys.readouterr().out
    assert not _ANSI_RE.search(out)


def test_cli_oom_prescriptions_and_fail_on_oom(capsys: pytest.CaptureFixture[str]) -> None:
    rc_default = main(["qwen2.5-7b", "--method", "full", "--vram", "16", "--no-color"])
    assert rc_default == 0
    out = capsys.readouterr().out
    assert "OOM" in out
    assert "Prescriptions to Fit Your GPU" in out
    assert "--grad-checkpointing" in out

    rc_strict = main(
        ["qwen2.5-7b", "--method", "full", "--vram", "16", "--no-color", "--fail-on-oom"]
    )
    assert rc_strict == 1


def test_cli_json_output_schema(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        [
            "7b",
            "--method",
            "dpo-qlora",
            "--batch-size",
            "2",
            "--seq-len",
            "2048",
            "--vram",
            "16",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "0.1.0"
    assert payload["model"]["source"] == "heuristic"
    assert payload["config"]["method"] == "dpo-qlora"
    assert payload["hardware"]["total_vram_gb"] == 16.0
    assert "per_gpu_gb" in payload["breakdown"]
    assert payload["breakdown"]["fit_status"] in {"FITS COMFORTABLY", "TIGHT FIT", "OOM"}
    assert isinstance(payload["suggestions"], list)


def test_cli_list_presets_and_detect_gpu(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = main(["--list-presets", "--no-color"])
    assert rc1 == 0
    out1 = capsys.readouterr().out
    assert "qwen2.5-7b" in out1
    assert "clip-vit-l-14" in out1

    rc2 = main(["--list-presets", "--json"])
    assert rc2 == 0
    presets = json.loads(capsys.readouterr().out)
    assert len(presets) >= 14

    rc3 = main(["--detect-gpu", "--vram", "24", "--json"])
    assert rc3 == 0
    hw = json.loads(capsys.readouterr().out)
    assert hw["total_vram_gb"] == 24.0
    assert hw["backend"] == "manual"


def test_cli_invalid_inputs_return_error_code(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--vram", "-4", "qwen2.5-7b"]) == 2
    assert main(["--vram", "0", "qwen2.5-7b"]) == 2
    assert main(["qwen2.5-7b", "--batch-size", "0", "--vram", "16"]) == 2
    assert main(["qwen2.5-7b", "--seq-len", "-1", "--vram", "16"]) == 2
    assert main(["vit-large", "--in-channels", "0", "--vram", "16"]) == 2
    assert main(["nonexistent-bare-model", "--vram", "16"]) == 2
    assert main(["bad/repo/with/extra/slashes", "--vram", "16"]) == 2
    assert main(["/leading-slash", "--vram", "16"]) == 2
    assert main(["unknown-org/never-cached", "--offline", "--vram", "16"]) == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "Traceback" not in err


def test_hardware_detectors_mocked() -> None:
    # NVIDIA multi-GPU
    with (
        patch("vramfit.hardware.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch(
            "vramfit.hardware._run_cmd",
            return_value="NVIDIA RTX 4090, 24564, 23000\nNVIDIA RTX 4090, 24564, 23100",
        ),
    ):
        nv = _detect_nvidia()
        assert nv is not None
        assert nv.backend == "cuda"
        assert nv.num_gpus == 2
        assert nv.total_vram_gb == pytest.approx(23.99, abs=0.05)

    # Apple Silicon unified memory
    with (
        patch("vramfit.hardware.sys.platform", "darwin"),
        patch("vramfit.hardware.shutil.which", return_value="/usr/sbin/sysctl"),
        patch(
            "vramfit.hardware._run_cmd",
            side_effect=[str(64 * 1024**3), "Apple M3 Max"],
        ),
    ):
        mps = _detect_apple_silicon()
        assert mps is not None
        assert mps.backend == "mps"
        assert mps.unified_memory is True
        assert mps.total_vram_gb == pytest.approx(48.0, abs=0.1)

    # AMD ROCm JSON
    rocm_payload = json.dumps(
        {
            "card0": {
                "Card Series": "Radeon RX 7900 XTX",
                "VRAM Total Memory (B)": str(24 * 1024**3),
                "VRAM Total Used Memory (B)": str(2 * 1024**3),
            }
        }
    )
    with (
        patch("vramfit.hardware.shutil.which", return_value="/opt/rocm/bin/rocm-smi"),
        patch("vramfit.hardware._run_cmd", return_value=rocm_payload),
    ):
        amd = _detect_amd_rocm()
        assert amd is not None
        assert amd.backend == "rocm"
        assert amd.total_vram_gb == pytest.approx(24.0, abs=0.1)
        assert amd.free_vram_gb == pytest.approx(22.0, abs=0.1)

    # Fallback when no hardware probe succeeds
    with (
        patch("vramfit.hardware._detect_nvidia", return_value=None),
        patch("vramfit.hardware._detect_apple_silicon", return_value=None),
        patch("vramfit.hardware._detect_amd_rocm", return_value=None),
    ):
        fb = detect_hardware()
        assert fb.backend == "fallback"
        assert fb.total_vram_gb == 24.0


def test_cli_matrix_and_bare_invocation(capsys: pytest.CaptureFixture[str]) -> None:
    # Bare invocation -> matrix + tip hint
    rc_bare = main(["--vram", "16", "--no-color"])
    assert rc_bare == 0
    out_bare = capsys.readouterr().out
    assert "Hardware Fit Matrix" in out_bare
    assert "Tip:" in out_bare

    # Explicit `vramfit matrix` subcommand
    rc_mat = main(["matrix", "--vram", "24", "--category", "vlm", "--no-color"])
    assert rc_mat == 0
    out_mat = capsys.readouterr().out
    assert "qwen2.5-vl-7b" in out_mat
    assert "vit-base" not in out_mat

    # `vramfit matrix --json`
    rc_json = main(["matrix", "--vram", "16", "--category", "llm", "--json"])
    assert rc_json == 0
    data = json.loads(capsys.readouterr().out)
    assert data["settings"]["category"] == "llm"
    assert data["hardware"]["total_vram_gb"] == 16.0
    assert len(data["rows"]) >= 8


def test_cli_chunked_ce_hyperspectral_and_export(capsys: pytest.CaptureFixture[str]) -> None:
    # Chunked CE flag (--liger-kernel alias) exposed in JSON breakdown
    rc1 = main(
        [
            "qwen2.5-7b",
            "--method",
            "lora",
            "--batch-size",
            "4",
            "--seq-len",
            "4096",
            "--grad-checkpointing",
            "--liger-kernel",
            "--vram",
            "24",
            "--json",
        ]
    )
    assert rc1 == 0
    payload1 = json.loads(capsys.readouterr().out)
    assert payload1["config"]["chunked_ce"] is True
    assert payload1["breakdown"]["logits_gb"] < 0.5

    # Hyperspectral ViT flags
    rc2 = main(
        [
            "vit-large",
            "--method",
            "full",
            "--image-size",
            "512",
            "--patch-size",
            "16",
            "--in-channels",
            "100",
            "--batch-size",
            "8",
            "--vram",
            "16",
            "--no-color",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Vision:" in out2
    assert (
        "512" in out2 and "100ch" in out2 and "patch=16" in out2 and "1,024 visual tokens" in out2
    )

    # Export LLaMA-Factory with --quiet
    rc3 = main(
        [
            "qwen2.5-7b",
            "--method",
            "qlora",
            "--grad-checkpointing",
            "--chunked-ce",
            "--vram",
            "16",
            "--export",
            "llamafactory",
            "--quiet",
        ]
    )
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "model_name_or_path: Qwen/Qwen2.5-7B-Instruct" in out3
    assert "enable_liger_kernel: true" in out3
    assert "Estimated Peak / GPU" not in out3

    # Export TRL in JSON mode
    rc4 = main(
        [
            "qwen2.5-7b",
            "--method",
            "qlora",
            "--grad-checkpointing",
            "--chunked-ce",
            "--vram",
            "16",
            "--export",
            "trl",
            "--json",
        ]
    )
    assert rc4 == 0
    payload4 = json.loads(capsys.readouterr().out)
    assert payload4["export"]["format"] == "trl"
    assert "--use_liger_kernel" in payload4["export"]["content"]


@pytest.mark.parametrize("mode", [["--detect-gpu"], ["matrix"], ["qwen2.5-7b"]])
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_vram_is_rejected(mode, value, capsys):
    assert main([*mode, f"--vram={value}", "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "finite positive" in captured.err


def test_detect_gpu_rejects_invalid_gpu_count(capsys):
    assert main(["--detect-gpu", "--gpus", "0", "--vram", "24", "--json"]) == 2
    captured = capsys.readouterr()
    assert not captured.out
    assert "--gpus" in captured.err
