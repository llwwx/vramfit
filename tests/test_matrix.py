"""Unit tests for the Hardware Fit Matrix (`vramfit matrix`)."""

from __future__ import annotations

import json

import pytest

from vramfit.matrix import compute_matrix, find_max_safe_seq_len, render_matrix, render_matrix_json
from vramfit.models import HardwareSpec
from vramfit.resolver import resolve_model


def _gpu(vram_gb: float, name: str = "Test GPU") -> HardwareSpec:
    return HardwareSpec(name=name, total_vram_gb=vram_gb, num_gpus=1, backend="manual")


def test_matrix_all_categories_on_16gb_gpu() -> None:
    hw = _gpu(16.0, "NVIDIA RTX 5080 Laptop GPU")
    report = compute_matrix(hw, category="all", seq_len=2048, batch_size=1)

    modalities = {r.modality for r in report.rows}
    assert modalities == {"llm", "vlm", "vision"}
    assert len(report.rows) >= 14

    by_name = {r.model: r for r in report.rows}
    # Small model fits Full FT on 16 GB; 7B fits QLoRA; 72B OOMs everything on single 16 GB
    assert by_name["qwen2.5-0.5b"].full_ft.fit_status == "FITS COMFORTABLY"
    assert by_name["qwen2.5-7b"].qlora.fit_status == "FITS COMFORTABLY"
    assert by_name["qwen2.5-7b"].full_ft.fit_status == "OOM"
    assert by_name["qwen2.5-72b"].qlora.fit_status == "OOM"
    assert by_name["qwen2.5-72b"].max_seq_exact == 0
    assert by_name["qwen2.5-72b"].max_seq_label == "—"

    # Non-causal models (pure Vision backbones AND dual-encoder CLIP) mark DPO as N/A
    assert by_name["vit-large"].dpo_qlora.applicable is False
    assert by_name["vit-large"].dpo_qlora.fit_status == "N/A"
    assert by_name["clip-vit-l-14"].dpo_qlora.applicable is False
    assert by_name["clip-vit-l-14"].dpo_qlora.fit_status == "N/A"
    assert by_name["clip-vit-l-14"].group == "vision"

    # Summary accurately identifies upper tiers
    assert report.summary["full_ft"] is not None
    assert report.summary["lora"] is not None
    assert report.summary["qlora"] is not None


def test_matrix_category_filters_and_json() -> None:
    hw = _gpu(24.0)
    for cat in ("llm", "vlm", "vision"):
        rep = compute_matrix(hw, category=cat)
        assert all(r.group == cat for r in rep.rows)
        parsed = json.loads(render_matrix_json(rep))
        assert parsed["settings"]["category"] == cat
        assert len(parsed["rows"]) == len(rep.rows)
        assert "summary" in parsed

    with pytest.raises(ValueError):
        compute_matrix(hw, category="audio")


def test_binary_search_max_safe_seq_scales_with_vram() -> None:
    arch = resolve_model("qwen2.5-7b")
    seq_16, lbl_16, method_16 = find_max_safe_seq_len(arch, _gpu(16.0))
    seq_48, lbl_48, method_48 = find_max_safe_seq_len(arch, _gpu(48.0))
    seq_4, lbl_4, method_4 = find_max_safe_seq_len(arch, _gpu(4.0))

    assert seq_16 is not None and seq_16 >= 4096
    assert lbl_16 in {"4k", "8k", "16k", "32k", "64k"}
    assert method_16 == "qlora"

    assert seq_48 is not None and seq_48 >= seq_16
    assert lbl_48 in {"32k", "64k"}
    assert method_48 == "qlora"

    assert seq_4 == 0
    assert lbl_4 == "—"
    assert method_4 is None


def test_render_matrix_text_and_hint() -> None:
    hw = _gpu(16.0, "RTX 5080 Laptop")
    rep = compute_matrix(hw, category="all")
    text = render_matrix(rep, use_color=False, show_hint=True)
    assert "Hardware Fit Matrix" in text
    assert "RTX 5080 Laptop" in text
    assert "qwen2.5-7b" in text
    assert "qwen2.5-vl-7b" in text
    assert "vit-large" in text
    assert "On your RTX 5080 Laptop" in text
    assert "Tip:" in text
