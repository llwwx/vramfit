"""Unit tests for the 3-tier zero-download model resolver."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from vramfit.resolver import PRESETS, parse_hf_config, resolve_from_param_count, resolve_model


def test_all_required_presets_present_and_valid() -> None:
    expected = {
        "smollm2-135m",
        "qwen2.5-0.5b",
        "qwen2.5-1.5b",
        "qwen2.5-3b",
        "qwen2.5-7b",
        "qwen2.5-14b",
        "qwen2.5-32b",
        "qwen2.5-72b",
        "qwen3-8b",
        "qwen3-32b",
        "llama-3.2-1b",
        "llama-3.2-3b",
        "llama-3.1-8b",
        "llama-3.1-70b",
        "llama-3.3-70b",
        "deepseek-r1-distill-7b",
        "deepseek-r1-distill-32b",
        "mistral-7b",
        "gemma-2-9b",
        "qwen2.5-vl-3b",
        "qwen2.5-vl-7b",
        "llava-1.5-7b",
        "vit-base",
        "vit-large",
        "vit-huge",
        "swin-large",
        "clip-vit-l-14",
    }
    assert len(PRESETS) >= 22
    assert expected.issubset(set(PRESETS.keys()))

    for key in expected:
        arch = resolve_model(key)
        assert arch.source == "preset"
        assert arch.hf_repo_id is not None and "/" in arch.hf_repo_id
        assert arch.total_params > 0
        assert arch.hidden_size > 0
        assert arch.num_layers > 0
        assert arch.hidden_size % arch.num_heads == 0
        assert arch.num_heads % arch.num_kv_heads == 0


def test_preset_aliases_and_case_insensitivity() -> None:
    assert resolve_model("QWEN2.5-7B").name == "qwen2.5-7b"
    assert resolve_model("Qwen2.5-7B-Instruct").name == "qwen2.5-7b"
    assert resolve_model("llama3.1-8b").name == "llama-3.1-8b"
    assert resolve_model("vit-base-patch16-224").name == "vit-base"
    assert resolve_model("clip-vit-large-patch14").name == "clip-vit-l-14"


@pytest.mark.parametrize(
    ("spec", "expected_params"),
    [
        ("7b", 7_000_000_000),
        ("1.5b", 1_500_000_000),
        ("350m", 350_000_000),
        ("70B", 70_000_000_000),
        ("135M", 135_000_000),
    ],
)
def test_raw_param_count_heuristic(spec: str, expected_params: int) -> None:
    arch = resolve_from_param_count(spec)
    assert arch is not None
    assert arch.source == "heuristic"
    assert arch.modality == "llm"
    assert arch.total_params == expected_params
    assert arch.hidden_size % arch.num_heads == 0
    assert arch.num_heads % arch.num_kv_heads == 0
    assert arch.intermediate_size > arch.hidden_size
    assert resolve_model(spec).total_params == expected_params


class _FakeHTTPResponse(io.BytesIO):
    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_hf_config_fetcher_mirror_token_and_disk_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VRAMFIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.example.com/")
    monkeypatch.setenv("HF_TOKEN", "hf_test_token_123")

    fake_cfg = {
        "model_type": "llama",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 128256,
        "tie_word_embeddings": False,
    }
    captured_requests: list[Any] = []

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        captured_requests.append((req.full_url, dict(req.header_items()), timeout))
        return _FakeHTTPResponse(json.dumps(fake_cfg).encode("utf-8"))

    with patch("vramfit.resolver.urllib.request.urlopen", side_effect=_fake_urlopen):
        arch1 = resolve_model("acme/custom-llama-8b")

    assert arch1.source == "hf-hub"
    assert arch1.modality == "llm"
    assert 7_900_000_000 < arch1.total_params < 8_200_000_000
    assert len(captured_requests) == 1
    url, headers, timeout = captured_requests[0]
    assert url == "https://hf-mirror.example.com/acme/custom-llama-8b/resolve/main/config.json"
    assert headers.get("Authorization") == "Bearer hf_test_token_123"
    assert timeout == pytest.approx(2.5)

    # Second call should load from local cache without invoking urlopen
    with patch(
        "vramfit.resolver.urllib.request.urlopen", side_effect=AssertionError("Should use cache")
    ):
        arch2 = resolve_model("acme/custom-llama-8b")
    assert arch2.source == "hf-cache"
    assert arch2.total_params == arch1.total_params


def test_parse_nested_multimodal_vlm_and_moe_and_vision() -> None:
    # Nested text_config + vision_config (LLaVA style)
    llava_cfg = {
        "model_type": "llava",
        "text_config": {
            "model_type": "llama",
            "hidden_size": 4096,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 32,
            "intermediate_size": 11008,
            "vocab_size": 32064,
        },
        "vision_config": {
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "intermediate_size": 4096,
            "patch_size": 14,
            "image_size": 336,
        },
    }
    llava = parse_hf_config(llava_cfg, name="llava-hf/llava-1.5-7b-hf")
    assert llava.modality == "vlm"
    assert llava.vision is not None
    assert llava.vision.image_size == 336
    assert llava.vision.num_patches() == 576
    assert 6_900_000_000 < llava.total_params < 7_400_000_000

    # Qwen2.5-VL style: top-level text fields + nested vision_config using `depth`
    qwen_vl_cfg = {
        "model_type": "qwen2_5_vl",
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "intermediate_size": 18944,
        "vocab_size": 152064,
        "vision_config": {
            "hidden_size": 1280,
            "depth": 32,
            "num_heads": 16,
            "intermediate_size": 3420,
            "patch_size": 14,
            "spatial_merge_size": 2,
        },
    }
    qvl = parse_hf_config(qwen_vl_cfg, name="Qwen/Qwen2.5-VL-7B-Instruct")
    assert qvl.modality == "vlm"
    assert qvl.vision is not None
    assert qvl.vision.num_layers == 32
    assert qvl.vision.spatial_merge_size == 2

    # MoE config (Mixtral 8x7B)
    mixtral_cfg = {
        "model_type": "mixtral",
        "hidden_size": 4096,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "vocab_size": 32000,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
    }
    mixtral = parse_hf_config(mixtral_cfg, name="mistralai/Mixtral-8x7B-v0.1")
    assert mixtral.is_moe is True
    assert mixtral.num_experts == 8
    assert mixtral.num_experts_per_tok == 2
    assert 45_000_000_000 < mixtral.total_params < 48_000_000_000
    assert mixtral.active_params is not None
    assert 12_000_000_000 < mixtral.active_params < 14_000_000_000

    # Pure vision config (ViT)
    vit_cfg = {
        "model_type": "vit",
        "hidden_size": 768,
        "num_hidden_layers": 12,
        "num_attention_heads": 12,
        "intermediate_size": 3072,
        "patch_size": 16,
        "image_size": 224,
    }
    vit = parse_hf_config(vit_cfg, name="google/vit-base-patch16-224")
    assert vit.modality == "vision"
    assert vit.vision is not None
    assert 80_000_000 < vit.total_params < 92_000_000


def test_local_config_file_and_offline_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VRAMFIT_CACHE_DIR", str(tmp_path / "cache"))

    # Local config.json directory
    model_dir = tmp_path / "my-local-llm"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 1536,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "intermediate_size": 8960,
                "vocab_size": 151936,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    local_arch = resolve_model(str(model_dir))
    assert local_arch.source == "local-config"
    assert 1_450_000_000 < local_arch.total_params < 1_650_000_000

    # Gated/known HF ID falls back to built-in preset when offline
    fallback_arch = resolve_model("meta-llama/Llama-3.1-8B-Instruct", offline=True)
    assert fallback_arch.source == "preset"
    assert fallback_arch.hidden_size == 4096

    # Unknown HF ID in offline mode raises RuntimeError
    with pytest.raises(RuntimeError):
        resolve_model("unknown-org/never-cached-model", offline=True)

    # Unknown bare name raises ValueError
    with pytest.raises(ValueError):
        resolve_model("totally-unknown-model")
