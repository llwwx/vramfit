"""Zero-download model architecture resolver (presets, scaling heuristics, HF config.json)."""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from vramfit.models import ModelArch, VisionConfig

HF_TIMEOUT_SECONDS = 2.5

# ---------------------------------------------------------------------------
# 1. Built-in Presets (27 verified modern LLM / VLM / Vision architectures)
# ---------------------------------------------------------------------------


def _build_presets() -> dict[str, ModelArch]:
    return {
        # --- LLMs (19) ---
        "smollm2-135m": ModelArch(
            name="smollm2-135m",
            source="preset",
            modality="llm",
            total_params=134_515_008,
            hidden_size=576,
            num_layers=30,
            num_heads=9,
            num_kv_heads=3,
            intermediate_size=1536,
            vocab_size=49152,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=8192,
            hf_repo_id="HuggingFaceTB/SmolLM2-135M-Instruct",
        ),
        "qwen2.5-0.5b": ModelArch(
            name="qwen2.5-0.5b",
            source="preset",
            modality="llm",
            total_params=494_032_768,
            hidden_size=896,
            num_layers=24,
            num_heads=14,
            num_kv_heads=2,
            intermediate_size=4864,
            vocab_size=151936,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=32768,
            hf_repo_id="Qwen/Qwen2.5-0.5B-Instruct",
        ),
        "llama-3.2-1b": ModelArch(
            name="llama-3.2-1b",
            source="preset",
            modality="llm",
            total_params=1_235_814_400,
            hidden_size=2048,
            num_layers=16,
            num_heads=32,
            num_kv_heads=8,
            intermediate_size=8192,
            vocab_size=128256,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="meta-llama/Llama-3.2-1B-Instruct",
        ),
        "qwen2.5-1.5b": ModelArch(
            name="qwen2.5-1.5b",
            source="preset",
            modality="llm",
            total_params=1_543_714_304,
            hidden_size=1536,
            num_layers=28,
            num_heads=12,
            num_kv_heads=2,
            intermediate_size=8960,
            vocab_size=151936,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=32768,
            hf_repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        ),
        "qwen2.5-3b": ModelArch(
            name="qwen2.5-3b",
            source="preset",
            modality="llm",
            total_params=3_085_938_688,
            hidden_size=2048,
            num_layers=36,
            num_heads=16,
            num_kv_heads=2,
            intermediate_size=11008,
            vocab_size=151936,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=32768,
            hf_repo_id="Qwen/Qwen2.5-3B-Instruct",
        ),
        "llama-3.2-3b": ModelArch(
            name="llama-3.2-3b",
            source="preset",
            modality="llm",
            total_params=3_212_749_824,
            hidden_size=3072,
            num_layers=28,
            num_heads=24,
            num_kv_heads=8,
            intermediate_size=8192,
            vocab_size=128256,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="meta-llama/Llama-3.2-3B-Instruct",
        ),
        "mistral-7b": ModelArch(
            name="mistral-7b",
            source="preset",
            modality="llm",
            total_params=7_248_023_552,
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=32768,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=32768,
            hf_repo_id="mistralai/Mistral-7B-Instruct-v0.3",
        ),
        "qwen2.5-7b": ModelArch(
            name="qwen2.5-7b",
            source="preset",
            modality="llm",
            total_params=7_615_616_512,
            hidden_size=3584,
            num_layers=28,
            num_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="Qwen/Qwen2.5-7B-Instruct",
        ),
        "deepseek-r1-distill-7b": ModelArch(
            name="deepseek-r1-distill-7b",
            source="preset",
            modality="llm",
            total_params=7_615_616_512,
            hidden_size=3584,
            num_layers=28,
            num_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        ),
        "llama-3.1-8b": ModelArch(
            name="llama-3.1-8b",
            source="preset",
            modality="llm",
            total_params=8_030_261_248,
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=128256,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="meta-llama/Llama-3.1-8B-Instruct",
        ),
        "qwen3-8b": ModelArch(
            name="qwen3-8b",
            source="preset",
            modality="llm",
            total_params=8_190_735_360,
            hidden_size=4096,
            num_layers=36,
            num_heads=32,
            num_kv_heads=8,
            intermediate_size=12288,
            vocab_size=151936,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=40960,
            hf_repo_id="Qwen/Qwen3-8B",
        ),
        "gemma-2-9b": ModelArch(
            name="gemma-2-9b",
            source="preset",
            modality="llm",
            total_params=9_241_705_984,
            hidden_size=3584,
            num_layers=42,
            num_heads=16,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=256000,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=8192,
            hf_repo_id="google/gemma-2-9b-it",
        ),
        "qwen2.5-14b": ModelArch(
            name="qwen2.5-14b",
            source="preset",
            modality="llm",
            total_params=14_770_033_664,
            hidden_size=5120,
            num_layers=48,
            num_heads=40,
            num_kv_heads=8,
            intermediate_size=13824,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="Qwen/Qwen2.5-14B-Instruct",
        ),
        "qwen2.5-32b": ModelArch(
            name="qwen2.5-32b",
            source="preset",
            modality="llm",
            total_params=32_763_876_352,
            hidden_size=5120,
            num_layers=64,
            num_heads=40,
            num_kv_heads=8,
            intermediate_size=27648,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="Qwen/Qwen2.5-32B-Instruct",
        ),
        "deepseek-r1-distill-32b": ModelArch(
            name="deepseek-r1-distill-32b",
            source="preset",
            modality="llm",
            total_params=32_763_876_352,
            hidden_size=5120,
            num_layers=64,
            num_heads=40,
            num_kv_heads=8,
            intermediate_size=27648,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        ),
        "qwen3-32b": ModelArch(
            name="qwen3-32b",
            source="preset",
            modality="llm",
            total_params=32_762_123_264,
            hidden_size=5120,
            num_layers=64,
            num_heads=64,
            num_kv_heads=8,
            intermediate_size=25600,
            vocab_size=151936,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=40960,
            hf_repo_id="Qwen/Qwen3-32B",
        ),
        "llama-3.1-70b": ModelArch(
            name="llama-3.1-70b",
            source="preset",
            modality="llm",
            total_params=70_553_706_496,
            hidden_size=8192,
            num_layers=80,
            num_heads=64,
            num_kv_heads=8,
            intermediate_size=28672,
            vocab_size=128256,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="meta-llama/Llama-3.1-70B-Instruct",
        ),
        "llama-3.3-70b": ModelArch(
            name="llama-3.3-70b",
            source="preset",
            modality="llm",
            total_params=70_553_706_496,
            hidden_size=8192,
            num_layers=80,
            num_heads=64,
            num_kv_heads=8,
            intermediate_size=28672,
            vocab_size=128256,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="meta-llama/Llama-3.3-70B-Instruct",
        ),
        "qwen2.5-72b": ModelArch(
            name="qwen2.5-72b",
            source="preset",
            modality="llm",
            total_params=72_706_203_648,
            hidden_size=8192,
            num_layers=80,
            num_heads=64,
            num_kv_heads=8,
            intermediate_size=29568,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=131072,
            hf_repo_id="Qwen/Qwen2.5-72B-Instruct",
        ),
        # --- VLMs (5 generative VLMs) ---
        "paligemma2-3b": ModelArch(
            name="paligemma2-3b",
            source="preset",
            modality="vlm",
            total_params=3_032_000_000,
            hidden_size=2304,
            num_layers=26,
            num_heads=8,
            num_kv_heads=4,
            intermediate_size=9216,
            vocab_size=257216,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=8192,
            hf_repo_id="google/paligemma2-3b-pt-224",
            vision=VisionConfig(
                hidden_size=1152,
                num_layers=27,
                num_heads=16,
                intermediate_size=4304,
                patch_size=14,
                image_size=224,
                spatial_merge_size=1,
                num_params=412_000_000,
                is_swiglu=False,
            ),
        ),
        "qwen2.5-vl-3b": ModelArch(
            name="qwen2.5-vl-3b",
            source="preset",
            modality="vlm",
            total_params=3_754_622_976,
            hidden_size=2048,
            num_layers=36,
            num_heads=16,
            num_kv_heads=2,
            intermediate_size=11008,
            vocab_size=151936,
            tie_word_embeddings=True,
            is_swiglu=True,
            max_position_embeddings=128000,
            hf_repo_id="Qwen/Qwen2.5-VL-3B-Instruct",
            vision=VisionConfig(
                hidden_size=1280,
                num_layers=32,
                num_heads=16,
                intermediate_size=3420,
                patch_size=14,
                image_size=448,
                spatial_merge_size=2,
                num_params=668_684_288,
                is_swiglu=True,
            ),
        ),
        "qwen2.5-vl-7b": ModelArch(
            name="qwen2.5-vl-7b",
            source="preset",
            modality="vlm",
            total_params=8_292_166_656,
            hidden_size=3584,
            num_layers=28,
            num_heads=28,
            num_kv_heads=4,
            intermediate_size=18944,
            vocab_size=152064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=128000,
            hf_repo_id="Qwen/Qwen2.5-VL-7B-Instruct",
            vision=VisionConfig(
                hidden_size=1280,
                num_layers=32,
                num_heads=16,
                intermediate_size=3420,
                patch_size=14,
                image_size=448,
                spatial_merge_size=2,
                num_params=676_550_144,
                is_swiglu=True,
            ),
        ),
        "llava-1.5-7b": ModelArch(
            name="llava-1.5-7b",
            source="preset",
            modality="vlm",
            total_params=7_063_427_072,
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=32,
            intermediate_size=11008,
            vocab_size=32064,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=4096,
            hf_repo_id="llava-hf/llava-1.5-7b-hf",
            vision=VisionConfig(
                hidden_size=1024,
                num_layers=24,
                num_heads=16,
                intermediate_size=4096,
                patch_size=14,
                image_size=336,
                spatial_merge_size=1,
                num_params=304_000_000,
                is_swiglu=False,
            ),
        ),
        "internvl2.5-8b": ModelArch(
            name="internvl2.5-8b",
            source="preset",
            modality="vlm",
            total_params=8_080_000_000,
            hidden_size=4096,
            num_layers=32,
            num_heads=32,
            num_kv_heads=8,
            intermediate_size=14336,
            vocab_size=92553,
            tie_word_embeddings=False,
            is_swiglu=True,
            max_position_embeddings=32768,
            hf_repo_id="OpenGVLab/InternVL2_5-8B",
            vision=VisionConfig(
                hidden_size=1024,
                num_layers=24,
                num_heads=16,
                intermediate_size=4096,
                patch_size=14,
                image_size=448,
                spatial_merge_size=2,
                num_params=304_000_000,
                is_swiglu=False,
            ),
        ),
        # --- Vision Backbones & Dual-Encoder CLIP (5) ---
        "vit-base": ModelArch(
            name="vit-base",
            source="preset",
            modality="vision",
            total_params=86_567_656,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            num_kv_heads=12,
            intermediate_size=3072,
            vocab_size=1000,
            tie_word_embeddings=False,
            is_swiglu=False,
            is_causal=False,
            max_position_embeddings=197,
            hf_repo_id="google/vit-base-patch16-224",
            vision=VisionConfig(
                hidden_size=768,
                num_layers=12,
                num_heads=12,
                intermediate_size=3072,
                patch_size=16,
                image_size=224,
                spatial_merge_size=1,
                num_params=86_567_656,
                is_swiglu=False,
            ),
        ),
        "swin-large": ModelArch(
            name="swin-large",
            source="preset",
            modality="vision",
            total_params=196_532_476,
            hidden_size=768,
            num_layers=24,
            num_heads=24,
            num_kv_heads=24,
            intermediate_size=3072,
            vocab_size=1000,
            tie_word_embeddings=False,
            is_swiglu=False,
            is_causal=False,
            max_position_embeddings=3136,
            hf_repo_id="microsoft/swin-large-patch4-window7-224",
            vision=VisionConfig(
                hidden_size=768,
                num_layers=24,
                num_heads=24,
                intermediate_size=3072,
                patch_size=4,
                image_size=224,
                spatial_merge_size=4,
                num_params=196_532_476,
                is_swiglu=False,
            ),
            notes=["Hierarchical Swin Transformer (4-stage shifted-window approximation)."],
        ),
        "vit-large": ModelArch(
            name="vit-large",
            source="preset",
            modality="vision",
            total_params=304_326_632,
            hidden_size=1024,
            num_layers=24,
            num_heads=16,
            num_kv_heads=16,
            intermediate_size=4096,
            vocab_size=1000,
            tie_word_embeddings=False,
            is_swiglu=False,
            is_causal=False,
            max_position_embeddings=197,
            hf_repo_id="google/vit-large-patch16-224",
            vision=VisionConfig(
                hidden_size=1024,
                num_layers=24,
                num_heads=16,
                intermediate_size=4096,
                patch_size=16,
                image_size=224,
                spatial_merge_size=1,
                num_params=304_326_632,
                is_swiglu=False,
            ),
        ),
        "vit-huge": ModelArch(
            name="vit-huge",
            source="preset",
            modality="vision",
            total_params=632_045_800,
            hidden_size=1280,
            num_layers=32,
            num_heads=16,
            num_kv_heads=16,
            intermediate_size=5120,
            vocab_size=1000,
            tie_word_embeddings=False,
            is_swiglu=False,
            is_causal=False,
            max_position_embeddings=257,
            hf_repo_id="google/vit-huge-patch14-224",
            vision=VisionConfig(
                hidden_size=1280,
                num_layers=32,
                num_heads=16,
                intermediate_size=5120,
                patch_size=14,
                image_size=224,
                spatial_merge_size=1,
                num_params=632_045_800,
                is_swiglu=False,
            ),
        ),
        "clip-vit-l-14": ModelArch(
            name="clip-vit-l-14",
            source="preset",
            modality="vlm",
            total_params=427_616_513,
            hidden_size=768,
            num_layers=12,
            num_heads=12,
            num_kv_heads=12,
            intermediate_size=3072,
            vocab_size=49408,
            tie_word_embeddings=False,
            is_swiglu=False,
            is_causal=False,
            max_position_embeddings=77,
            hf_repo_id="openai/clip-vit-large-patch14",
            vision=VisionConfig(
                hidden_size=1024,
                num_layers=24,
                num_heads=16,
                intermediate_size=4096,
                patch_size=14,
                image_size=224,
                spatial_merge_size=1,
                num_params=304_000_000,
                is_swiglu=False,
            ),
            notes=[
                "Dual-encoder CLIP (ViT-L/14 vision + 12-layer contrastive text encoder; non-causal)."
            ],
        ),
    }


PRESETS: dict[str, ModelArch] = _build_presets()

# Shorthand non-slash aliases -> canonical preset key
_SHORTHAND_ALIASES: dict[str, str] = {
    "qwen2.5-0.5b-instruct": "qwen2.5-0.5b",
    "qwen2.5-1.5b-instruct": "qwen2.5-1.5b",
    "qwen2.5-3b-instruct": "qwen2.5-3b",
    "qwen2.5-7b-instruct": "qwen2.5-7b",
    "qwen2.5-14b-instruct": "qwen2.5-14b",
    "qwen2.5-32b-instruct": "qwen2.5-32b",
    "qwen2.5-72b-instruct": "qwen2.5-72b",
    "qwen2.5-vl-3b-instruct": "qwen2.5-vl-3b",
    "qwen2.5-vl-7b-instruct": "qwen2.5-vl-7b",
    "qwen3-8b-instruct": "qwen3-8b",
    "qwen3-32b-instruct": "qwen3-32b",
    "llama3.2-1b": "llama-3.2-1b",
    "llama-3.2-1b-instruct": "llama-3.2-1b",
    "llama3.2-3b": "llama-3.2-3b",
    "llama-3.2-3b-instruct": "llama-3.2-3b",
    "llama3.1-8b": "llama-3.1-8b",
    "llama-3.1-8b-instruct": "llama-3.1-8b",
    "llama3.1-70b": "llama-3.1-70b",
    "llama-3.1-70b-instruct": "llama-3.1-70b",
    "llama3.3-70b": "llama-3.3-70b",
    "llama-3.3-70b-instruct": "llama-3.3-70b",
    "deepseek-r1-distill-qwen-7b": "deepseek-r1-distill-7b",
    "deepseek-r1-distill-qwen-32b": "deepseek-r1-distill-32b",
    "mistral-7b-v0.3": "mistral-7b",
    "mistral-7b-instruct": "mistral-7b",
    "gemma2-9b": "gemma-2-9b",
    "gemma-2-9b-it": "gemma-2-9b",
    "smollm2-135m-instruct": "smollm2-135m",
    "llava-1.5-7b-hf": "llava-1.5-7b",
    "paligemma2-3b-pt-224": "paligemma2-3b",
    "internvl2_5-8b": "internvl2.5-8b",
    "vit-base-patch16-224": "vit-base",
    "vit-large-patch16-224": "vit-large",
    "vit-huge-patch14-224": "vit-huge",
    "swin-large-patch4-window7-224": "swin-large",
    "clip-vit-large-patch14": "clip-vit-l-14",
}

# Fallback aliases when a gated or offline HF repo ID cannot be fetched
_HF_FALLBACK_ALIASES: dict[str, str] = {
    (arch.hf_repo_id.lower()): key for key, arch in PRESETS.items() if arch.hf_repo_id
}
_HF_FALLBACK_ALIASES.update(
    {
        "qwen/qwen2.5-0.5b": "qwen2.5-0.5b",
        "qwen/qwen2.5-1.5b": "qwen2.5-1.5b",
        "qwen/qwen2.5-3b": "qwen2.5-3b",
        "qwen/qwen2.5-7b": "qwen2.5-7b",
        "qwen/qwen2.5-14b": "qwen2.5-14b",
        "qwen/qwen2.5-32b": "qwen2.5-32b",
        "qwen/qwen2.5-72b": "qwen2.5-72b",
        "meta-llama/llama-3.1-8b": "llama-3.1-8b",
        "meta-llama/meta-llama-3.1-8b": "llama-3.1-8b",
        "meta-llama/meta-llama-3.1-8b-instruct": "llama-3.1-8b",
        "meta-llama/llama-3.1-70b": "llama-3.1-70b",
        "meta-llama/llama-3.2-1b": "llama-3.2-1b",
        "meta-llama/llama-3.2-3b": "llama-3.2-3b",
        "huggingfacetb/smollm2-135m": "smollm2-135m",
        "mistralai/mistral-7b-v0.3": "mistral-7b",
        "google/gemma-2-9b": "gemma-2-9b",
    }
)


def list_presets() -> list[ModelArch]:
    """Return all built-in presets in canonical order."""
    return list(PRESETS.values())


# ---------------------------------------------------------------------------
# 2. Raw Param Count Heuristic (e.g. "7b", "1.5b", "350m")
# ---------------------------------------------------------------------------

_PARAM_COUNT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([mMbB])\s*$")

# Empirical anchor points: (params_in_billions, hidden_size, num_layers, head_dim, kv_heads, ffn_mult)
_SCALING_ANCHORS: list[tuple[float, int, int, int, int, float]] = [
    (0.05, 512, 12, 64, 2, 2.7),
    (0.135, 576, 30, 64, 3, 2.7),
    (0.5, 896, 24, 64, 2, 4.5),
    (1.5, 1536, 28, 128, 2, 4.5),
    (3.0, 2560, 32, 128, 4, 3.5),
    (7.0, 3584, 28, 128, 4, 4.0),
    (8.0, 4096, 32, 128, 8, 3.5),
    (14.0, 5120, 48, 128, 8, 2.7),
    (32.0, 5120, 64, 128, 8, 4.5),
    (70.0, 8192, 80, 128, 8, 3.5),
    (120.0, 10240, 88, 128, 8, 3.5),
    (405.0, 16384, 126, 128, 8, 3.25),
]


def _round_to_multiple(val: float, multiple: int) -> int:
    return max(multiple, int(round(val / multiple)) * multiple)


def resolve_from_param_count(spec: str) -> ModelArch | None:
    """Parse raw parameter strings like '7b', '1.5b', '350m' via empirical Transformer scaling."""
    match = _PARAM_COUNT_RE.match(spec)
    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2).lower()
    if value <= 0:
        raise ValueError(f"Parameter count must be positive, got '{spec}'.")

    params_b = value if unit == "b" else value / 1000.0
    total_params = int(round(params_b * 1_000_000_000))

    # Log-linear interpolation between nearest anchors
    log_p = math.log10(max(params_b, 0.01))
    anchors = _SCALING_ANCHORS
    if params_b <= anchors[0][0]:
        scale = (params_b / anchors[0][0]) ** 0.35
        h_raw = anchors[0][1] * scale
        l_raw = max(6, int(round(anchors[0][2] * (params_b / anchors[0][0]) ** 0.2)))
        head_dim = 64
        kv_raw = 2
        ffn_mult = 2.7
    elif params_b >= anchors[-1][0]:
        scale = (params_b / anchors[-1][0]) ** 0.38
        h_raw = anchors[-1][1] * scale
        l_raw = int(round(anchors[-1][2] * (params_b / anchors[-1][0]) ** 0.24))
        head_dim = 128
        kv_raw = 8
        ffn_mult = 3.25
    else:
        lo, hi = anchors[0], anchors[-1]
        for i in range(len(anchors) - 1):
            if anchors[i][0] <= params_b <= anchors[i + 1][0]:
                lo, hi = anchors[i], anchors[i + 1]
                break
        t = (log_p - math.log10(lo[0])) / max(1e-9, math.log10(hi[0]) - math.log10(lo[0]))
        h_raw = lo[1] * ((hi[1] / lo[1]) ** t)
        l_raw = lo[2] + t * (hi[2] - lo[2])
        head_dim = 64 if params_b < 1.0 else 128
        kv_raw = lo[4] + t * (hi[4] - lo[4])
        ffn_mult = lo[5] + t * (hi[5] - lo[5])

    hidden_size = _round_to_multiple(h_raw, head_dim)
    num_heads = max(2, hidden_size // head_dim)
    num_layers = max(4, int(round(l_raw)))

    # Pick a valid GQA kv_heads dividing num_heads
    target_kv = max(1, min(num_heads, int(round(kv_raw))))
    valid_kvs = [k for k in (1, 2, 4, 8, 16) if k <= num_heads and num_heads % k == 0]
    num_kv_heads = min(valid_kvs, key=lambda k: abs(k - target_kv)) if valid_kvs else num_heads

    intermediate_size = _round_to_multiple(hidden_size * ffn_mult, 128)
    vocab_size = 32000 if params_b < 0.5 else 128256
    tie_embeddings = params_b < 2.0

    label = f"{value:g}{unit.upper()}"
    return ModelArch(
        name=f"generic-{label.lower()}",
        source="heuristic",
        modality="llm",
        total_params=total_params,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_embeddings,
        is_swiglu=True,
        max_position_embeddings=8192,
        notes=[
            f"Estimated GQA SwiGLU Transformer architecture from raw parameter count ({label})."
        ],
    )


# ---------------------------------------------------------------------------
# 3. HuggingFace Hub / Local config.json Parser & Disk Cache
# ---------------------------------------------------------------------------


def get_cache_dir() -> Path:
    """Return local cache directory for fetched HuggingFace config.json files."""
    override = os.environ.get("VRAMFIT_CACHE_DIR")
    if override:
        return Path(override)
    return Path.home() / ".cache" / "vramfit" / "configs"


def _cache_path_for(repo_id: str) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "__", repo_id.strip())
    return get_cache_dir() / f"{safe_name}.json"


def _first_int(cfg: dict[str, Any], keys: tuple[str, ...], default: int) -> int:
    for k in keys:
        val = cfg.get(k)
        if isinstance(val, int) and val > 0:
            return val
    return default


def _estimate_vision_params(v: VisionConfig) -> int:
    patch_embed = v.num_channels * (v.patch_size**2) * v.hidden_size
    pos_embed = (v.num_patches() + 1) * v.hidden_size
    # Attention: Q, K, V, O = 4 * h^2
    attn = 4 * v.hidden_size * v.hidden_size
    # MLP: 3*h*ffn (SwiGLU) or 2*h*ffn (GELU)
    mlp_factor = 3 if v.is_swiglu else 2
    mlp = mlp_factor * v.hidden_size * v.intermediate_size
    norms = 4 * v.hidden_size
    return int(patch_embed + pos_embed + v.num_layers * (attn + mlp + norms))


def _parse_vision_dict(vcfg: dict[str, Any]) -> VisionConfig:
    hidden = _first_int(vcfg, ("hidden_size", "embed_dim", "d_model", "dim"), 1024)
    layers = _first_int(vcfg, ("num_hidden_layers", "depth", "num_layers", "n_layer"), 24)
    heads = _first_int(vcfg, ("num_attention_heads", "num_heads", "n_head"), max(1, hidden // 64))
    inter = _first_int(vcfg, ("intermediate_size", "mlp_dim", "ffn_dim"), hidden * 4)
    patch = _first_int(vcfg, ("patch_size",), 14)
    img_size = _first_int(vcfg, ("image_size",), 224)
    channels = _first_int(vcfg, ("num_channels", "in_chans", "in_channels"), 3)
    merge = _first_int(vcfg, ("spatial_merge_size", "downsample_ratio"), 1)
    hidden_act = str(vcfg.get("hidden_act", "")).lower()
    is_swiglu = hidden_act in {"silu", "swiglu"} and inter != hidden * 4
    vc = VisionConfig(
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        intermediate_size=inter,
        patch_size=patch,
        image_size=img_size,
        num_channels=channels,
        spatial_merge_size=merge,
        is_swiglu=is_swiglu,
    )
    vc.num_params = _estimate_vision_params(vc)
    return vc


def _is_swiglu_config(cfg: dict[str, Any]) -> bool:
    model_type = str(cfg.get("model_type", "")).lower()
    if any(
        k in model_type
        for k in (
            "gpt2",
            "gpt_neo",
            "opt",
            "bloom",
            "bert",
            "roberta",
            "vit",
            "clip",
            "siglip",
            "dinov2",
        )
    ):
        return False
    act = str(cfg.get("hidden_act") or cfg.get("activation_function") or "").lower()
    if act in {"silu", "swiglu", "gelu_pytorch_tanh"} and model_type not in {
        "gpt2",
        "vit",
        "clip_text_model",
    }:
        return True
    if any(
        k in model_type
        for k in (
            "llama",
            "qwen",
            "mistral",
            "mixtral",
            "gemma",
            "deepseek",
            "phi3",
            "internlm",
            "yi",
            "cohere",
            "olmo",
        )
    ):
        return True
    return "num_key_value_heads" in cfg


def _estimate_text_params(
    hidden: int,
    layers: int,
    heads: int,
    kv_heads: int,
    inter: int,
    vocab: int,
    tie_embeddings: bool,
    is_swiglu: bool,
    head_dim: int | None = None,
    num_experts: int = 1,
    num_experts_per_tok: int = 1,
    moe_inter: int | None = None,
    n_shared_experts: int = 0,
    first_k_dense: int = 0,
) -> tuple[int, int]:
    """Return (total_text_params, active_text_params)."""
    hd = head_dim or max(1, hidden // max(1, heads))
    q_dim = heads * hd
    kv_dim = kv_heads * hd

    attn_per_layer = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden
    mlp_factor = 3 if is_swiglu else 2
    dense_mlp = mlp_factor * hidden * inter
    norms = 2 * hidden

    if num_experts > 1:
        e_inter = moe_inter or inter
        expert_mlp = mlp_factor * hidden * e_inter
        shared_mlp = n_shared_experts * expert_mlp
        router = hidden * num_experts

        dense_layers = min(layers, max(0, first_k_dense))
        moe_layers = layers - dense_layers

        total_blocks = dense_layers * (attn_per_layer + dense_mlp + norms) + moe_layers * (
            attn_per_layer + num_experts * expert_mlp + shared_mlp + router + norms
        )
        active_blocks = dense_layers * (attn_per_layer + dense_mlp + norms) + moe_layers * (
            attn_per_layer + num_experts_per_tok * expert_mlp + shared_mlp + router + norms
        )
    else:
        total_blocks = layers * (attn_per_layer + dense_mlp + norms)
        active_blocks = total_blocks

    embed_params = vocab * hidden
    lm_head_params = 0 if tie_embeddings else vocab * hidden
    final_norm = hidden

    total = int(total_blocks + embed_params + lm_head_params + final_norm)
    active = int(active_blocks + embed_params + lm_head_params + final_norm)
    return total, active


def parse_hf_config(config: dict[str, Any], name: str, source: str = "hf-hub") -> ModelArch:
    """Convert a HuggingFace config.json dictionary into a ModelArch."""
    model_type = str(config.get("model_type", "")).lower()
    has_vision_sub = isinstance(config.get("vision_config"), dict)
    has_text_sub = isinstance(config.get("text_config"), dict)
    repo_id = name if "/" in name else None

    # Case A: Pure Vision model
    is_pure_vision = (
        not has_text_sub
        and not has_vision_sub
        and (
            model_type
            in {
                "vit",
                "deit",
                "beit",
                "dinov2",
                "siglip_vision_model",
                "clip_vision_model",
                "swin",
                "eva02",
                "convnext",
            }
            or ("patch_size" in config and "vocab_size" not in config)
        )
    )
    if is_pure_vision:
        vc = _parse_vision_dict(config)
        num_labels = _first_int(config, ("num_labels",), 1000)
        head_params = vc.hidden_size * num_labels
        total_params = vc.num_params + head_params
        return ModelArch(
            name=name,
            source=source,
            modality="vision",
            total_params=total_params,
            hidden_size=vc.hidden_size,
            num_layers=vc.num_layers,
            num_heads=vc.num_heads,
            num_kv_heads=vc.num_heads,
            intermediate_size=vc.intermediate_size,
            vocab_size=num_labels,
            tie_word_embeddings=False,
            is_swiglu=vc.is_swiglu,
            is_causal=False,
            max_position_embeddings=vc.num_patches() + 1,
            vision=vc,
            hf_repo_id=repo_id,
        )

    # Case B: Multimodal VLM or Text LLM
    vision_obj: VisionConfig | None = None
    if has_vision_sub:
        vision_obj = _parse_vision_dict(config["vision_config"])

    tcfg: dict[str, Any] = config["text_config"] if has_text_sub else config

    hidden = _first_int(tcfg, ("hidden_size", "n_embd", "d_model", "dim"), 0)
    layers = _first_int(tcfg, ("num_hidden_layers", "n_layer", "num_layers", "decoder_layers"), 0)
    if hidden == 0 or layers == 0:
        raise ValueError(
            f"Unsupported config.json for '{name}': missing hidden_size or num_hidden_layers."
        )

    heads = _first_int(
        tcfg,
        ("num_attention_heads", "n_head", "num_heads", "decoder_attention_heads"),
        max(1, hidden // 128),
    )
    kv_heads = _first_int(tcfg, ("num_key_value_heads", "num_kv_heads", "n_head_kv"), heads)
    head_dim_explicit = tcfg.get("head_dim") if isinstance(tcfg.get("head_dim"), int) else None
    inter = _first_int(
        tcfg, ("intermediate_size", "n_inner", "ffn_dim", "decoder_ffn_dim"), hidden * 4
    )
    vocab = _first_int(tcfg, ("vocab_size",), 32000)
    tie_emb = bool(tcfg.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
    max_pos = _first_int(tcfg, ("max_position_embeddings", "n_positions", "max_seq_len"), 4096)
    is_swiglu = _is_swiglu_config(tcfg)

    num_experts = _first_int(tcfg, ("num_local_experts", "n_routed_experts", "num_experts"), 1)
    experts_per_tok = _first_int(tcfg, ("num_experts_per_tok", "num_selected_experts"), 1)
    moe_inter_raw = tcfg.get("moe_intermediate_size")
    moe_inter = moe_inter_raw if isinstance(moe_inter_raw, int) and moe_inter_raw > 0 else None
    n_shared = tcfg.get("n_shared_experts", 0)
    n_shared = n_shared if isinstance(n_shared, int) and n_shared > 0 else 0
    first_k_dense = tcfg.get("first_k_dense_replace", 0)
    first_k_dense = first_k_dense if isinstance(first_k_dense, int) and first_k_dense > 0 else 0

    text_total, text_active = _estimate_text_params(
        hidden=hidden,
        layers=layers,
        heads=heads,
        kv_heads=kv_heads,
        inter=inter,
        vocab=vocab,
        tie_embeddings=tie_emb,
        is_swiglu=is_swiglu,
        head_dim=head_dim_explicit,
        num_experts=num_experts,
        num_experts_per_tok=experts_per_tok,
        moe_inter=moe_inter,
        n_shared_experts=n_shared,
        first_k_dense=first_k_dense,
    )

    proj_params = 0
    if vision_obj is not None:
        merged_v_dim = vision_obj.hidden_size * (vision_obj.spatial_merge_size**2)
        proj_params = merged_v_dim * hidden + hidden * hidden

    total_params = text_total + (vision_obj.num_params if vision_obj else 0) + proj_params
    active_params = text_active + (vision_obj.num_params if vision_obj else 0) + proj_params

    modality = "vlm" if vision_obj is not None else "llm"
    notes: list[str] = []
    if num_experts > 1:
        notes.append(
            f"MoE architecture detected: {num_experts} experts ({experts_per_tok} active/tok)."
        )

    is_causal = not (
        model_type in {"clip", "siglip", "bert", "roberta", "albert", "electra"}
        or (vision_obj is not None and max_pos <= 128)
    )

    return ModelArch(
        name=name,
        source=source,
        modality=modality,
        total_params=total_params,
        active_params=active_params if num_experts > 1 else None,
        hidden_size=hidden,
        num_layers=layers,
        num_heads=heads,
        num_kv_heads=kv_heads,
        intermediate_size=inter,
        vocab_size=vocab,
        tie_word_embeddings=tie_emb,
        is_swiglu=is_swiglu,
        is_causal=is_causal,
        is_moe=num_experts > 1,
        num_experts=num_experts,
        num_experts_per_tok=experts_per_tok,
        max_position_embeddings=max_pos,
        vision=vision_obj,
        hf_repo_id=repo_id,
        notes=notes,
    )


def _fetch_hf_config(repo_id: str, offline: bool = False) -> tuple[dict[str, Any], str]:
    """Fetch config.json from local cache or HuggingFace Hub (respecting HF_ENDPOINT)."""
    cache_file = _cache_path_for(repo_id)
    if cache_file.is_file():
        try:
            with cache_file.open("r", encoding="utf-8") as fh:
                return json.load(fh), "hf-cache"
        except (OSError, json.JSONDecodeError):
            pass

    if offline:
        raise RuntimeError(f"Model '{repo_id}' not found in local cache and --offline is set.")

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/{repo_id}/resolve/main/config.json"
    headers = {"User-Agent": "vramfit/0.1.0"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=HF_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
            data = json.loads(raw)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"HuggingFace Hub returned HTTP {exc.code} for '{repo_id}' ({url})."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Failed to fetch config.json for '{repo_id}' from {endpoint} (timeout {HF_TIMEOUT_SECONDS}s): {exc}"
        ) from exc

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass

    return data, "hf-hub"


def resolve_model(model_spec: str, offline: bool = False) -> ModelArch:
    """Resolve a model name, parameter count, local config path, or HF Hub repo ID.

    Resolution order:
      1. Local config.json path (file or directory containing config.json)
      2. Built-in presets & shorthand aliases
      3. Raw parameter count fallback (e.g. '7b', '1.5b', '350m')
      4. HuggingFace Hub config.json fetcher + local disk cache
         (falls back to built-in HF alias if network/auth fails on known models)
    """
    raw = model_spec.strip()
    if not raw:
        raise ValueError("Model identifier cannot be empty.")

    # 1. Local config.json file or directory
    local_path = Path(raw)
    if local_path.is_dir() and (local_path / "config.json").is_file():
        local_path = local_path / "config.json"
    if local_path.is_file() and local_path.suffix.lower() == ".json":
        with local_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return parse_hf_config(
            data, name=local_path.parent.name or local_path.stem, source="local-config"
        )

    key = raw.lower()

    # 2. Built-in presets & non-slash shorthand aliases
    if key in PRESETS:
        return PRESETS[key]
    if key in _SHORTHAND_ALIASES:
        return PRESETS[_SHORTHAND_ALIASES[key]]

    # 3. Raw parameter count heuristic (e.g. "7b", "350m", "1.5b")
    heuristic = resolve_from_param_count(raw)
    if heuristic is not None:
        return heuristic

    # 4. HuggingFace Hub config.json (must be valid 'owner/repo' format)
    if "/" in raw:
        parts = raw.split("/")
        if (
            len(parts) != 2
            or not parts[0]
            or not parts[1]
            or any(c.isspace() for c in raw)
            or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", raw)
        ):
            raise ValueError(
                f"Malformed HuggingFace repo ID '{model_spec}'. Expected 'owner/model' (e.g. 'Qwen/Qwen2.5-7B-Instruct')."
            )
        try:
            cfg, source = _fetch_hf_config(raw, offline=offline)
            return parse_hf_config(cfg, name=raw, source=source)
        except RuntimeError as exc:
            if key in _HF_FALLBACK_ALIASES:
                preset = PRESETS[_HF_FALLBACK_ALIASES[key]]
                return ModelArch(
                    name=raw,
                    source="preset",
                    modality=preset.modality,
                    total_params=preset.total_params,
                    active_params=preset.active_params,
                    hidden_size=preset.hidden_size,
                    num_layers=preset.num_layers,
                    num_heads=preset.num_heads,
                    num_kv_heads=preset.num_kv_heads,
                    intermediate_size=preset.intermediate_size,
                    vocab_size=preset.vocab_size,
                    tie_word_embeddings=preset.tie_word_embeddings,
                    is_swiglu=preset.is_swiglu,
                    is_causal=preset.is_causal,
                    is_moe=preset.is_moe,
                    num_experts=preset.num_experts,
                    num_experts_per_tok=preset.num_experts_per_tok,
                    max_position_embeddings=preset.max_position_embeddings,
                    vision=preset.vision,
                    hf_repo_id=raw,
                    notes=[*preset.notes, f"Used built-in preset fallback ({exc})."],
                )
            raise

    raise ValueError(
        f"Unknown model '{model_spec}'. Provide a built-in preset (see --list-presets), "
        f"a parameter count (e.g. '7b', '350m'), a local config.json path, or a HuggingFace repo ID ('org/model')."
    )
