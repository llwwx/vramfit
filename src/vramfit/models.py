"""Core data models for vramfit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class VisionConfig:
    """Architecture specification for a Vision encoder or Vision-only Transformer."""

    hidden_size: int
    num_layers: int
    num_heads: int
    intermediate_size: int
    patch_size: int = 14
    image_size: int = 224
    num_channels: int = 3
    spatial_merge_size: int = 1
    num_params: int = 0
    is_swiglu: bool = False

    def num_patches(
        self,
        image_size: int | None = None,
        patch_size: int | None = None,
    ) -> int:
        res = image_size if image_size is not None else self.image_size
        ps = patch_size if patch_size is not None else self.patch_size
        side = max(1, res // max(1, ps))
        return side * side

    def visual_tokens_per_image(
        self,
        image_size: int | None = None,
        patch_size: int | None = None,
    ) -> int:
        patches = self.num_patches(image_size=image_size, patch_size=patch_size)
        merge = max(1, self.spatial_merge_size)
        return max(1, patches // (merge * merge))


@dataclass
class ModelArch:
    """Resolved model architecture used for analytical VRAM estimation."""

    name: str
    source: str  # "preset" | "heuristic" | "hf-hub" | "hf-cache" | "local-config"
    modality: str  # "llm" | "vlm" | "vision"
    total_params: int
    hidden_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    intermediate_size: int
    vocab_size: int = 32000
    tie_word_embeddings: bool = False
    is_swiglu: bool = True
    is_moe: bool = False
    num_experts: int = 1
    num_experts_per_tok: int = 1
    active_params: int | None = None
    max_position_embeddings: int = 4096
    vision: VisionConfig | None = None
    hf_repo_id: str | None = None
    is_causal: bool = True
    notes: list[str] = field(default_factory=list)

    @property
    def head_dim(self) -> int:
        return max(1, self.hidden_size // max(1, self.num_heads))

    @property
    def kv_hidden_size(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def effective_active_params(self) -> int:
        return self.active_params if self.active_params is not None else self.total_params

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    """Training / fine-tuning configuration."""

    method: str = "lora"  # "full" | "lora" | "qlora" | "dpo" | "dpo-lora" | "dpo-qlora"
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    optimizer: str = "adamw"  # "adamw" | "adamw_8bit" | "paged_adamw_8bit" | "sgd" | "adafactor"
    batch_size: int = 1
    seq_len: int = 2048
    grad_accum: int = 1
    grad_checkpointing: bool = False
    flash_attn: bool = True
    chunked_ce: bool = False  # Fused / chunked cross-entropy (e.g. Liger-Kernel)
    lora_rank: int = 16
    lora_targets: str = "all-linear"  # "qv" | "qkv" | "all-linear"
    zero_stage: int = 0  # 0 | 1 | 2 | 3
    num_gpus: int = 1
    quant_bits: int | None = None  # None (auto), 4, 8, 16, 32
    offload_optimizer: bool = False
    images_per_sample: int = 1
    image_size: int | None = None
    image_resolution: int | None = None  # Backward-compatible alias for image_size
    patch_size: int | None = None
    in_channels: int | None = None
    freeze_vision: bool = True

    @property
    def effective_batch_size(self) -> int:
        """Global training examples per optimizer step (preference pairs for DPO)."""
        return self.batch_size * self.grad_accum * self.num_gpus

    @property
    def effective_image_size(self) -> int | None:
        return self.image_size if self.image_size is not None else self.image_resolution

    @property
    def is_dpo(self) -> bool:
        return self.method in {"dpo", "dpo-lora", "dpo-qlora"}

    @property
    def is_lora(self) -> bool:
        return self.method in {"lora", "qlora", "dpo-lora", "dpo-qlora"}

    @property
    def is_qlora(self) -> bool:
        return self.method in {"qlora", "dpo-qlora"} or self.quant_bits == 4

    @property
    def effective_quant_bits(self) -> int:
        if self.quant_bits is not None:
            return self.quant_bits
        if self.method in {"qlora", "dpo-qlora"}:
            return 4
        if self.precision == "fp32":
            return 32
        return 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareSpec:
    """Target GPU hardware specification."""

    name: str
    total_vram_gb: float
    free_vram_gb: float | None = None
    num_gpus: int = 1
    backend: str = "unknown"  # "cuda" | "mps" | "rocm" | "manual" | "fallback"
    unified_memory: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VRAMBreakdown:
    """Detailed analytical breakdown of peak GPU VRAM (in GiB, labeled GB)."""

    model_weights_gb: float
    ref_model_weights_gb: float
    lora_adapters_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    logits_gb: float
    cuda_overhead_gb: float
    total_gb: float
    per_gpu_gb: float
    trainable_params: int
    total_params: int
    gpu_vram_gb: float
    utilization_pct: float
    headroom_gb: float
    fit_status: str  # "FITS COMFORTABLY" | "TIGHT FIT" | "OOM"
    assumptions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Suggestion:
    """Actionable OOM or tight-fit optimization prescription."""

    title: str
    cli_flag: str
    new_total_gb: float
    saved_gb: float
    fits: bool
    fit_status: str
    impact: str
    is_combo: bool = False
    combo_flags: list[str] = field(default_factory=list)
    suggested_config: TrainConfig | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.pop("suggested_config", None)
        return data
