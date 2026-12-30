"""Core analytical VRAM estimation engine for LLM, VLM, and Vision fine-tuning."""

from __future__ import annotations

import math

from vramfit.models import HardwareSpec, ModelArch, TrainConfig, VRAMBreakdown

BYTES_PER_GB = float(1024**3)  # Binary GiB (matches nvidia-smi MiB / 1024)


def _precision_bytes(precision: str) -> int:
    if precision == "fp32":
        return 4
    if precision in {"bf16", "fp16"}:
        return 2
    raise ValueError(f"Unsupported precision '{precision}'. Expected bf16, fp16, or fp32.")


def _effective_vision_dims(arch: ModelArch, config: TrainConfig) -> tuple[int, int, int]:
    """Return (image_size, patch_size, in_channels) after applying CLI overrides."""
    v = arch.vision
    if v is None:
        return (
            config.effective_image_size or 224,
            config.patch_size or 16,
            config.in_channels or 3,
        )
    img_size = config.effective_image_size or v.image_size
    patch_size = config.patch_size or v.patch_size
    in_ch = config.in_channels or v.num_channels
    return img_size, patch_size, in_ch


def _vision_param_delta(arch: ModelArch, config: TrainConfig) -> int:
    """Parameter count delta from custom --in-channels, --patch-size, or --image-size."""
    v = arch.vision
    if v is None:
        return 0
    img_size, patch_size, in_ch = _effective_vision_dims(arch, config)
    if img_size == v.image_size and patch_size == v.patch_size and in_ch == v.num_channels:
        return 0

    base_patch_p = v.num_channels * (v.patch_size**2) * v.hidden_size
    new_patch_p = in_ch * (patch_size**2) * v.hidden_size

    base_pos_p = (v.num_patches() + 1) * v.hidden_size
    new_pos_p = (v.num_patches(image_size=img_size, patch_size=patch_size) + 1) * v.hidden_size
    return int((new_patch_p - base_patch_p) + (new_pos_p - base_pos_p))


def compute_lora_params(arch: ModelArch, config: TrainConfig) -> int:
    """Compute exact trainable LoRA adapter parameter count from architecture dimensions."""
    rank = max(1, config.lora_rank)
    targets = config.lora_targets

    def _block_lora(
        h: int,
        kv_h: int,
        ffn: int,
        layers: int,
        is_swiglu: bool,
        num_experts: int = 1,
    ) -> int:
        # q_proj: (h -> h), k_proj: (h -> kv_h), v_proj: (h -> kv_h), o_proj: (h -> h)
        q_p = (h + h) * rank
        k_p = (h + kv_h) * rank
        v_p = (h + kv_h) * rank
        o_p = (h + h) * rank
        mlp_projs = 3 if is_swiglu else 2
        mlp_p = mlp_projs * (h + ffn) * rank * max(1, num_experts)

        if targets == "qv":
            per_layer = q_p + v_p
        elif targets == "qkv":
            per_layer = q_p + k_p + v_p
        elif targets == "all-linear":
            per_layer = q_p + k_p + v_p + o_p + mlp_p
        else:
            raise ValueError(
                f"Unsupported lora_targets '{targets}'. Expected qv, qkv, or all-linear."
            )
        return per_layer * layers

    if arch.modality == "vision":
        total = _block_lora(
            h=arch.hidden_size,
            kv_h=arch.kv_hidden_size,
            ffn=arch.intermediate_size,
            layers=arch.num_layers,
            is_swiglu=arch.is_swiglu,
        )
        # When expanding a Vision model beyond pretrained RGB channels (e.g. multispectral/hyperspectral),
        # the additional patch embedding channels must be trained alongside LoRA adapters.
        if (
            arch.vision is not None
            and config.in_channels
            and config.in_channels > arch.vision.num_channels
        ):
            _, patch_size, in_ch = _effective_vision_dims(arch, config)
            extra_ch = in_ch - arch.vision.num_channels
            total += extra_ch * (patch_size**2) * arch.vision.hidden_size
        return total

    total = _block_lora(
        h=arch.hidden_size,
        kv_h=arch.kv_hidden_size,
        ffn=arch.intermediate_size,
        layers=arch.num_layers,
        is_swiglu=arch.is_swiglu,
        num_experts=arch.num_experts,
    )

    if arch.modality == "vlm" and arch.vision is not None and not config.freeze_vision:
        v = arch.vision
        total += _block_lora(
            h=v.hidden_size,
            kv_h=v.hidden_size,
            ffn=v.intermediate_size,
            layers=v.num_layers,
            is_swiglu=v.is_swiglu,
        )

    return total


def _estimate_unquantized_params(
    arch: ModelArch, config: TrainConfig, eff_total_params: int
) -> int:
    """Parameters kept in bf16/fp16 even under 4-bit/8-bit bitsandbytes quantization."""
    img_size, patch_size, in_ch = _effective_vision_dims(arch, config)

    if arch.modality == "vision":
        v = arch.vision
        patch_p = (in_ch * (patch_size**2) * v.hidden_size) if v else 0
        pos_p = (
            ((v.num_patches(image_size=img_size, patch_size=patch_size) + 1) * v.hidden_size)
            if v
            else 0
        )
        head_p = arch.hidden_size * arch.vocab_size
        norms = (2 * arch.num_layers + 1) * arch.hidden_size
        return min(eff_total_params, int(patch_p + pos_p + head_p + norms))

    # Embeddings + untied lm_head + RMSNorm/LayerNorm weights remain in 16-bit
    embed_p = arch.vocab_size * arch.hidden_size
    lm_head_p = 0 if arch.tie_word_embeddings else (arch.vocab_size * arch.hidden_size)
    norms_p = (2 * arch.num_layers + 1) * arch.hidden_size
    vision_unquant = 0
    if arch.vision is not None:
        v = arch.vision
        vision_unquant = (
            in_ch * (patch_size**2) * v.hidden_size + (2 * v.num_layers + 1) * v.hidden_size
        )
    return min(eff_total_params, int(embed_p + lm_head_p + norms_p + vision_unquant))


def _estimate_weights_bytes(
    arch: ModelArch,
    config: TrainConfig,
    eff_total_params: int,
) -> tuple[float, str]:
    """Compute base model weights footprint in bytes."""
    qbits = config.effective_quant_bits
    if qbits == 4:
        unquant = _estimate_unquantized_params(arch, config, eff_total_params)
        quant = max(0, eff_total_params - unquant)
        # 4-bit NF4 + double quantization (~0.56 bytes/param) + bf16 embeddings/lm_head/norms
        total_bytes = quant * 0.56 + unquant * 2.0
        note = (
            f"4-bit NF4 quantization (~0.56 B/param for {quant / 1e9:.2f}B linear params; "
            f"{unquant / 1e9:.2f}B embed/lm_head/norm params kept in 16-bit)."
        )
        return total_bytes, note

    if qbits == 8:
        unquant = _estimate_unquantized_params(arch, config, eff_total_params)
        quant = max(0, eff_total_params - unquant)
        total_bytes = quant * 1.05 + unquant * 2.0
        note = "8-bit LLM.int8 quantization (~1.05 B/param for linear layers; embed/lm_head in 16-bit)."
        return total_bytes, note

    p_bytes = 4 if qbits == 32 else 2
    dtype_label = "fp32" if p_bytes == 4 else config.precision
    return float(eff_total_params * p_bytes), f"Base weights in {dtype_label} ({p_bytes} B/param)."


def _estimate_trainable_params(
    arch: ModelArch,
    config: TrainConfig,
    eff_total_params: int,
    vision_delta: int,
) -> int:
    if config.is_lora:
        return compute_lora_params(arch, config)
    if arch.modality == "vlm" and arch.vision is not None and config.freeze_vision:
        eff_vision = max(0, arch.vision.num_params + vision_delta)
        return max(1, eff_total_params - eff_vision)
    return eff_total_params


def _estimate_grad_and_opt_bytes(
    trainable_params: int,
    config: TrainConfig,
) -> tuple[float, float, str]:
    """Return (gradients_bytes, optimizer_states_bytes, note)."""
    p_bytes = _precision_bytes(config.precision)
    opt = config.optimizer

    # LoRA adapters are stored/updated in fp32 (no separate bf16+fp32 master copy needed)
    if config.is_lora:
        grad_bytes = float(trainable_params * 4)
        if opt == "adamw":
            opt_bytes = float(trainable_params * 8)  # fp32 m + v
            note = "LoRA adapters in fp32; AdamW states 8 B/trainable param."
        elif opt == "adamw_8bit":
            opt_bytes = float(trainable_params * 2.1)
            note = "LoRA adapters in fp32; 8-bit AdamW states (~2.1 B/trainable param)."
        elif opt == "paged_adamw_8bit":
            opt_bytes = float(trainable_params * 0.6)
            note = "LoRA adapters in fp32; paged 8-bit AdamW (overflows to CPU RAM)."
        elif opt == "sgd":
            opt_bytes = float(trainable_params * 4)  # momentum
            note = "LoRA adapters in fp32; SGD momentum 4 B/trainable param."
        elif opt == "adafactor":
            opt_bytes = float(trainable_params * 2.5)
            note = "LoRA adapters in fp32; Adafactor factored states (~2.5 B/trainable param)."
        else:
            raise ValueError(f"Unsupported optimizer '{opt}'.")
        return grad_bytes, opt_bytes, note

    # Full FT / Full DPO
    grad_bytes = float(trainable_params * p_bytes)
    mixed = p_bytes == 2
    if opt == "adamw":
        opt_bpp = 12.0 if mixed else 8.0
        note = (
            "Full-parameter AdamW in mixed precision (2B grads + 12B fp32 master/m/v states)."
            if mixed
            else "Full-parameter AdamW in fp32 (4B grads + 8B m/v states)."
        )
    elif opt == "adamw_8bit":
        opt_bpp = 2.1
        note = "8-bit AdamW optimizer states (~2.1 B/trainable param)."
    elif opt == "paged_adamw_8bit":
        opt_bpp = 0.6
        note = "Paged 8-bit AdamW (~0.6 B/trainable param GPU resident; spills to CPU RAM)."
    elif opt == "sgd":
        opt_bpp = 8.0 if mixed else 4.0
        note = "SGD with momentum."
    elif opt == "adafactor":
        opt_bpp = 4.0 if mixed else 2.5
        note = "Adafactor factored optimizer states."
    else:
        raise ValueError(f"Unsupported optimizer '{opt}'.")

    return grad_bytes, float(trainable_params * opt_bpp), note


def _transformer_layer_activation_bytes(
    batch_eff: int,
    seq_len: int,
    hidden: int,
    kv_hidden: int,
    num_heads: int,
    intermediate: int,
    act_bytes: int,
    is_swiglu: bool,
    flash_attn: bool,
    active_experts: int = 1,
) -> float:
    """Saved activations for a single Transformer block during training."""
    mlp_factor = 3 if is_swiglu else 2
    attn_linear = batch_eff * seq_len * act_bytes * (5 * hidden + 2 * kv_hidden)
    mlp_linear = (
        batch_eff
        * seq_len
        * act_bytes
        * (hidden + mlp_factor * intermediate * max(1, active_experts))
    )

    if flash_attn:
        # FlashAttention-2 / SDPA stores only log-sum-exp (LSE) per token/head in fp32
        attn_scores = 4.0 * batch_eff * seq_len * num_heads
    else:
        # Eager attention materializes (B, H, S, S) scores + softmax probs + dropout mask
        attn_scores = float(batch_eff * num_heads * seq_len * seq_len * (2 * act_bytes + 1))

    return float(attn_linear + mlp_linear + attn_scores)


def _estimate_logits_bytes(
    batch_eff: int,
    eff_seq_len: int,
    vocab_size: int,
    act_bytes: int,
    chunked_ce: bool,
) -> tuple[float, str]:
    """Estimate peak output logits + cross-entropy loss buffer in bytes."""
    total_tokens = batch_eff * eff_seq_len
    # Standard PyTorch CE: fp32 logits (4B) + bf16/fp16 cast/grad buffer (act_bytes)
    standard_bytes = float(total_tokens * vocab_size * (act_bytes + 4))

    if not chunked_ce:
        return (
            standard_bytes,
            f"Standard cross-entropy materializes full ({batch_eff}, {eff_seq_len}, {vocab_size}) FP32 logits.",
        )

    # Fused linear + chunked cross-entropy (e.g. Liger-Kernel):
    # Adaptive token chunk size keeps peak logits scratch tiny regardless of batch/seq_len.
    chunk_tokens = min(total_tokens, max(128, 1024 // max(1, vocab_size // 32000)))
    chunk_bytes = float(chunk_tokens * vocab_size * 4.0)
    # Guarantee fused kernel collapses logits spike meaningfully even on short sequences
    fused_bytes = min(chunk_bytes, standard_bytes * 0.14)
    return (
        fused_bytes,
        f"Chunked / fused cross-entropy (Liger-Kernel) enabled (chunk={chunk_tokens} tokens; collapses vocab logits spike by >85%).",
    )


def _estimate_activations_and_logits_bytes(
    arch: ModelArch,
    config: TrainConfig,
    eff_total_params: int,
) -> tuple[float, float, list[str]]:
    """Return (activations_bytes, logits_bytes, notes)."""
    notes: list[str] = []
    act_bytes = _precision_bytes(config.precision)
    batch_eff = config.batch_size * (2 if config.is_dpo else 1)
    img_size, patch_size, in_ch = _effective_vision_dims(arch, config)

    if config.is_dpo:
        notes.append(
            f"DPO doubles effective activation batch size ({config.batch_size} -> {batch_eff} for chosen+rejected)."
        )

    # Case 1: Pure Vision Transformer (ViT / Swin / DINOv2 / etc.)
    if arch.modality == "vision":
        v = arch.vision
        if v is not None:
            raw_patches = v.num_patches(image_size=img_size, patch_size=patch_size)
            # Hierarchical backbones (Swin) pool spatial resolution across stages
            effective_patches = (
                max(1, raw_patches // max(1, v.spatial_merge_size))
                if v.spatial_merge_size > 1
                else raw_patches
            )
            num_patches = effective_patches + 1
        else:
            num_patches = 197

        img_batch = batch_eff * max(1, config.images_per_sample)
        # Raw input image cube + patch-embed Conv2d backward saved tensor & im2col workspace
        raw_input_bytes = float(img_batch * in_ch * img_size * img_size * act_bytes)
        patch_embed_act_bytes = raw_input_bytes * (
            2.5 if (not config.is_lora or in_ch > 3) else 1.5
        )

        layer_act = _transformer_layer_activation_bytes(
            batch_eff=img_batch,
            seq_len=num_patches,
            hidden=arch.hidden_size,
            kv_hidden=arch.kv_hidden_size,
            num_heads=arch.num_heads,
            intermediate=arch.intermediate_size,
            act_bytes=act_bytes,
            is_swiglu=arch.is_swiglu,
            flash_attn=config.flash_attn,
        )
        lora_scale = 0.92 if config.is_lora else 1.0
        full_act = arch.num_layers * layer_act * lora_scale
        if config.grad_checkpointing:
            ckpt_boundary = arch.num_layers * img_batch * num_patches * arch.hidden_size * act_bytes
            backbone_act = min(full_act, ckpt_boundary + 1.5 * layer_act)
        else:
            backbone_act = full_act

        logits_bytes = float(batch_eff * arch.vocab_size * 4.0)
        notes.append(
            f"Vision input: {img_size}x{img_size}x{in_ch}ch (patch={patch_size}) -> {num_patches} tokens/image."
        )
        return backbone_act + patch_embed_act_bytes, logits_bytes, notes

    # Case 2: LLM or VLM
    vision_act_bytes = 0.0
    extra_visual_tokens = 0
    text_seq_len = config.seq_len

    if arch.modality == "vlm" and arch.vision is not None:
        v = arch.vision
        v_patches = v.num_patches(image_size=img_size, patch_size=patch_size) + 1
        v_batch = batch_eff * max(1, config.images_per_sample)
        raw_input_bytes = float(v_batch * in_ch * img_size * img_size * act_bytes)
        patch_embed_act_bytes = raw_input_bytes * (1.0 if config.freeze_vision else 2.5)

        v_layer = _transformer_layer_activation_bytes(
            batch_eff=v_batch,
            seq_len=v_patches,
            hidden=v.hidden_size,
            kv_hidden=v.hidden_size,
            num_heads=v.num_heads,
            intermediate=v.intermediate_size,
            act_bytes=act_bytes,
            is_swiglu=v.is_swiglu,
            flash_attn=config.flash_attn,
        )
        if config.freeze_vision:
            vision_act_bytes = 0.5 * v_layer + patch_embed_act_bytes
        elif config.grad_checkpointing:
            vision_act_bytes = (
                v.num_layers * v_batch * v_patches * v.hidden_size * act_bytes
                + 1.5 * v_layer
                + patch_embed_act_bytes
            )
        else:
            vision_act_bytes = v.num_layers * v_layer + patch_embed_act_bytes

        # Dual-encoder CLIP vs autoregressive VLM (Qwen2.5-VL, LLaVA, etc.)
        is_dual_encoder = arch.max_position_embeddings <= 128
        if is_dual_encoder:
            if text_seq_len > arch.max_position_embeddings:
                text_seq_len = arch.max_position_embeddings
                notes.append(
                    f"Dual-encoder text sequence capped at model max_position_embeddings={text_seq_len}."
                )
        else:
            extra_visual_tokens = max(1, config.images_per_sample) * v.visual_tokens_per_image(
                image_size=img_size,
                patch_size=patch_size,
            )
            notes.append(
                f"VLM input {img_size}x{img_size}x{in_ch}ch (patch={patch_size}) adds "
                f"{extra_visual_tokens} visual tokens ({config.images_per_sample} img) to LLM sequence "
                f"({'vision frozen' if config.freeze_vision else 'vision trainable'})."
            )

    eff_seq_len = text_seq_len + extra_visual_tokens

    layer_act = _transformer_layer_activation_bytes(
        batch_eff=batch_eff,
        seq_len=eff_seq_len,
        hidden=arch.hidden_size,
        kv_hidden=arch.kv_hidden_size,
        num_heads=arch.num_heads,
        intermediate=arch.intermediate_size,
        act_bytes=act_bytes,
        is_swiglu=arch.is_swiglu,
        flash_attn=config.flash_attn,
        active_experts=arch.num_experts_per_tok if arch.is_moe else 1,
    )

    lora_scale = (
        0.95
        if (config.is_lora and config.lora_targets == "all-linear")
        else (0.85 if config.is_lora else 1.0)
    )
    full_backbone_act = float(arch.num_layers) * layer_act * lora_scale
    if config.grad_checkpointing:
        ckpt_boundary = float(
            arch.num_layers * batch_eff * eff_seq_len * arch.hidden_size * act_bytes
        )
        backbone_act = min(full_backbone_act, ckpt_boundary + 1.5 * layer_act)
        notes.append(
            "Gradient checkpointing enabled (stores 1 boundary tensor/layer + recomputes 1 active layer)."
        )
    else:
        backbone_act = full_backbone_act

    # QLoRA dequantizes one layer's 4-bit weights into bf16 on the fly during forward/backward
    dequant_buffer = 0.0
    if config.effective_quant_bits == 4:
        unquant = _estimate_unquantized_params(arch, config, eff_total_params)
        params_per_layer = max(0, eff_total_params - unquant) / max(1, arch.num_layers)
        dequant_buffer = params_per_layer * 2.0

    # Output logits + cross-entropy peak
    if arch.modality == "vlm" and arch.max_position_embeddings <= 128:
        logits_bytes = float(batch_eff * batch_eff * 8)
    else:
        logits_bytes, logits_note = _estimate_logits_bytes(
            batch_eff=batch_eff,
            eff_seq_len=eff_seq_len,
            vocab_size=arch.vocab_size,
            act_bytes=act_bytes,
            chunked_ce=config.chunked_ce,
        )
        notes.append(logits_note)

    if config.flash_attn:
        notes.append("FlashAttention-2 / SDPA enabled (O(S) attention activation memory).")
    else:
        notes.append("Eager attention enabled (O(S^2) attention score matrices materialized).")

    total_act = backbone_act + vision_act_bytes + dequant_buffer
    return total_act, logits_bytes, notes


def estimate_vram(
    arch: ModelArch,
    config: TrainConfig,
    hardware: HardwareSpec,
) -> VRAMBreakdown:
    """Analytically compute peak GPU VRAM breakdown and fit status."""
    assumptions: list[str] = []

    # Account for custom vision channels / patch_size / image_size parameter delta
    vision_delta = _vision_param_delta(arch, config)
    eff_total_params = max(1, arch.total_params + vision_delta)
    if vision_delta != 0:
        sign = "+" if vision_delta > 0 else ""
        assumptions.append(
            f"Custom vision geometry adjusts patch/pos embeddings by {sign}{vision_delta / 1e6:.2f}M params."
        )

    # 1. Base model weights
    weights_bytes, weight_note = _estimate_weights_bytes(arch, config, eff_total_params)
    assumptions.append(weight_note)

    # 2. Reference model weights (Full DPO requires a frozen copy; LoRA/QLoRA DPO shares base model)
    ref_weights_bytes = 0.0
    if config.method == "dpo":
        ref_weights_bytes = weights_bytes
        assumptions.append("Full DPO allocates a frozen reference model copy (1x base weights).")
    elif config.method in {"dpo-lora", "dpo-qlora"}:
        assumptions.append(
            "LoRA/QLoRA DPO shares base model as reference via adapter disabling (0 extra ref weights)."
        )

    # 3. LoRA adapter weights
    trainable_params = _estimate_trainable_params(arch, config, eff_total_params, vision_delta)
    lora_bytes = float(trainable_params * 4) if config.is_lora else 0.0

    # 4. Gradients & Optimizer states
    grad_bytes, opt_bytes, opt_note = _estimate_grad_and_opt_bytes(trainable_params, config)
    assumptions.append(opt_note)

    # 5. CPU optimizer offload
    if config.offload_optimizer and opt_bytes > 0:
        opt_bytes = min(opt_bytes, 0.05 * BYTES_PER_GB)
        assumptions.append("Optimizer states offloaded to CPU RAM.")

    # 6. Multi-GPU ZeRO sharding
    n_gpu = max(1, config.num_gpus)
    zero = config.zero_stage
    if zero not in (0, 1, 2, 3):
        raise ValueError(f"Unsupported ZeRO stage {zero}. Expected 0, 1, 2, or 3.")

    zero3_gather_buffer = 0.0
    if n_gpu > 1 and zero > 0:
        if zero >= 1:
            opt_bytes /= n_gpu
        if zero >= 2:
            grad_bytes /= n_gpu
        if zero >= 3:
            weights_before = weights_bytes
            weights_bytes /= n_gpu
            if ref_weights_bytes > 0:
                ref_weights_bytes /= n_gpu
            # ZeRO-3 all-gathers ~1 layer at a time (bounded by sharding savings)
            layer_gather = weights_before / max(1, arch.num_layers)
            zero3_gather_buffer = min(layer_gather, (weights_before - weights_bytes) * 0.5)
        assumptions.append(f"DeepSpeed ZeRO-{zero} sharding across {n_gpu} GPUs.")
    elif n_gpu > 1:
        assumptions.append(f"DDP across {n_gpu} GPUs (model, grads, optimizer replicated per GPU).")

    # 7. Activations & Output Logits Peak
    act_bytes, logits_bytes, act_notes = _estimate_activations_and_logits_bytes(
        arch, config, eff_total_params
    )
    act_bytes += zero3_gather_buffer
    assumptions.extend(act_notes)

    # 8. CUDA context + cuBLAS/cuDNN workspace + PyTorch caching allocator fragmentation
    base_ctx_gb = 0.35 if eff_total_params < 500_000_000 else 0.75
    if hardware.backend == "mps":
        base_ctx_gb = 0.25 if eff_total_params < 500_000_000 else 0.50

    weights_gb = weights_bytes / BYTES_PER_GB
    ref_gb = ref_weights_bytes / BYTES_PER_GB
    lora_gb = lora_bytes / BYTES_PER_GB
    grad_gb = grad_bytes / BYTES_PER_GB
    opt_gb = opt_bytes / BYTES_PER_GB
    act_gb = act_bytes / BYTES_PER_GB
    logits_gb = logits_bytes / BYTES_PER_GB

    dynamic_gb = grad_gb + opt_gb + act_gb + logits_gb + lora_gb
    frag_gb = min(6.0, 0.065 * dynamic_gb)
    cuda_overhead_gb = base_ctx_gb + frag_gb

    per_gpu_gb = (
        weights_gb + ref_gb + lora_gb + grad_gb + opt_gb + act_gb + logits_gb + cuda_overhead_gb
    )
    total_gb = per_gpu_gb

    gpu_vram = hardware.total_vram_gb
    if not math.isfinite(gpu_vram) or gpu_vram <= 0:
        raise ValueError("GPU capacity must be a finite positive number of GB.")
    utilization_pct = (per_gpu_gb / gpu_vram) * 100.0
    if not math.isfinite(utilization_pct):
        raise ValueError("Estimated memory utilization exceeds the numeric range.")
    headroom_gb = gpu_vram - per_gpu_gb

    if per_gpu_gb > gpu_vram:
        fit_status = "OOM"
    elif utilization_pct >= 85.0 or headroom_gb < 1.0:
        fit_status = "TIGHT FIT"
    else:
        fit_status = "FITS COMFORTABLY"

    return VRAMBreakdown(
        model_weights_gb=round(weights_gb, 3),
        ref_model_weights_gb=round(ref_gb, 3),
        lora_adapters_gb=round(lora_gb, 3),
        gradients_gb=round(grad_gb, 3),
        optimizer_states_gb=round(opt_gb, 3),
        activations_gb=round(act_gb, 3),
        logits_gb=round(logits_gb, 3),
        cuda_overhead_gb=round(cuda_overhead_gb, 3),
        total_gb=round(total_gb, 3),
        per_gpu_gb=round(per_gpu_gb, 3),
        trainable_params=trainable_params,
        total_params=eff_total_params,
        gpu_vram_gb=round(gpu_vram, 2),
        utilization_pct=round(utilization_pct, 1),
        headroom_gb=round(headroom_gb, 3),
        fit_status=fit_status,
        assumptions=assumptions,
    )
