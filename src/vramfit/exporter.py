"""Ready-to-run training command & config exporter (`--export`)."""

from __future__ import annotations

from typing import TextIO

from vramfit.models import ModelArch, TrainConfig
from vramfit.renderer import Style, supports_unicode

SUPPORTED_FORMATS = ("llamafactory", "trl", "torchtune", "accelerate")

_HF_OPTIM_MAP = {
    "adamw": "adamw_torch",
    "adamw_8bit": "adamw_bnb_8bit",
    "paged_adamw_8bit": "paged_adamw_8bit",
    "sgd": "sgd",
    "adafactor": "adafactor",
}


def resolve_hf_repo_id(arch: ModelArch) -> str:
    """Resolve the best HuggingFace model repo ID for exported training configs."""
    if arch.hf_repo_id:
        return arch.hf_repo_id
    if "/" in arch.name:
        return arch.name
    return f"<path/to/{arch.name}>"


def _export_llamafactory(arch: ModelArch, config: TrainConfig) -> tuple[str, str]:
    repo_id = resolve_hf_repo_id(arch)
    stage = "dpo" if config.is_dpo else "sft"
    ft_type = "lora" if config.is_lora else "full"
    qbits = config.effective_quant_bits

    lines: list[str] = [
        "# Save as train_config.yaml and run:",
        "#   llamafactory-cli train train_config.yaml",
        f"model_name_or_path: {repo_id}",
        f"stage: {stage}",
        "do_train: true",
        f"finetuning_type: {ft_type}",
    ]

    if config.is_lora:
        target_map = {
            "all-linear": "all",
            "qv": "q_proj,v_proj",
            "qkv": "q_proj,k_proj,v_proj",
        }
        lines.append(f"lora_rank: {config.lora_rank}")
        lines.append(f"lora_alpha: {config.lora_rank * 2}")
        lines.append(f"lora_target: {target_map[config.lora_targets]}")

    if qbits in (4, 8):
        lines.append(f"quantization_bit: {qbits}")
        lines.append("quantization_method: bitsandbytes")
        if qbits == 4:
            lines.append("double_quantization: true")

    if config.is_dpo:
        lines.append("pref_beta: 0.1")
        lines.append("pref_loss: sigmoid")

    if arch.modality == "vlm":
        lines.append(f"freeze_vision_tower: {'true' if config.freeze_vision else 'false'}")
        if config.effective_image_size:
            lines.append(
                f"image_max_pixels: {config.effective_image_size * config.effective_image_size}"
            )

    lines.extend(
        [
            "",
            "### Dataset & Sequence",
            "dataset: <your_dataset_name>",
            f"cutoff_len: {config.seq_len}",
            "",
            "### Training & Memory",
            f"per_device_train_batch_size: {config.batch_size}",
            f"gradient_accumulation_steps: {config.grad_accum}",
            f"optim: {_HF_OPTIM_MAP[config.optimizer]}",
            f"gradient_checkpointing: {'true' if config.grad_checkpointing else 'false'}",
            f"flash_attn: {'fa2' if config.flash_attn else 'disabled'}",
        ]
    )

    if config.chunked_ce:
        lines.append("enable_liger_kernel: true")

    if config.precision == "bf16":
        lines.append("bf16: true")
    elif config.precision == "fp16":
        lines.append("fp16: true")
    else:
        lines.append("pure_bf16: false")

    if config.num_gpus > 1:
        lines.append(
            f"# Launch with {config.num_gpus} data-parallel workers for an effective batch of {config.effective_batch_size}."
        )
    if config.zero_stage > 0:
        stage_num = config.zero_stage
        suffix = "_offload" if config.offload_optimizer else ""
        lines.append(f"deepspeed: examples/deepspeed/ds_z{stage_num}{suffix}_config.json")

    lines.extend(
        [
            "learning_rate: 2.0e-4" if config.is_lora else "learning_rate: 2.0e-5",
            "num_train_epochs: 3.0",
            "output_dir: ./outputs/vramfit-run",
        ]
    )

    if config.in_channels and config.in_channels != 3:
        lines.append(
            f"# Note: custom --in-channels {config.in_channels} requires adapting the vision patch_embed Conv2d layer."
        )

    return "LLaMA-Factory YAML (llamafactory-cli train train_config.yaml)", "\n".join(lines)


def _export_trl(arch: ModelArch, config: TrainConfig) -> tuple[str, str]:
    repo_id = resolve_hf_repo_id(arch)
    subcmd = "dpo" if config.is_dpo else "sft"
    qbits = config.effective_quant_bits

    if config.num_gpus > 1 or config.zero_stage > 0:
        launch = f"accelerate launch --num_processes {config.num_gpus}"
        if config.precision in {"bf16", "fp16"}:
            launch += f" --mixed_precision {config.precision}"
        if config.zero_stage > 0:
            launch += f" --use_deepspeed --zero_stage {config.zero_stage}"
            if config.offload_optimizer:
                launch += " --offload_optimizer_device cpu"
        cmd_prefix = f"{launch} -m trl.cli {subcmd}"
    else:
        cmd_prefix = f"trl {subcmd}"

    args: list[str] = [
        f"--model_name_or_path {repo_id}",
        "--dataset_name <your_dataset_name>",
        "--output_dir ./outputs/vramfit-trl",
        f"--per_device_train_batch_size {config.batch_size}",
        f"--gradient_accumulation_steps {config.grad_accum}",
        f"--max_length {config.seq_len}",
        f"--optim {_HF_OPTIM_MAP[config.optimizer]}",
    ]

    if config.precision == "bf16":
        args.append("--bf16")
    elif config.precision == "fp16":
        args.append("--fp16")

    if config.grad_checkpointing:
        args.append("--gradient_checkpointing")

    if config.flash_attn:
        args.append("--attn_implementation flash_attention_2")
    else:
        args.append("--attn_implementation eager")

    if config.chunked_ce:
        args.append("--use_liger_kernel")

    if config.is_lora:
        target_map = {
            "all-linear": "all-linear",
            "qv": "q_proj v_proj",
            "qkv": "q_proj k_proj v_proj",
        }
        args.append("--use_peft")
        args.append(f"--lora_r {config.lora_rank}")
        args.append(f"--lora_alpha {config.lora_rank * 2}")
        args.append(f"--lora_target_modules {target_map[config.lora_targets]}")

    if qbits == 4:
        args.append("--load_in_4bit")
        args.append("--bnb_4bit_quant_type nf4")
        args.append("--bnb_4bit_use_double_quant")
    elif qbits == 8:
        args.append("--load_in_8bit")

    formatted = f"{cmd_prefix} \\\n  " + " \\\n  ".join(args)
    return f"TRL CLI ({cmd_prefix})", formatted


def _export_torchtune(arch: ModelArch, config: TrainConfig) -> tuple[str, str]:
    repo_id = resolve_hf_repo_id(arch)
    dist = config.num_gpus > 1

    if config.is_dpo:
        recipe = "lora_dpo_distributed" if dist else "lora_dpo_single_device"
    elif config.is_lora:
        recipe = "lora_finetune_distributed" if dist else "lora_finetune_single_device"
    else:
        recipe = "full_finetune_distributed" if dist else "full_finetune_single_device"

    prefix = (
        f"tune run --nproc_per_node {config.num_gpus} {recipe}" if dist else f"tune run {recipe}"
    )

    # Derive a clean recipe config hint from preset/model name
    slug = arch.name.split("/")[-1].lower().replace(".", "_")
    cfg_hint = f"{slug}/{'qlora' if config.is_qlora else ('lora' if config.is_lora else 'full')}{'_distributed' if dist else '_single_device'}"

    overrides: list[str] = [
        f"--config {cfg_hint}",
        f"checkpointer.checkpoint_dir=./checkpoints/{slug}",
        f"dtype={config.precision}",
        f"batch_size={config.batch_size}",
        f"gradient_accumulation_steps={config.grad_accum}",
        f"tokenizer.max_seq_len={config.seq_len}",
        f"enable_activation_checkpointing={'True' if config.grad_checkpointing else 'False'}",
    ]

    if config.is_lora:
        overrides.append(f"model.lora_rank={config.lora_rank}")
        overrides.append(f"model.lora_alpha={config.lora_rank * 2}")
        if config.lora_targets == "all-linear":
            overrides.append("model.lora_attn_modules='[q_proj,k_proj,v_proj,output_proj]'")
            overrides.append("model.apply_lora_to_mlp=True")
        elif config.lora_targets == "qkv":
            overrides.append("model.lora_attn_modules='[q_proj,k_proj,v_proj]'")
            overrides.append("model.apply_lora_to_mlp=False")
        else:
            overrides.append("model.lora_attn_modules='[q_proj,v_proj]'")
            overrides.append("model.apply_lora_to_mlp=False")

    if config.effective_quant_bits == 4:
        overrides.append("model.quantize_base=True")

    if config.optimizer in {"adamw_8bit", "paged_adamw_8bit"}:
        overrides.append(
            "optimizer=bitsandbytes.optim.PagedAdamW8bit"
            if config.optimizer == "paged_adamw_8bit"
            else "optimizer=bitsandbytes.optim.AdamW8bit"
        )
    elif config.optimizer == "sgd":
        overrides.append("optimizer=torch.optim.SGD")
    else:
        overrides.append("optimizer=torch.optim.AdamW")

    if config.chunked_ce:
        overrides.append("loss=torchtune.modules.loss.CEWithChunkedOutputLoss")

    if config.offload_optimizer:
        overrides.append("optimizer_in_bwd=True")

    formatted = f"{prefix} \\\n  " + " \\\n  ".join(overrides)
    return f"TorchTune CLI ({recipe}, {repo_id})", formatted


def _export_accelerate(arch: ModelArch, config: TrainConfig) -> tuple[str, str]:
    repo_id = resolve_hf_repo_id(arch)
    qbits = config.effective_quant_bits

    launch_flags: list[str] = [
        f"--num_processes {config.num_gpus}",
        f"--mixed_precision {config.precision if config.precision != 'fp32' else 'no'}",
    ]
    if config.zero_stage > 0:
        launch_flags.append("--use_deepspeed")
        launch_flags.append(f"--zero_stage {config.zero_stage}")
        if config.offload_optimizer:
            launch_flags.append("--offload_optimizer_device cpu")

    script_flags: list[str] = [
        f"--model_name_or_path {repo_id}",
        f"--per_device_train_batch_size {config.batch_size}",
        f"--gradient_accumulation_steps {config.grad_accum}",
        f"--block_size {config.seq_len}",
        f"--optim {_HF_OPTIM_MAP[config.optimizer]}",
    ]
    if config.grad_checkpointing:
        script_flags.append("--gradient_checkpointing")
    if config.flash_attn:
        script_flags.append("--attn_implementation flash_attention_2")
    if config.chunked_ce:
        script_flags.append("--use_liger_kernel")
    if config.is_lora:
        script_flags.append(
            f"--use_peft --lora_r {config.lora_rank} --lora_target_modules {config.lora_targets}"
        )
    if qbits == 4:
        script_flags.append("--load_in_4bit")
    elif qbits == 8:
        script_flags.append("--load_in_8bit")
    if config.is_dpo:
        script_flags.append("--dpo_loss")
    if arch.modality == "vision" or (
        arch.modality == "vlm" and (config.effective_image_size or config.in_channels)
    ):
        if config.effective_image_size:
            script_flags.append(f"--image_size {config.effective_image_size}")
        if config.patch_size:
            script_flags.append(f"--patch_size {config.patch_size}")
        if config.in_channels:
            script_flags.append(f"--in_channels {config.in_channels}")

    cmd = (
        "accelerate launch \\\n  "
        + " \\\n  ".join(launch_flags)
        + " \\\n  train.py \\\n  "
        + " \\\n  ".join(script_flags)
    )
    return "HuggingFace Accelerate Launch Command", cmd


def export_command(
    fmt: str,
    arch: ModelArch,
    config: TrainConfig,
) -> dict[str, str]:
    """Generate a ready-to-run training config/command for the requested framework."""
    key = fmt.strip().lower()
    if key == "llamafactory":
        title, content = _export_llamafactory(arch, config)
    elif key == "trl":
        title, content = _export_trl(arch, config)
    elif key == "torchtune":
        title, content = _export_torchtune(arch, config)
    elif key == "accelerate":
        title, content = _export_accelerate(arch, config)
    else:
        raise ValueError(
            f"Unsupported export format '{fmt}'. Choose from: {', '.join(SUPPORTED_FORMATS)}."
        )
    return {
        "format": key,
        "title": title,
        "model_repo_id": resolve_hf_repo_id(arch),
        "content": content,
    }


def render_export_block(
    exported: dict[str, str],
    *,
    use_color: bool = True,
    quiet: bool = False,
    stream: TextIO | None = None,
) -> str:
    """Render exported command/YAML either as raw copyable text (--quiet) or titled block."""
    if quiet:
        return exported["content"]

    st = Style(use_color)
    uni = supports_unicode(stream)
    rule_ch = "─" if uni else "-"
    rule = st.dim(rule_ch * 72)

    lines = [
        "",
        f"{st.bold(st.cyan('Export'))}  {st.bold(exported['title'])}",
        rule,
        exported["content"],
        rule,
    ]
    return "\n".join(lines)
