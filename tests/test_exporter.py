"""Unit tests for the training command & config exporter (`--export`)."""

from __future__ import annotations

import pytest

from vramfit.exporter import (
    SUPPORTED_FORMATS,
    export_command,
    render_export_block,
    resolve_hf_repo_id,
)
from vramfit.models import TrainConfig
from vramfit.resolver import resolve_model


def test_preset_hf_repo_id_resolution() -> None:
    assert resolve_hf_repo_id(resolve_model("qwen2.5-7b")) == "Qwen/Qwen2.5-7B-Instruct"
    assert resolve_hf_repo_id(resolve_model("qwen2.5-vl-7b")) == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert resolve_hf_repo_id(resolve_model("llama-3.1-8b")) == "meta-llama/Llama-3.1-8B-Instruct"
    assert resolve_hf_repo_id(resolve_model("vit-large")) == "google/vit-large-patch16-224"
    # Raw heuristic falls back to clear placeholder
    assert "<path/to/" in resolve_hf_repo_id(resolve_model("7b"))


def test_export_llamafactory_qlora_with_chunked_ce_and_zero() -> None:
    arch = resolve_model("qwen2.5-7b")
    cfg = TrainConfig(
        method="qlora",
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=2,
        grad_accum=4,
        seq_len=4096,
        grad_checkpointing=True,
        flash_attn=True,
        chunked_ce=True,
        lora_rank=32,
        lora_targets="all-linear",
        num_gpus=2,
        zero_stage=2,
    )
    out = export_command("llamafactory", arch, cfg)
    assert out["format"] == "llamafactory"
    assert out["model_repo_id"] == "Qwen/Qwen2.5-7B-Instruct"
    yaml_txt = out["content"]
    assert "model_name_or_path: Qwen/Qwen2.5-7B-Instruct" in yaml_txt
    assert "stage: sft" in yaml_txt
    assert "finetuning_type: lora" in yaml_txt
    assert "quantization_bit: 4" in yaml_txt
    assert "lora_rank: 32" in yaml_txt
    assert "lora_target: all" in yaml_txt
    assert "per_device_train_batch_size: 2" in yaml_txt
    assert "gradient_accumulation_steps: 4" in yaml_txt
    assert "cutoff_len: 4096" in yaml_txt
    assert "gradient_checkpointing: true" in yaml_txt
    assert "flash_attn: fa2" in yaml_txt
    assert "optim: adamw_bnb_8bit" in yaml_txt
    assert "enable_liger_kernel: true" in yaml_txt
    assert "deepspeed: examples/deepspeed/ds_z2_config.json" in yaml_txt


def test_export_trl_dpo_qlora_and_single_gpu() -> None:
    arch = resolve_model("qwen2.5-vl-7b")
    cfg = TrainConfig(
        method="dpo-qlora",
        precision="bf16",
        optimizer="paged_adamw_8bit",
        batch_size=1,
        grad_accum=8,
        seq_len=2048,
        grad_checkpointing=True,
        flash_attn=True,
        chunked_ce=True,
        lora_rank=16,
        lora_targets="qv",
    )
    out = export_command("trl", arch, cfg)
    cmd = out["content"]
    assert cmd.startswith("trl dpo")
    assert "--model_name_or_path Qwen/Qwen2.5-VL-7B-Instruct" in cmd
    assert "--load_in_4bit" in cmd
    assert "--use_peft" in cmd
    assert "--lora_r 16" in cmd
    assert "--lora_target_modules q_proj v_proj" in cmd
    assert "--gradient_checkpointing" in cmd
    assert "--use_liger_kernel" in cmd
    assert "--optim paged_adamw_8bit" in cmd


def test_export_torchtune_and_accelerate_all_formats() -> None:
    arch = resolve_model("llama-3.1-8b")
    cfg = TrainConfig(
        method="full",
        precision="bf16",
        optimizer="adamw_8bit",
        batch_size=2,
        seq_len=4096,
        grad_checkpointing=True,
        chunked_ce=True,
        num_gpus=4,
        zero_stage=3,
        offload_optimizer=True,
    )

    tt = export_command("torchtune", arch, cfg)["content"]
    assert "tune run --nproc_per_node 4 full_finetune_distributed" in tt
    assert "loss=torchtune.modules.loss.CEWithChunkedOutputLoss" in tt
    assert "enable_activation_checkpointing=True" in tt

    acc = export_command("accelerate", arch, cfg)["content"]
    assert "accelerate launch" in acc
    assert "--num_processes 4" in acc
    assert "--use_deepspeed" in acc
    assert "--zero_stage 3" in acc
    assert "--offload_optimizer_device cpu" in acc
    assert "--use_liger_kernel" in acc

    for fmt in SUPPORTED_FORMATS:
        exported = export_command(fmt, arch, cfg)
        assert render_export_block(exported, use_color=False, quiet=True) == exported["content"]
        titled = render_export_block(exported, use_color=False, quiet=False)
        assert "Export" in titled

    with pytest.raises(ValueError):
        export_command("unknown_framework", arch, cfg)
