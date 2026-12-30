"""Ergonomic CLI entrypoint for vramfit."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence

from vramfit import __version__
from vramfit.advisor import advise
from vramfit.estimator import estimate_vram
from vramfit.exporter import SUPPORTED_FORMATS, export_command, render_export_block
from vramfit.hardware import detect_hardware
from vramfit.matrix import compute_matrix, render_matrix, render_matrix_json
from vramfit.models import TrainConfig
from vramfit.planner import plan_batch, validate_batch_target
from vramfit.renderer import render_json, render_presets_table, render_report, should_use_color
from vramfit.resolver import list_presets, resolve_model

_QUANT_MAP = {
    "none": None,
    "4bit": 4,
    "8bit": 8,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vramfit",
        description=(
            "1-second, zero-download VRAM estimator, Hardware Fit Matrix, and OOM advisor for "
            "LLM, VLM, and Vision fine-tuning (Full FT, LoRA, QLoRA, DPO)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  vramfit                                                    # Instant Hardware Fit Matrix\n"
            "  vramfit matrix --vram 24 --category llm                    # Fit Matrix for a 24 GB GPU\n"
            "  vramfit qwen2.5-7b --method qlora --grad-checkpointing     # Detailed breakdown\n"
            "  vramfit qwen2.5-7b -m qlora --ckpt --vram 16 --target-batch 24 --offline\n"
            "  vramfit qwen2.5-7b --method lora -b 4 -s 4096 --chunked-ce # With Liger-Kernel CE\n"
            "  vramfit vit-large --image-size 512 --patch-size 16 --in-channels 100 -b 8\n"
            "  vramfit qwen2.5-7b -m qlora --ckpt --chunked-ce --export llamafactory\n"
            "  vramfit Qwen/Qwen2.5-7B-Instruct --vram 24 --json\n"
        ),
    )

    parser.add_argument(
        "model",
        nargs="?",
        help=(
            "'matrix' for the Hardware Fit Matrix board, OR a preset name (e.g. qwen2.5-7b, vit-large), "
            "raw param size (e.g. 7b, 350m), local config.json, or HuggingFace repo ID (org/model). "
            "Omit to run the instant Hardware Fit Matrix."
        ),
    )
    parser.add_argument("--version", action="version", version=f"vramfit {__version__}")

    # Discovery & Matrix options
    util_group = parser.add_argument_group("discovery & matrix mode")
    util_group.add_argument(
        "--category",
        default="all",
        choices=("all", "llm", "vlm", "vision"),
        help="Model category filter for `vramfit matrix` (default: all).",
    )
    util_group.add_argument(
        "--list-presets",
        action="store_true",
        help="List all built-in model presets and exit.",
    )
    util_group.add_argument(
        "--detect-gpu",
        action="store_true",
        help="Detect local GPU hardware and exit.",
    )

    # Training method & hyperparameters
    train_group = parser.add_argument_group("training configuration")
    train_group.add_argument(
        "-m",
        "--method",
        default="lora",
        choices=("full", "lora", "qlora", "dpo", "dpo-lora", "dpo-qlora"),
        help="Fine-tuning method (default: lora).",
    )
    train_group.add_argument(
        "-p",
        "--precision",
        default="bf16",
        choices=("bf16", "fp16", "fp32"),
        help="Compute/weight precision (default: bf16).",
    )
    train_group.add_argument(
        "-o",
        "--optimizer",
        default="adamw",
        choices=("adamw", "adamw_8bit", "paged_adamw_8bit", "sgd", "adafactor"),
        help="Optimizer (default: adamw).",
    )
    train_group.add_argument(
        "-b",
        "--batch-size",
        type=int,
        help="Per-GPU micro batch size (default: 1).",
    )
    train_group.add_argument(
        "-s",
        "--seq-len",
        type=int,
        default=2048,
        help="Sequence length in tokens for LLMs/VLMs (default: 2048).",
    )
    train_group.add_argument(
        "--grad-accum",
        type=int,
        help="Gradient accumulation steps (default: 1).",
    )
    train_group.add_argument(
        "--target-batch",
        type=int,
        metavar="N",
        help=(
            "Plan an exact global batch for one model. Choose the largest per-GPU batch "
            "that fits, including tight fits. Replaces --batch-size and --grad-accum."
        ),
    )
    train_group.add_argument(
        "-c",
        "--grad-checkpointing",
        "--ckpt",
        dest="grad_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient/activation checkpointing (default: off).",
    )
    train_group.add_argument(
        "--flash-attn",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use FlashAttention-2 / SDPA O(S) memory (default: on; pass --no-flash-attn for eager).",
    )
    train_group.add_argument(
        "--chunked-ce",
        "--liger-kernel",
        dest="chunked_ce",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable fused/chunked cross-entropy (Liger-Kernel) to collapse vocab logits spike by >85%%.",
    )
    train_group.add_argument(
        "-r",
        "--lora-rank",
        type=int,
        default=16,
        help="LoRA rank r (default: 16).",
    )
    train_group.add_argument(
        "--lora-targets",
        default="all-linear",
        choices=("qv", "qkv", "all-linear"),
        help="Target linear modules for LoRA (default: all-linear).",
    )
    train_group.add_argument(
        "--quant",
        default="none",
        choices=("none", "4bit", "8bit"),
        help="Optional explicit base weight quantization override (qlora automatically uses 4bit).",
    )
    train_group.add_argument(
        "--offload-optimizer",
        action="store_true",
        default=False,
        help="Offload optimizer states to CPU RAM.",
    )

    # Vision / VLM / Hyperspectral options
    vis_group = parser.add_argument_group("vision / VLM / remote-sensing options")
    vis_group.add_argument(
        "--images-per-sample",
        type=int,
        default=1,
        help="Number of images per sample for VLM/Vision models (default: 1).",
    )
    vis_group.add_argument(
        "--image-size",
        "--image-resolution",
        dest="image_size",
        type=int,
        default=None,
        help="Override input image resolution in pixels (e.g. 224, 448, 512, 1024).",
    )
    vis_group.add_argument(
        "--patch-size",
        type=int,
        default=None,
        help="Override Vision patch size in pixels (e.g. 14, 16).",
    )
    vis_group.add_argument(
        "--in-channels",
        type=int,
        default=None,
        help="Override input image channels (default: 3 RGB; e.g. 13 for Sentinel-2 or 100+ for hyperspectral).",
    )
    vis_group.add_argument(
        "--train-vision",
        action="store_true",
        default=False,
        help="Unfreeze and train vision encoder in VLM fine-tuning (default: frozen).",
    )

    # Hardware & multi-GPU
    hw_group = parser.add_argument_group("hardware & parallelism")
    hw_group.add_argument(
        "--vram",
        type=float,
        default=None,
        help="Manual GPU VRAM override in GB (skips auto-detection).",
    )
    hw_group.add_argument(
        "--gpus",
        type=int,
        default=None,
        help="Number of GPUs (default: 1, or auto-detected count when --zero > 0).",
    )
    hw_group.add_argument(
        "--zero",
        type=int,
        default=0,
        choices=(0, 1, 2, 3),
        help="DeepSpeed ZeRO sharding stage (default: 0).",
    )

    # Output & export
    out_group = parser.add_argument_group("output & export")
    out_group.add_argument(
        "--export",
        default=None,
        choices=SUPPORTED_FORMATS,
        help="Export a ready-to-run training command/config (llamafactory, trl, torchtune, accelerate).",
    )
    out_group.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=False,
        help="With --export, print only the raw copy-pasteable command/config without the VRAM report.",
    )
    out_group.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )
    out_group.add_argument(
        "--no-color",
        action="store_true",
        default=False,
        help="Disable ANSI color escape codes.",
    )
    out_group.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Do not query HuggingFace Hub over the network.",
    )
    out_group.add_argument(
        "--fail-on-oom",
        "--check",
        dest="fail_on_oom",
        action="store_true",
        default=False,
        help="Exit with code 1 when the estimated VRAM exceeds available GPU memory.",
    )
    out_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=False,
        help="Include detailed analytical modeling assumptions in terminal output.",
    )

    return parser


def _validate_common_args(args: argparse.Namespace) -> str | None:
    if args.vram is not None and (args.vram <= 0 or not math.isfinite(args.vram)):
        return "--vram must be a finite positive number of GB."
    if args.batch_size < 1:
        return "--batch-size must be >= 1."
    if args.seq_len < 1:
        return "--seq-len must be >= 1."
    if args.grad_accum < 1:
        return "--grad-accum must be >= 1."
    if args.lora_rank < 1:
        return "--lora-rank must be >= 1."
    if args.images_per_sample < 1:
        return "--images-per-sample must be >= 1."
    if args.image_size is not None and args.image_size < 14:
        return "--image-size must be >= 14."
    if args.patch_size is not None and args.patch_size < 1:
        return "--patch-size must be >= 1."
    if args.in_channels is not None and args.in_channels < 1:
        return "--in-channels must be >= 1."
    if args.gpus is not None and args.gpus < 1:
        return "--gpus must be >= 1."
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.target_batch is not None:
        if (
            args.list_presets
            or args.detect_gpu
            or not args.model
            or args.model.strip().lower() == "matrix"
        ):
            raise ValueError("--target-batch requires a single model.")
        if args.batch_size is not None or args.grad_accum is not None:
            raise ValueError("--target-batch cannot be combined with --batch-size or --grad-accum.")
    if args.batch_size is None:
        args.batch_size = 1
    if args.grad_accum is None:
        args.grad_accum = 1
    use_color = should_use_color(no_color_flag=args.no_color)

    if args.list_presets:
        presets = list_presets()
        if args.json_output:
            print(json.dumps([p.to_dict() for p in presets], indent=2))
        else:
            print(render_presets_table(presets, use_color=use_color))
        return 0

    if args.detect_gpu:
        try:
            hw = detect_hardware(vram_override_gb=args.vram, num_gpus_override=args.gpus)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json_output:
            print(json.dumps(hw.to_dict(), indent=2))
        else:
            print(f"GPU: {hw.name}")
            print(
                f"VRAM: {hw.total_vram_gb:.2f} GB"
                + (f" ({hw.free_vram_gb:.2f} GB free)" if hw.free_vram_gb is not None else "")
            )
            print(f"Count: {hw.num_gpus}  Backend: {hw.backend}")
            for note in hw.notes:
                print(f"Note: {note}")
        return 0

    err = _validate_common_args(args)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2

    # Matrix mode: triggered by `vramfit matrix` OR bare `vramfit` (no positional model)
    is_bare_invocation = args.model is None
    if is_bare_invocation or args.model.strip().lower() == "matrix":
        try:
            hw = detect_hardware(vram_override_gb=args.vram, num_gpus_override=args.gpus)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        num_gpus = args.gpus if args.gpus is not None else (hw.num_gpus if args.zero > 0 else 1)
        report = compute_matrix(
            hw,
            category=args.category,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            num_gpus=num_gpus,
            zero_stage=args.zero,
        )
        if args.json_output:
            print(render_matrix_json(report))
        else:
            print(render_matrix(report, use_color=use_color, show_hint=is_bare_invocation))
        return 0

    # Single-model detailed breakdown mode
    try:
        hw = detect_hardware(vram_override_gb=args.vram, num_gpus_override=args.gpus)
        num_gpus = args.gpus if args.gpus is not None else (hw.num_gpus if args.zero > 0 else 1)
        if args.target_batch is not None:
            validate_batch_target(args.target_batch, num_gpus)
        arch = resolve_model(args.model, offline=args.offline)
    except (RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    config = TrainConfig(
        method=args.method,
        precision=args.precision,
        optimizer=args.optimizer,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        grad_accum=args.grad_accum,
        grad_checkpointing=args.grad_checkpointing,
        flash_attn=args.flash_attn,
        chunked_ce=args.chunked_ce,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        zero_stage=args.zero,
        num_gpus=num_gpus,
        quant_bits=_QUANT_MAP[args.quant],
        offload_optimizer=args.offload_optimizer,
        images_per_sample=args.images_per_sample,
        image_size=args.image_size,
        patch_size=args.patch_size,
        in_channels=args.in_channels,
        freeze_vision=not args.train_vision,
    )

    batch_plan = None
    if args.target_batch is not None:
        batch_plan = plan_batch(arch, config, hw, args.target_batch)
        config, breakdown = batch_plan.config, batch_plan.breakdown
    else:
        breakdown = estimate_vram(arch, config, hw)
    infeasible = batch_plan is not None and not batch_plan.feasible
    if infeasible and args.export and args.quiet and not args.json_output:
        print("error: no batch fits the GPU budget. No config exported.", file=sys.stderr)
        return 1
    suggestions = advise(arch, config, hw, breakdown)
    exported = export_command(args.export, arch, config) if args.export and not infeasible else None

    if args.json_output:
        print(
            render_json(
                arch,
                config,
                hw,
                breakdown,
                suggestions,
                export_block=exported,
                batch_plan=batch_plan,
            )
        )
    elif args.quiet and exported is not None:
        print(render_export_block(exported, use_color=False, quiet=True))
    else:
        print(
            render_report(
                arch,
                config,
                hw,
                breakdown,
                suggestions,
                use_color=use_color,
                verbose=args.verbose,
                batch_plan=batch_plan,
            )
        )
        if exported is not None:
            print(render_export_block(exported, use_color=use_color, quiet=False))

    if infeasible or (args.fail_on_oom and breakdown.fit_status == "OOM"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
