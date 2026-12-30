"""Crisp ANSI terminal renderer (with NO_COLOR/ASCII fallback) and JSON output."""

from __future__ import annotations

import json
import os
import sys
from typing import TextIO

from vramfit import __version__
from vramfit.models import HardwareSpec, ModelArch, Suggestion, TrainConfig, VRAMBreakdown
from vramfit.planner import BatchPlan


def _enable_windows_ansi() -> None:
    """Enable VT100 escape processing on Windows consoles if available."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(
                handle, mode.value | 0x0004
            )  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def should_use_color(no_color_flag: bool = False, stream: TextIO | None = None) -> bool:
    if no_color_flag or os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    target = stream or sys.stdout
    try:
        is_tty = target.isatty()
    except Exception:
        is_tty = False
    if is_tty and sys.platform == "win32":
        _enable_windows_ansi()
    return is_tty


def supports_unicode(stream: TextIO | None = None) -> bool:
    target = stream or sys.stdout
    enc = (getattr(target, "encoding", None) or "").lower()
    return "utf" in enc


class Style:
    """Minimal zero-dependency ANSI helper."""

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self.wrap("1", text)

    def dim(self, text: str) -> str:
        return self.wrap("2", text)

    def green(self, text: str) -> str:
        return self.wrap("32", text)

    def yellow(self, text: str) -> str:
        return self.wrap("33", text)

    def red(self, text: str) -> str:
        return self.wrap("31", text)

    def cyan(self, text: str) -> str:
        return self.wrap("36", text)

    def blue(self, text: str) -> str:
        return self.wrap("34", text)

    def magenta(self, text: str) -> str:
        return self.wrap("35", text)

    def badge(self, bg_code: str, text: str) -> str:
        if not self.enabled:
            return f"[ {text} ]"
        return f"\033[1;{bg_code}m  {text}  \033[0m"


def format_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


def render_json(
    arch: ModelArch,
    config: TrainConfig,
    hardware: HardwareSpec,
    breakdown: VRAMBreakdown,
    suggestions: list[Suggestion],
    export_block: dict[str, str] | None = None,
    batch_plan: BatchPlan | None = None,
) -> str:
    payload: dict[str, object] = {
        "version": __version__,
        "model": arch.to_dict(),
        "config": config.to_dict(),
        "hardware": hardware.to_dict(),
        "breakdown": breakdown.to_dict(),
        "suggestions": [s.to_dict() for s in suggestions],
    }
    if batch_plan is not None:
        payload["batch_plan"] = batch_plan.to_dict()
    if export_block is not None:
        payload["export"] = export_block
    return json.dumps(payload, indent=2)


def _render_stacked_bar(
    segments: list[tuple[str, float, str]],
    gpu_vram_gb: float,
    total_gb: float,
    width: int,
    style: Style,
    use_unicode: bool,
) -> tuple[str, str]:
    """Render a stacked proportional VRAM bar with capacity marker."""
    fill_ch = "█" if use_unicode else "#"
    empty_ch = "░" if use_unicode else "."
    marker_ch = "│" if use_unicode else "|"

    scale_max = max(gpu_vram_gb, total_gb, 0.1)
    gpu_marker_pos = min(width, max(1, int(round((gpu_vram_gb / scale_max) * width))))

    cells: list[tuple[str, str]] = []
    used_cells = 0
    for _label, val_gb, color_code in segments:
        if val_gb <= 0:
            continue
        seg_w = int(round((val_gb / scale_max) * width))
        if seg_w == 0 and val_gb / scale_max >= 0.015:
            seg_w = 1
        seg_w = min(seg_w, width - used_cells)
        for _ in range(seg_w):
            cells.append((fill_ch, color_code))
        used_cells += seg_w

    while len(cells) < width:
        cells.append((empty_ch, "2"))

    out_chars: list[str] = []
    oom = total_gb > gpu_vram_gb
    for idx, (ch, code) in enumerate(cells):
        if oom and idx == gpu_marker_pos:
            out_chars.append(style.wrap("1;31", marker_ch))
        out_chars.append(style.wrap(code, ch))
    bar = f"[{''.join(out_chars)}]"

    legend_parts = []
    for label, val_gb, color_code in segments:
        if val_gb <= 0:
            continue
        swatch = style.wrap(color_code, fill_ch)
        legend_parts.append(f"{swatch} {label}")
    if oom:
        legend_parts.append(f"{style.wrap('1;31', marker_ch)} GPU Limit ({gpu_vram_gb:.1f} GB)")
    legend = "  ".join(legend_parts)
    return bar, legend


def render_report(
    arch: ModelArch,
    config: TrainConfig,
    hardware: HardwareSpec,
    breakdown: VRAMBreakdown,
    suggestions: list[Suggestion],
    *,
    use_color: bool = True,
    verbose: bool = False,
    stream: TextIO | None = None,
    batch_plan: BatchPlan | None = None,
) -> str:
    """Render a crisp, readable ANSI report for terminal output."""
    st = Style(use_color)
    uni = supports_unicode(stream)
    rule_ch = "─" if uni else "-"
    bar_ch = "█" if uni else "#"
    rule = st.dim(rule_ch * 72)

    lines: list[str] = []

    # Header
    title = st.bold(st.cyan(f"vramfit v{__version__}"))
    mod_tag = st.dim(f"[{arch.modality.upper()} | {arch.source}]")
    lines.append(f"{title}  {st.bold(arch.name)} {mod_tag}")
    lines.append(rule)

    # Model & Config Summary
    arch_desc = (
        f"{format_params(breakdown.total_params)} params"
        + (f" ({format_params(arch.effective_active_params)} active)" if arch.is_moe else "")
        + f"  |  L={arch.num_layers}, H={arch.hidden_size}, Heads={arch.num_heads}/{arch.num_kv_heads}"
    )

    vision_desc: str | None = None
    has_vision_override = any(
        x is not None for x in (config.effective_image_size, config.patch_size, config.in_channels)
    )
    if arch.vision is not None or has_vision_override:
        v = arch.vision
        res = config.effective_image_size or (v.image_size if v else 224)
        ps = config.patch_size or (v.patch_size if v else 16)
        ch = config.in_channels or (v.num_channels if v else 3)
        n_img = max(1, config.images_per_sample)
        if v is not None:
            if arch.modality == "vision":
                raw_p = v.num_patches(image_size=res, patch_size=ps)
                vis_tokens = (
                    max(1, raw_p // max(1, v.spatial_merge_size))
                    if v.spatial_merge_size > 1
                    else raw_p
                ) * n_img
            else:
                vis_tokens = n_img * v.visual_tokens_per_image(image_size=res, patch_size=ps)
        else:
            side = max(1, res // max(1, ps))
            vis_tokens = n_img * side * side
        mul = "×" if uni else "x"
        arrow = "→" if uni else "->"
        vision_desc = (
            f"{res}{mul}{res} {mul} {ch}ch "
            f"(patch={ps}, {n_img} img/sample {arrow} {vis_tokens:,} visual tokens)"
        )

    trainable_pct = (breakdown.trainable_params / max(1, breakdown.total_params)) * 100.0
    train_desc = (
        f"method={config.method}  precision={config.precision}  opt={config.optimizer}  "
        f"bs={config.batch_size}"
        + (f"x{config.grad_accum}" if config.grad_accum > 1 else "")
        + (f"  seq={config.seq_len}" if arch.modality != "vision" else "")
        + f"  ckpt={'on' if config.grad_checkpointing else 'off'}"
        + f"  fa2={'on' if config.flash_attn else 'off'}"
    )
    if arch.modality != "vision":
        train_desc += f"  ce={'chunked' if config.chunked_ce else 'std'}"
    if config.is_lora:
        train_desc += f"  lora=r{config.lora_rank}({config.lora_targets})"
    if config.num_gpus > 1 or config.zero_stage > 0:
        train_desc += f"  gpus={config.num_gpus}  zero={config.zero_stage}"

    gpu_desc = f"{hardware.name}  ({hardware.total_vram_gb:.2f} GB"
    if hardware.num_gpus > 1:
        gpu_desc += f" x {hardware.num_gpus}"
    if hardware.free_vram_gb is not None:
        gpu_desc += f", {hardware.free_vram_gb:.2f} GB currently free"
    gpu_desc += ")"

    lines.append(f"  {st.dim('Model:')}     {arch_desc}")
    if vision_desc is not None:
        lines.append(f"  {st.dim('Vision:')}    {vision_desc}")
    lines.append(
        f"  {st.dim('Trainable:')} {format_params(breakdown.trainable_params)} ({trainable_pct:.2f}%)"
    )
    lines.append(f"  {st.dim('Config:')}    {train_desc}")
    lines.append(f"  {st.dim('Hardware:')}  {gpu_desc}")
    if batch_plan is not None:
        if batch_plan.feasible:
            lines.append(
                f"  {st.dim('Batch plan:')} {config.batch_size} {'pairs' if config.is_dpo else 'samples'}/GPU x "
                f"{config.num_gpus} {'GPU' if config.num_gpus == 1 else 'GPUs'} x "
                f"{config.grad_accum} accumulation {'step' if config.grad_accum == 1 else 'steps'} "
                f"= {batch_plan.target_batch}"
            )
        else:
            lines.append(
                f"  {st.dim('Batch plan:')} Target {batch_plan.target_batch} infeasible. "
                "One sample per GPU already exceeds memory. No config exported."
            )
    lines.append("")

    # Fit Badge & Headline
    if breakdown.fit_status == "FITS COMFORTABLY":
        badge = st.badge("42;30", "FITS COMFORTABLY")
        delta_txt = st.green(f"{breakdown.headroom_gb:.2f} GB headroom")
    elif breakdown.fit_status == "TIGHT FIT":
        badge = st.badge("43;30", "TIGHT FIT")
        delta_txt = st.yellow(f"{breakdown.headroom_gb:.2f} GB headroom (fragmentation risk)")
    else:
        badge = st.badge("41;37", "OOM")
        delta_txt = st.red(f"+{abs(breakdown.headroom_gb):.2f} GB over limit")

    lines.append(
        f"  {badge}  {st.bold(f'{breakdown.per_gpu_gb:.2f} GB')} / "
        f"{breakdown.gpu_vram_gb:.2f} GB ({breakdown.utilization_pct:.1f}%)  —  {delta_txt}"
    )
    lines.append("")

    # Stacked Bar Chart (now shows Logits distinctly!)
    segments = [
        ("Weights", breakdown.model_weights_gb, "34"),
        ("Ref", breakdown.ref_model_weights_gb, "94"),
        ("LoRA", breakdown.lora_adapters_gb, "36"),
        ("Grads", breakdown.gradients_gb, "35"),
        ("Opt", breakdown.optimizer_states_gb, "33"),
        ("Activations", breakdown.activations_gb, "32"),
        ("Logits", breakdown.logits_gb, "91"),
        ("Overhead", breakdown.cuda_overhead_gb, "90"),
    ]
    bar_str, legend_str = _render_stacked_bar(
        segments=segments,
        gpu_vram_gb=breakdown.gpu_vram_gb,
        total_gb=breakdown.per_gpu_gb,
        width=56,
        style=st,
        use_unicode=uni,
    )
    lines.append(f"  {bar_str}")
    lines.append(f"  {legend_str}")
    lines.append("")

    # Breakdown Table
    header_row = f"{'Component':<22} {'VRAM (GB)':>10} {'Share':>8}   {'Distribution'}"
    lines.append(f"  {st.bold(header_row)}")
    lines.append(f"  {st.dim(rule_ch * 68)}")

    rows: list[tuple[str, float, str, bool]] = [
        ("Model Weights", breakdown.model_weights_gb, "34", True),
        ("Ref Model Weights", breakdown.ref_model_weights_gb, "94", False),
        ("LoRA Adapters", breakdown.lora_adapters_gb, "36", False),
        ("Gradients", breakdown.gradients_gb, "35", True),
        ("Optimizer States", breakdown.optimizer_states_gb, "33", True),
        ("Activations", breakdown.activations_gb, "32", True),
        ("Vocab Logits Peak", breakdown.logits_gb, "91", arch.modality != "vision"),
        ("CUDA / Alloc Overhead", breakdown.cuda_overhead_gb, "90", True),
    ]
    total_ref = max(breakdown.per_gpu_gb, 1e-6)
    mini_width = 22
    for label, val, color_code, always_show in rows:
        if not always_show and val <= 0.0:
            continue
        pct = (val / total_ref) * 100.0
        filled = int(round((val / total_ref) * mini_width))
        if filled == 0 and val > 0.01:
            filled = 1
        mini_bar = st.wrap(color_code, bar_ch * filled)
        lines.append(f"  {label:<22} {val:>9.2f}G {pct:>7.1f}%   {mini_bar}")

    lines.append(f"  {st.dim(rule_ch * 68)}")
    peak_row = f"{'Estimated Peak / GPU':<22} {breakdown.per_gpu_gb:>9.2f}G"
    lines.append(f"  {st.bold(peak_row)}  {st.dim(f'(of {breakdown.gpu_vram_gb:.2f} GB GPU)')}")

    # Hardware or Model Notes
    all_notes = [*hardware.notes, *arch.notes]
    if all_notes:
        lines.append("")
        for note in all_notes:
            lines.append(f"  {st.dim('Note:')} {note}")

    # Prescriptions / Suggestions
    if suggestions:
        lines.append("")
        header_txt = (
            "Prescriptions to Fit Your GPU"
            if breakdown.fit_status == "OOM"
            else "Recommendations for Safer Headroom"
        )
        lines.append(f"  {st.bold(st.yellow(header_txt))}")
        lines.append(f"  {st.dim(rule_ch * 68)}")
        single_idx = 0
        for sug in suggestions:
            if sug.fits:
                status_tag = (
                    st.green("[FITS]")
                    if sug.fit_status == "FITS COMFORTABLY"
                    else st.yellow("[TIGHT]")
                )
            else:
                status_tag = st.dim(f"[-{sug.saved_gb:.1f} GB]")
            if sug.is_combo:
                prefix = st.bold(st.cyan("*"))
            else:
                single_idx += 1
                prefix = st.bold(f"{single_idx}.")
            lines.append(
                f"  {prefix} {status_tag} {st.bold(sug.title)}  "
                f"-> {sug.new_total_gb:.2f} GB (saves {sug.saved_gb:.2f} GB)"
            )
            lines.append(f"       {st.cyan(sug.cli_flag)}")
            lines.append(f"       {st.dim(sug.impact)}")

    # Verbose Assumptions
    if verbose and breakdown.assumptions:
        lines.append("")
        lines.append(f"  {st.bold('Analytical Assumptions')}")
        lines.append(f"  {st.dim(rule_ch * 68)}")
        for a in breakdown.assumptions:
            lines.append(f"  - {st.dim(a)}")

    lines.append(rule)
    return "\n".join(lines)


def render_presets_table(presets: list[ModelArch], use_color: bool = True) -> str:
    st = Style(use_color)
    lines = [
        st.bold(st.cyan(f"vramfit v{__version__} — Built-in Model Presets ({len(presets)})")),
        "",
        st.bold(
            f"  {'Preset':<24} {'Modality':<8} {'Params':>8} {'Layers':>7} {'Hidden':>7} {'Heads/KV':>10}"
        ),
        "  " + "-" * 70,
    ]
    for m in presets:
        heads_kv = f"{m.num_heads}/{m.num_kv_heads}"
        lines.append(
            f"  {m.name:<24} {m.modality:<8} {format_params(m.total_params):>8} "
            f"{m.num_layers:>7} {m.hidden_size:>7} {heads_kv:>10}"
        )
    lines.append("")
    lines.append(
        st.dim(
            "  Tip: You can also pass raw parameter counts (e.g. '7b', '350m') or any HuggingFace repo ID ('org/model')."
        )
    )
    return "\n".join(lines)
