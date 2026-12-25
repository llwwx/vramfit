"""Hardware Fit Matrix (`vramfit matrix`): instant multi-model fit board."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, TextIO

from vramfit import __version__
from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, ModelArch, TrainConfig, VRAMBreakdown
from vramfit.renderer import Style, format_params, supports_unicode
from vramfit.resolver import PRESETS

# Representative curated lineup across scales and modalities
MATRIX_MODELS: dict[str, list[str]] = {
    "llm": [
        "smollm2-135m",
        "qwen2.5-0.5b",
        "qwen2.5-1.5b",
        "qwen2.5-3b",
        "qwen2.5-7b",
        "llama-3.1-8b",
        "qwen2.5-14b",
        "qwen2.5-32b",
        "llama-3.3-70b",
        "qwen2.5-72b",
    ],
    "vlm": [
        "paligemma2-3b",
        "qwen2.5-vl-3b",
        "llava-1.5-7b",
        "qwen2.5-vl-7b",
        "internvl2.5-8b",
    ],
    "vision": [
        "vit-base",
        "swin-large",
        "vit-large",
        "clip-vit-l-14",
        "vit-huge",
    ],
}

_SEQ_BUCKETS: tuple[tuple[int, str], ...] = (
    (65536, "64k"),
    (32768, "32k"),
    (16384, "16k"),
    (8192, "8k"),
    (4096, "4k"),
    (2048, "2k"),
    (1024, "1k"),
    (512, "512"),
)


@dataclass
class MatrixCell:
    vram_gb: float
    fit_status: str  # "FITS COMFORTABLY" | "TIGHT FIT" | "OOM"
    applicable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MatrixRow:
    model: str
    modality: str
    group: str
    params: int
    params_label: str
    full_ft: MatrixCell
    lora: MatrixCell
    qlora: MatrixCell
    dpo_qlora: MatrixCell
    max_seq_exact: int | None
    max_seq_label: str
    max_seq_method: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "modality": self.modality,
            "group": self.group,
            "params": self.params,
            "params_label": self.params_label,
            "full_ft": self.full_ft.to_dict(),
            "lora": self.lora.to_dict(),
            "qlora": self.qlora.to_dict(),
            "dpo_qlora": self.dpo_qlora.to_dict(),
            "max_seq_exact": self.max_seq_exact,
            "max_seq_label": self.max_seq_label,
            "max_seq_method": self.max_seq_method,
        }


@dataclass
class MatrixReport:
    hardware: HardwareSpec
    category: str
    seq_len: int
    batch_size: int
    num_gpus: int
    zero_stage: int
    rows: list[MatrixRow]
    summary: dict[str, str | None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": __version__,
            "hardware": self.hardware.to_dict(),
            "settings": {
                "category": self.category,
                "seq_len": self.seq_len,
                "batch_size": self.batch_size,
                "num_gpus": self.num_gpus,
                "zero_stage": self.zero_stage,
            },
            "summary": self.summary,
            "rows": [r.to_dict() for r in self.rows],
        }


def _profile_configs(
    seq_len: int,
    batch_size: int,
    num_gpus: int,
    zero_stage: int,
) -> dict[str, TrainConfig]:
    effective_zero = zero_stage if num_gpus > 1 else 0
    return {
        "full_ft": TrainConfig(
            method="full",
            precision="bf16",
            optimizer="adamw",
            batch_size=batch_size,
            seq_len=seq_len,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=False,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        ),
        "lora": TrainConfig(
            method="lora",
            precision="bf16",
            optimizer="adamw_8bit",
            lora_rank=16,
            batch_size=batch_size,
            seq_len=seq_len,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=False,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        ),
        "qlora": TrainConfig(
            method="qlora",
            precision="bf16",
            optimizer="adamw_8bit",
            lora_rank=16,
            batch_size=batch_size,
            seq_len=seq_len,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=True,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        ),
        "dpo_qlora": TrainConfig(
            method="dpo-qlora",
            precision="bf16",
            optimizer="adamw_8bit",
            lora_rank=16,
            batch_size=batch_size,
            seq_len=seq_len,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=True,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        ),
    }


def _bucket_seq_label(seq_exact: int) -> str:
    for threshold, label in _SEQ_BUCKETS:
        if seq_exact >= threshold:
            return label
    return "—"


def find_max_safe_seq_len(
    arch: ModelArch,
    hardware: HardwareSpec,
    num_gpus: int = 1,
    zero_stage: int = 0,
    vram_safety_ratio: float = 0.90,
) -> tuple[int | None, str, str | None]:
    """Binary-search max safe context length (512..65536) within 90% VRAM at batch_size=1.

    Uses the best fitting standardized profile (QLoRA ceiling for LLMs/VLMs).
    Returns (max_seq_exact, clean_label, method_name).
    """
    if arch.modality == "vision":
        return None, "—", None

    budget_gb = hardware.total_vram_gb * vram_safety_ratio
    effective_zero = zero_stage if num_gpus > 1 else 0

    # Dual-encoder models (e.g. CLIP) have fixed short text context window
    if arch.modality == "vlm" and arch.max_position_embeddings <= 128:
        cfg = TrainConfig(
            method="qlora",
            precision="bf16",
            optimizer="adamw_8bit",
            batch_size=1,
            seq_len=arch.max_position_embeddings,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=True,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        )
        bd = estimate_vram(arch, cfg, hardware)
        if bd.per_gpu_gb <= budget_gb:
            return arch.max_position_embeddings, f"{arch.max_position_embeddings}", "qlora"
        return 0, "—", None

    # Use QLoRA (leanest standardized profile) to determine max safe context length achievable on this GPU
    def _fits_at(seq: int) -> bool:
        cfg = TrainConfig(
            method="qlora",
            precision="bf16",
            optimizer="adamw_8bit",
            lora_rank=16,
            batch_size=1,
            seq_len=seq,
            grad_checkpointing=True,
            flash_attn=True,
            chunked_ce=True,
            num_gpus=num_gpus,
            zero_stage=effective_zero,
        )
        return estimate_vram(arch, cfg, hardware).per_gpu_gb <= budget_gb

    lo, hi = 512, 65536
    if not _fits_at(lo):
        return 0, "—", None
    if _fits_at(hi):
        return hi, "64k", "qlora"

    best = lo
    while lo <= hi:
        mid = (lo + hi) // 2
        if _fits_at(mid):
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return best, _bucket_seq_label(best), "qlora"


def _cell_from_breakdown(bd: VRAMBreakdown) -> MatrixCell:
    return MatrixCell(
        vram_gb=round(bd.per_gpu_gb, 2),
        fit_status=bd.fit_status,
        applicable=True,
    )


def _short_param_tier(model_name: str, params: int) -> str:
    # Prefer canonical size label embedded in preset name (e.g. qwen2.5-0.5b -> 0.5B, qwen2.5-14b -> 14B)
    for token in reversed(model_name.lower().split("-")):
        if token.endswith(("b", "m")) and token[:-1].replace(".", "", 1).isdigit():
            return f"{token[:-1]}{token[-1].upper()}"
    if params >= 1_000_000_000:
        b = params / 1e9
        if b >= 10:
            return f"{round(b):.0f}B"
        if abs(b - round(b)) < 0.25:
            return f"{round(b):.0f}B"
        return f"{b:.1f}B"
    return f"{round(params / 1e6):.0f}M"


def compute_matrix(
    hardware: HardwareSpec,
    *,
    category: str = "all",
    seq_len: int = 2048,
    batch_size: int = 1,
    num_gpus: int = 1,
    zero_stage: int = 0,
) -> MatrixReport:
    """Compute the full hardware fit matrix for the selected model category."""
    if category not in {"all", "llm", "vlm", "vision"}:
        raise ValueError(
            f"Unsupported matrix category '{category}'. Expected all, llm, vlm, or vision."
        )

    selected_items: list[tuple[str, str]] = []
    if category == "all":
        for cat in ("llm", "vlm", "vision"):
            selected_items.extend((cat, k) for k in MATRIX_MODELS[cat])
    else:
        selected_items.extend((category, k) for k in MATRIX_MODELS[category])

    profiles = _profile_configs(
        seq_len=seq_len,
        batch_size=batch_size,
        num_gpus=num_gpus,
        zero_stage=zero_stage,
    )

    rows: list[MatrixRow] = []
    for group_name, key in selected_items:
        arch = PRESETS[key]
        full_cell = _cell_from_breakdown(estimate_vram(arch, profiles["full_ft"], hardware))
        lora_cell = _cell_from_breakdown(estimate_vram(arch, profiles["lora"], hardware))
        qlora_cell = _cell_from_breakdown(estimate_vram(arch, profiles["qlora"], hardware))

        # Non-causal models (pure Vision backbones and dual-encoder CLIP) do not run token-level DPO
        if not arch.is_causal or arch.modality == "vision":
            dpo_cell = MatrixCell(vram_gb=0.0, fit_status="N/A", applicable=False)
        else:
            dpo_cell = _cell_from_breakdown(estimate_vram(arch, profiles["dpo_qlora"], hardware))

        max_seq_exact, max_seq_label, max_seq_method = find_max_safe_seq_len(
            arch,
            hardware,
            num_gpus=num_gpus,
            zero_stage=zero_stage,
        )

        rows.append(
            MatrixRow(
                model=arch.name,
                modality=arch.modality,
                group=group_name,
                params=arch.total_params,
                params_label=format_params(arch.total_params),
                full_ft=full_cell,
                lora=lora_cell,
                qlora=qlora_cell,
                dpo_qlora=dpo_cell,
                max_seq_exact=max_seq_exact,
                max_seq_label=max_seq_label,
                max_seq_method=max_seq_method,
            )
        )

    # Compute largest fitting model summary (prefer LLM rows when present, otherwise all rows)
    summary_rows = [r for r in rows if r.modality == "llm"] or rows

    def _largest_fit(attr: str) -> str | None:
        fitting = [
            r
            for r in summary_rows
            if getattr(r, attr).applicable and getattr(r, attr).fit_status != "OOM"
        ]
        if not fitting:
            return None
        top = max(fitting, key=lambda r: r.params)
        return _short_param_tier(top.model, top.params)

    summary = {
        "full_ft": _largest_fit("full_ft"),
        "lora": _largest_fit("lora"),
        "qlora": _largest_fit("qlora"),
        "dpo_qlora": _largest_fit("dpo_qlora"),
    }

    return MatrixReport(
        hardware=hardware,
        category=category,
        seq_len=seq_len,
        batch_size=batch_size,
        num_gpus=num_gpus,
        zero_stage=zero_stage if num_gpus > 1 else 0,
        rows=rows,
        summary=summary,
    )


def _format_cell(cell: MatrixCell, width: int, style: Style, uni: bool) -> str:
    if not cell.applicable:
        txt = ("—" if uni else "-").rjust(width)
        return style.dim(txt)

    if cell.fit_status == "FITS COMFORTABLY":
        sym = "✓" if uni else "+"
        raw = f"{sym} {cell.vram_gb:.1f}G".rjust(width)
        return style.green(raw)
    if cell.fit_status == "TIGHT FIT":
        sym = "~"
        raw = f"{sym} {cell.vram_gb:.1f}G".rjust(width)
        return style.yellow(raw)

    sym = "✗" if uni else "x"
    raw = f"{sym} {cell.vram_gb:.1f}G".rjust(width)
    return style.wrap("2;31", raw)


def render_matrix_json(report: MatrixReport) -> str:
    return json.dumps(report.to_dict(), indent=2)


def render_matrix(
    report: MatrixReport,
    *,
    use_color: bool = True,
    show_hint: bool = False,
    stream: TextIO | None = None,
) -> str:
    """Render the aligned terminal Hardware Fit Matrix board."""
    st = Style(use_color)
    uni = supports_unicode(stream)
    rule_ch = "─" if uni else "-"
    rule = st.dim(rule_ch * 86)

    hw = report.hardware
    gpu_title = f"{hw.name} ({hw.total_vram_gb:.1f} GB"
    if report.num_gpus > 1:
        gpu_title += f" x {report.num_gpus}, ZeRO-{report.zero_stage}"
    gpu_title += ")"

    lines: list[str] = [
        f"{st.bold(st.cyan(f'vramfit v{__version__}'))}  {st.bold('Hardware Fit Matrix')}  {st.dim('|')}  {st.bold(gpu_title)}",
        rule,
        st.dim(
            f"  Profiles (bs={report.batch_size}, seq={report.seq_len}, ckpt=on, fa2=on): "
            "Full FT (bf16/adamw) | LoRA (r16/8bit) | QLoRA (nf4+chunked-ce) | DPO (dpo-qlora)"
        ),
        "",
    ]

    col_w = 11
    header = (
        f"  {'Model':<18} {'Params':>6}  "
        f"{'Full FT':>{col_w}}  {'LoRA':>{col_w}}  {'QLoRA':>{col_w}}  {'DPO(QLoRA)':>{col_w}}  {'Max Seq':>7}"
    )
    lines.append(st.bold(header))
    lines.append("  " + st.dim(rule_ch * 82))

    cat_labels = {
        "llm": "LLMs",
        "vlm": "Vision-Language Models (VLMs)",
        "vision": "Vision & Multimodal Backbones",
    }
    last_group: str | None = None
    multi_group = report.category == "all"

    for row in report.rows:
        if multi_group and row.group != last_group:
            if last_group is not None:
                lines.append("")
            lines.append(f"  {st.bold(st.cyan(cat_labels.get(row.group, row.group.upper())))}")
            last_group = row.group

        c_full = _format_cell(row.full_ft, col_w, st, uni)
        c_lora = _format_cell(row.lora, col_w, st, uni)
        c_qlora = _format_cell(row.qlora, col_w, st, uni)
        c_dpo = _format_cell(row.dpo_qlora, col_w, st, uni)

        seq_txt = (row.max_seq_label if uni else row.max_seq_label.replace("—", "-")).rjust(7)
        if row.max_seq_exact and row.max_seq_exact > 0:
            c_seq = st.cyan(seq_txt)
        else:
            c_seq = st.dim(seq_txt)

        lines.append(
            f"  {row.model:<18} {st.dim(f'{row.params_label:>6}')}  "
            f"{c_full}  {c_lora}  {c_qlora}  {c_dpo}  {c_seq}"
        )

    lines.append("  " + st.dim(rule_ch * 82))

    # Legend
    ok_sym = "✓" if uni else "+"
    oom_sym = "✗" if uni else "x"
    lines.append(
        f"  {st.green(f'{ok_sym} Fits')}   {st.yellow('~ Tight (>=85% or <1G headroom)')}   "
        f"{st.wrap('2;31', f'{oom_sym} OOM')}   {st.dim('Max Seq: batch=1 within 90% VRAM (QLoRA)')}"
    )
    lines.append("")

    # Summary Footer
    s = report.summary
    parts = [
        f"Full FT up to {st.bold(s['full_ft'] or 'none')}",
        f"LoRA up to {st.bold(s['lora'] or 'none')}",
        f"QLoRA up to {st.bold(s['qlora'] or 'none')}",
    ]
    if s.get("dpo_qlora") is not None:
        parts.append(f"DPO up to {st.bold(s['dpo_qlora'])}")
    summary_line = f"  On your {st.bold(hw.name)} ({hw.total_vram_gb:.1f} GB): " + " | ".join(parts)
    lines.append(summary_line)

    if show_hint:
        lines.append(
            f"  {st.dim('Tip:')} Run {st.cyan('vramfit <model> [options]')} for detailed breakdown, "
            f"or {st.cyan('vramfit <model> --export llamafactory')} for ready-to-run configs."
        )

    lines.append(rule)
    return "\n".join(lines)
