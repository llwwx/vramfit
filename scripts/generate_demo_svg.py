"""Deterministic SVG terminal demo generator for assets/terminal-demo.svg.

Executes real vramfit matrix + single-model estimation/advisor logic, converts
ANSI SGR escape sequences into crisp SVG <tspan> elements on a dark terminal
window card, and validates XML integrity with xml.etree.ElementTree.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

from vramfit.advisor import advise
from vramfit.estimator import estimate_vram
from vramfit.hardware import detect_hardware
from vramfit.matrix import compute_matrix, render_matrix
from vramfit.models import TrainConfig
from vramfit.planner import plan_batch
from vramfit.renderer import render_report
from vramfit.resolver import resolve_model

_ANSI_RE = re.compile(r"\033\[([0-9;]*)m")

# ANSI foreground colors tuned for the dark memory report
_FG_PALETTE: dict[str, str] = {
    "30": "#16242e",
    "31": "#ffac82",
    "32": "#8eeab4",
    "33": "#e7c966",
    "34": "#7bd6fa",
    "35": "#c2b8ff",
    "36": "#73e6d1",
    "37": "#eaf4f0",
    "90": "#acc1cb",
    "91": "#ffb495",
    "92": "#a8ef9d",
    "93": "#f6cd77",
    "94": "#85caff",
    "95": "#d2a8ff",
    "96": "#56d4dd",
    "97": "#ffffff",
}

_BG_PALETTE: dict[str, str] = {
    "41": "#9f3327",
    "42": "#0a6047",
    "43": "#84541e",
}


class _Utf8Buffer(io.StringIO):
    encoding = "utf-8"


def _parse_ansi_line(line: str) -> list[tuple[str, dict[str, str]]]:
    """Split a line with ANSI SGR codes into (text, style_dict) spans."""
    spans: list[tuple[str, dict[str, str]]] = []
    cur: dict[str, str] = {"fg": "#eaf4f0", "bg": "", "bold": "", "dim": ""}
    pos = 0
    for match in _ANSI_RE.finditer(line):
        if match.start() > pos:
            spans.append((line[pos : match.start()], dict(cur)))
        codes = [c for c in match.group(1).split(";") if c] or ["0"]
        for code in codes:
            if code == "0":
                cur = {"fg": "#eaf4f0", "bg": "", "bold": "", "dim": ""}
            elif code == "1":
                cur["bold"] = "bold"
            elif code == "2":
                cur["dim"] = "1"
            elif code in _FG_PALETTE:
                cur["fg"] = _FG_PALETTE[code]
            elif code in _BG_PALETTE:
                cur["bg"] = _BG_PALETTE[code]
        pos = match.end()
    if pos < len(line):
        spans.append((line[pos:], dict(cur)))
    return spans


def _build_demo_lines() -> list[str]:
    hw = detect_hardware(vram_override_gb=16.0)
    utf8_stream = _Utf8Buffer()

    # Part 1: Hardware Fit Matrix (all categories on 16 GB GPU)
    matrix_report = compute_matrix(hw, category="all", seq_len=2048, batch_size=1)
    matrix_out = render_matrix(matrix_report, use_color=True, show_hint=False, stream=utf8_stream)

    # Part 2: Single-model OOM + Advisor Prescription
    arch = resolve_model("qwen2.5-7b", offline=True)
    cfg = TrainConfig(
        method="lora",
        precision="bf16",
        optimizer="adamw",
        batch_size=2,
        seq_len=4096,
        grad_checkpointing=False,
        flash_attn=True,
        chunked_ce=False,
    )
    bd = estimate_vram(arch, cfg, hw)
    sugs = advise(arch, cfg, hw, bd)
    report_out = render_report(
        arch,
        cfg,
        hw,
        bd,
        sugs,
        use_color=True,
        verbose=False,
        stream=utf8_stream,
    )

    plan = plan_batch(
        arch, TrainConfig(method="qlora", grad_checkpointing=True), hw, target_batch=24
    )
    plan_out = render_report(
        arch,
        plan.config,
        hw,
        plan.breakdown,
        advise(arch, plan.config, hw, plan.breakdown),
        use_color=True,
        stream=utf8_stream,
        batch_plan=plan,
    )
    lines: list[str] = [
        "\033[1;32m$\033[0m \033[1;97mvramfit matrix --vram 16\033[0m",
        *matrix_out.splitlines(),
        "",
        "\033[1;32m$\033[0m \033[1;97mvramfit qwen2.5-7b --method lora -b 2 -s 4096 --vram 16\033[0m",
        *report_out.splitlines(),
        "",
        "\033[1;32m$\033[0m \033[1;97mvramfit qwen2.5-7b -m qlora --ckpt --vram 16 --target-batch 24 --offline\033[0m",
        *plan_out.splitlines(),
    ]
    return lines


def render_svg(lines: list[str]) -> str:
    font_size = 14
    char_w = 8.44
    line_h = 21
    pad_x = 28
    header_h = 62
    pad_bottom = 28

    # Compute width from widest visible line
    max_cols = max(len(_ANSI_RE.sub("", ln)) for ln in lines)
    width = int(max(920, pad_x * 2 + max_cols * char_w + 16))
    section_gap = 26
    commands = [i for i, line in enumerate(lines) if _ANSI_RE.sub("", line).startswith("$ ")]
    height = int(header_h + 14 + len(lines) * line_h + len(commands) * section_gap + pad_bottom)

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xml:lang="en" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">vramfit · offline estimates on a 16 GB device</title>',
        '<desc id="desc">Hardware fit matrix, out-of-memory advice and an exact batch plan. '
        "These are analytical estimates.</desc>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#101c26"/>',
        f'<path d="M0 {header_h}H{width}" stroke="#3d5460"/>',
        "<style>.mono {white-space:pre;font-family: Consolas, Liberation Mono, DejaVu Sans Mono, monospace; "
        f"font-size: {font_size}px;" + "}</style>",
        '<text x="28" y="39" fill="#a8ef9d" font-size="24" font-family="Consolas, monospace" font-weight="700">vramfit</text>',
        f'<text x="{width - 28}" y="37" text-anchor="end" fill="#d3e5ec" '
        'font-family="Consolas, monospace" font-size="15">OFFLINE ESTIMATES   /   16 GB</text>',
    ]

    # Background pills (drawn before text) and text rows
    bg_rects: list[str] = []
    text_elems: list[str] = []

    start_y = header_h + 11
    for row_idx, raw_line in enumerate(lines):
        if row_idx in commands:
            start_y += section_gap
            offset = start_y + row_idx * line_h
            bg_rects.append(
                f'<rect x="14" y="{offset - 21}" width="{width - 28}" height="29" rx="4" fill="#214331"/>'
            )
        y = start_y + row_idx * line_h
        if not raw_line:
            continue
        spans = _parse_ansi_line(raw_line)
        tspans: list[str] = []
        col = 0
        for text, st in spans:
            if not text:
                continue
            if st["bg"]:
                rx = pad_x + col * char_w - 2
                rw = len(text) * char_w + 4
                ry = y - font_size - 1
                rh = font_size + 6
                bg_rects.append(
                    f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" '
                    f'rx="3" fill="{st["bg"]}"/>'
                )
            fill = st["fg"]
            if st["dim"] and not st["bg"]:
                fill = "#98acb6" if fill == "#eaf4f0" else fill
            attrs = [f'fill="{fill}"']
            if st["bold"]:
                attrs.append('font-weight="700"')
            if st["dim"] and not st["bg"] and fill != "#98acb6":
                attrs.append('opacity="0.72"')
            tspans.append(f"<tspan {' '.join(attrs)}>{escape(text)}</tspan>")
            col += len(text)
        text_elems.append(
            f'  <text x="{pad_x}" y="{y:.1f}" class="mono" xml:space="preserve" '
            f'textLength="{col * char_w:.2f}" lengthAdjust="spacingAndGlyphs">{"".join(tspans)}</text>'
        )

    svg_parts.extend(bg_rects)
    svg_parts.extend(text_elems)
    svg_parts.append("</svg>\n")
    return "\n".join(svg_parts)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    out_path = repo_root / "assets" / "terminal-demo.svg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = _build_demo_lines()
    svg_content = render_svg(lines)

    # Strict XML validation
    ET.fromstring(svg_content)

    out_path.write_text(svg_content, encoding="utf-8", newline="\n")
    print(
        f"Generated valid SVG: {out_path} ({len(svg_content):,} bytes, {len(lines)} terminal lines)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
