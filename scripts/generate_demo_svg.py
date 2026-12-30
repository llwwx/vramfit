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

# Tokyo Night / GitHub Dark palette for ANSI SGR foreground codes
_FG_PALETTE: dict[str, str] = {
    "30": "#161b22",
    "31": "#ff7b72",
    "32": "#3fb950",
    "33": "#d29922",
    "34": "#58a6ff",
    "35": "#bc8cff",
    "36": "#39c5cf",
    "37": "#e6edf3",
    "90": "#8b949e",
    "91": "#ff938a",
    "92": "#56d364",
    "93": "#e3b341",
    "94": "#79c0ff",
    "95": "#d2a8ff",
    "96": "#56d4dd",
    "97": "#ffffff",
}

_BG_PALETTE: dict[str, str] = {
    "41": "#da3633",
    "42": "#238636",
    "43": "#9e6a03",
}


class _Utf8Buffer(io.StringIO):
    encoding = "utf-8"


def _parse_ansi_line(line: str) -> list[tuple[str, dict[str, str]]]:
    """Split a line with ANSI SGR codes into (text, style_dict) spans."""
    spans: list[tuple[str, dict[str, str]]] = []
    cur: dict[str, str] = {"fg": "#e6edf3", "bg": "", "bold": "", "dim": ""}
    pos = 0
    for match in _ANSI_RE.finditer(line):
        if match.start() > pos:
            spans.append((line[pos : match.start()], dict(cur)))
        codes = [c for c in match.group(1).split(";") if c] or ["0"]
        for code in codes:
            if code == "0":
                cur = {"fg": "#e6edf3", "bg": "", "bold": "", "dim": ""}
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
    font_size = 13
    char_w = 7.82
    line_h = 19.5
    pad_x = 24
    header_h = 42
    pad_bottom = 22

    # Compute width from widest visible line
    max_cols = max(len(_ANSI_RE.sub("", ln)) for ln in lines)
    width = int(max(920, pad_x * 2 + max_cols * char_w + 16))
    height = int(header_h + 14 + len(lines) * line_h + pad_bottom)

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" '
        'aria-label="vramfit terminal demo: Hardware Fit Matrix, OOM advisor and exact batch plan">',
        "  <defs>",
        '    <linearGradient id="titlebar" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#1c2128"/>',
        '      <stop offset="100%" stop-color="#161b22"/>',
        "    </linearGradient>",
        "    <style>",
        "      .mono {",
        "        font-family: 'JetBrains Mono', 'Cascadia Code', 'Fira Code', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace;",
        f"        font-size: {font_size}px;",
        "      }",
        "      .title {",
        "        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif;",
        "        font-size: 12.5px;",
        "        font-weight: 600;",
        "        fill: #8b949e;",
        "      }",
        "    </style>",
        "  </defs>",
        # Outer window frame
        f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12" ry="12" '
        'fill="#0d1117" stroke="#30363d" stroke-width="1"/>',
        # Title bar
        f'  <path d="M 12 1 H {width - 12} Q {width - 1} 1 {width - 1} 12 V {header_h} H 1 V 12 Q 1 1 12 1 Z" '
        'fill="url(#titlebar)"/>',
        f'  <line x1="1" y1="{header_h}" x2="{width - 1}" y2="{header_h}" stroke="#30363d" stroke-width="1"/>',
        # Window controls
        '  <circle cx="22" cy="21" r="6" fill="#ff5f56"/>',
        '  <circle cx="42" cy="21" r="6" fill="#ffbd2e"/>',
        '  <circle cx="62" cy="21" r="6" fill="#27c93f"/>',
        f'  <text x="{width // 2}" y="25" text-anchor="middle" class="title">'
        "vramfit v0.1.0 — VRAM estimates, OOM advice and batch planning"
        "</text>",
    ]

    # Background pills (drawn before text) and text rows
    bg_rects: list[str] = []
    text_elems: list[str] = []

    start_y = header_h + 24
    for row_idx, raw_line in enumerate(lines):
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
                fill = "#6e7681" if fill == "#e6edf3" else fill
            attrs = [f'fill="{fill}"']
            if st["bold"]:
                attrs.append('font-weight="700"')
            if st["dim"] and not st["bg"] and fill != "#6e7681":
                attrs.append('opacity="0.72"')
            tspans.append(f"<tspan {' '.join(attrs)}>{escape(text)}</tspan>")
            col += len(text)
        text_elems.append(
            f'  <text x="{pad_x}" y="{y:.1f}" class="mono" xml:space="preserve">{"".join(tspans)}</text>'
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
