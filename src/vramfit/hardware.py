"""Local GPU hardware detection and manual VRAM specification."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import sys

from vramfit.models import HardwareSpec

_SUBPROCESS_TIMEOUT = 2.0


def _run_cmd(args: list[str]) -> str | None:
    """Run a quick hardware probe command; return stdout on success or None."""
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    output = proc.stdout.strip()
    return output if output else None


def _detect_nvidia() -> HardwareSpec | None:
    """Detect NVIDIA GPU(s) via nvidia-smi on Windows or Linux."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    out = _run_cmd(
        [
            exe,
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return None

    gpus: list[tuple[str, float, float | None]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            total_mib = float(parts[1])
        except ValueError:
            continue
        free_gb: float | None = None
        if len(parts) >= 3:
            try:
                free_gb = round(float(parts[2]) / 1024.0, 2)
            except ValueError:
                free_gb = None
        gpus.append((name, round(total_mib / 1024.0, 2), free_gb))

    if not gpus:
        return None

    first_name, first_total, first_free = gpus[0]
    count = len(gpus)
    notes: list[str] = []
    if count > 1:
        # Use minimum VRAM across GPUs when heterogeneous so peak checks stay safe.
        min_total = min(g[1] for g in gpus)
        if min_total != first_total:
            notes.append(f"Heterogeneous GPUs detected; using smallest VRAM ({min_total:.2f} GB).")
            first_total = min_total
    return HardwareSpec(
        name=first_name,
        total_vram_gb=first_total,
        free_vram_gb=first_free,
        num_gpus=count,
        backend="cuda",
        unified_memory=False,
        notes=notes,
    )


def _detect_apple_silicon() -> HardwareSpec | None:
    """Detect Apple Silicon unified memory on macOS via sysctl."""
    if sys.platform != "darwin":
        return None
    sysctl = shutil.which("sysctl")
    if not sysctl:
        return None

    mem_str = _run_cmd([sysctl, "-n", "hw.memsize"])
    if not mem_str:
        return None
    try:
        total_bytes = int(mem_str.strip())
    except ValueError:
        return None

    brand = _run_cmd([sysctl, "-n", "machdep.cpu.brand_string"]) or "Apple Silicon"
    if (
        "Apple" not in brand
        and "M1" not in brand
        and "M2" not in brand
        and "M3" not in brand
        and "M4" not in brand
    ):
        return None

    total_ram_gb = total_bytes / (1024.0**3)
    # macOS Metal/MPS default wired limit is ~75% of unified memory (67% on <=16GB, ~75% on >=32GB).
    usable_ratio = 0.67 if total_ram_gb <= 18.0 else 0.75
    usable_gb = round(total_ram_gb * usable_ratio, 2)
    return HardwareSpec(
        name=f"{brand.strip()} (Unified Memory)",
        total_vram_gb=usable_gb,
        free_vram_gb=None,
        num_gpus=1,
        backend="mps",
        unified_memory=True,
        notes=[
            f"Apple unified memory: {total_ram_gb:.0f} GB total; estimating ~{usable_gb:.1f} GB ({int(usable_ratio * 100)}%) Metal GPU budget."
        ],
    )


def _detect_amd_rocm() -> HardwareSpec | None:
    """Detect AMD ROCm GPU(s) via rocm-smi."""
    exe = shutil.which("rocm-smi")
    if not exe:
        return None

    # Try JSON mode first for reliable parsing.
    json_out = _run_cmd([exe, "--showmeminfo", "vram", "--showproductname", "--json"])
    if json_out:
        try:
            data = json.loads(json_out)
            if isinstance(data, dict) and data:
                cards: list[tuple[str, float, float | None]] = []
                for card_key, info in data.items():
                    if not isinstance(info, dict):
                        continue
                    total_bytes_raw = info.get("VRAM Total Memory (B)")
                    used_bytes_raw = info.get("VRAM Total Used Memory (B)")
                    if total_bytes_raw is None:
                        continue
                    total_gb = round(float(total_bytes_raw) / (1024.0**3), 2)
                    free_gb = None
                    if used_bytes_raw is not None:
                        free_gb = round(
                            max(
                                0.0, (float(total_bytes_raw) - float(used_bytes_raw)) / (1024.0**3)
                            ),
                            2,
                        )
                    name = (
                        info.get("Card Series")
                        or info.get("Card Model")
                        or info.get("Market Name")
                        or f"AMD ROCm GPU ({card_key})"
                    )
                    cards.append((str(name).strip(), total_gb, free_gb))
                if cards:
                    first_name, first_total, first_free = cards[0]
                    return HardwareSpec(
                        name=first_name,
                        total_vram_gb=min(c[1] for c in cards),
                        free_vram_gb=first_free,
                        num_gpus=len(cards),
                        backend="rocm",
                    )
        except (ValueError, TypeError):
            pass

    # Fallback: parse plain-text rocm-smi output.
    txt_out = _run_cmd([exe, "--showmeminfo", "vram"])
    if not txt_out:
        return None
    totals = re.findall(r"VRAM Total Memory \(B\):\s*(\d+)", txt_out)
    if not totals:
        return None
    vram_gbs = [round(int(b) / (1024.0**3), 2) for b in totals]
    return HardwareSpec(
        name="AMD ROCm GPU",
        total_vram_gb=min(vram_gbs),
        free_vram_gb=None,
        num_gpus=len(vram_gbs),
        backend="rocm",
    )


def detect_hardware(
    vram_override_gb: float | None = None,
    num_gpus_override: int | None = None,
) -> HardwareSpec:
    """Return target HardwareSpec from manual override or local auto-detection."""
    if num_gpus_override is not None and num_gpus_override < 1:
        raise ValueError("--gpus must be >= 1.")
    if vram_override_gb is not None:
        if not math.isfinite(vram_override_gb) or vram_override_gb <= 0:
            raise ValueError("--vram must be a finite positive number of GB.")
        count = num_gpus_override if num_gpus_override is not None else 1
        return HardwareSpec(
            name=f"Custom GPU ({vram_override_gb:g} GB)",
            total_vram_gb=float(vram_override_gb),
            free_vram_gb=None,
            num_gpus=max(1, count),
            backend="manual",
        )

    for detector in (_detect_nvidia, _detect_apple_silicon, _detect_amd_rocm):
        spec = detector()
        if spec is not None:
            if num_gpus_override is not None:
                spec.num_gpus = max(1, num_gpus_override)
            return spec

    count = num_gpus_override if num_gpus_override is not None else 1
    return HardwareSpec(
        name="No GPU detected (24 GB default reference)",
        total_vram_gb=24.0,
        free_vram_gb=None,
        num_gpus=max(1, count),
        backend="fallback",
        notes=[
            "No NVIDIA, Apple Silicon, or AMD GPU detected. Pass --vram <GB> to target a specific GPU."
        ],
    )
