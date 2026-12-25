"""Document the two QLoRA estimates using a manual budget on every platform."""

import json
import os
import subprocess
import sys

import pytest

from vramfit.cli import main


@pytest.mark.parametrize(
    ("checkpoint", "gate", "code", "expected", "activation"),
    [(False, False, 0, 17.72, 8.49), (False, True, 1, 17.72, 8.49), (True, True, 0, 10.03, 1.27)],
)
def test_checkpointing_and_oom_gate(
    capsys, checkpoint: bool, gate: bool, code: int, expected: float, activation: float
) -> None:
    args = ["qwen2.5-7b", "-m", "qlora", "--vram", "16", "--offline", "--json"]
    if checkpoint:
        args.append("--ckpt")
    if gate:
        args.append("--fail-on-oom")
    assert main(args) == code
    payload = json.loads(capsys.readouterr().out)
    stats = payload["breakdown"]
    assert stats["fit_status"] == ("FITS COMFORTABLY" if checkpoint else "OOM")
    assert stats["per_gpu_gb"] == pytest.approx(expected, abs=0.005)
    assert stats["activations_gb"] == pytest.approx(activation, abs=0.005)
    assert stats["headroom_gb"] + stats["per_gpu_gb"] == pytest.approx(16.0)
    assert main(args) == code
    assert json.loads(capsys.readouterr().out) == payload


def test_module_rejects_missing_offline_model(tmp_path) -> None:
    env = dict(
        os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), XDG_CACHE_HOME=str(tmp_path)
    )
    command = [
        sys.executable,
        "-m",
        "vramfit",
        "offline-fixture/absent",
        "--vram",
        "16",
        "--offline",
        "--json",
    ]
    result = subprocess.run(command, env=env, capture_output=True, timeout=20, check=False)
    assert result.returncode == 2
    assert b"Traceback" not in result.stderr and result.stderr
