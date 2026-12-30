"""Plan exact effective batches without changing the training method or device count."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from vramfit.estimator import estimate_vram
from vramfit.models import HardwareSpec, ModelArch, TrainConfig, VRAMBreakdown

# Keep the divisor search bounded even for untrusted command-line inputs.
MAX_TARGET_BATCH = 2**31 - 1


@dataclass(frozen=True)
class BatchPlan:
    """A chosen recipe or, when infeasible, the minimum micro-batch for diagnostics."""

    target_batch: int
    config: TrainConfig
    breakdown: VRAMBreakdown

    @property
    def feasible(self) -> bool:
        return self.breakdown.fit_status != "OOM"

    def to_dict(self) -> dict[str, int | bool]:
        return {
            "target_batch": self.target_batch,
            "num_gpus": self.config.num_gpus,
            "batch_size": self.config.batch_size,
            "grad_accum": self.config.grad_accum,
            "feasible": self.feasible,
        }


def validate_batch_target(target_batch: int, num_gpus: int) -> None:
    """Reject impossible partitions before looking up a model."""
    if type(target_batch) is not int or not 1 <= target_batch <= MAX_TARGET_BATCH:
        raise ValueError(f"--target-batch must be an integer from 1 to {MAX_TARGET_BATCH}.")
    if type(num_gpus) is not int or num_gpus < 1:
        raise ValueError("--gpus must be a positive integer.")
    if target_batch % num_gpus:
        raise ValueError(f"--target-batch {target_batch} must be divisible by --gpus {num_gpus}.")


def _divisors(value: int) -> list[int]:
    """Return the exact per-device choices in descending order."""
    small = [d for d in range(1, math.isqrt(value) + 1) if value % d == 0]
    large = [value // d for d in small if d * d != value]
    return large + small[::-1]


def smaller_batch(config: TrainConfig) -> TrainConfig:
    """Reduce the micro-batch to half or less without losing samples per step."""
    local = config.batch_size * config.grad_accum
    limit = max(1, config.batch_size // 2)
    # Manual configurations predate the planner and have no upper bound.
    # A micro-batch of one is always exact, even outside the planning range.
    micro = 1
    if local <= MAX_TARGET_BATCH:
        micro = next(d for d in _divisors(local) if d <= limit)
    return replace(config, batch_size=micro, grad_accum=local // micro)


def plan_batch(
    arch: ModelArch, config: TrainConfig, hardware: HardwareSpec, target_batch: int
) -> BatchPlan:
    """Choose the largest exact micro-batch that does not exceed the per-GPU budget.

    Replace batch_size and grad_accum only. Use the estimator's unrounded fit decision,
    including TIGHT FIT. If even one sample per GPU exceeds memory, return its
    breakdown with feasible=False so the caller can explain the shortfall.
    """
    validate_batch_target(target_batch, config.num_gpus)
    local = target_batch // config.num_gpus
    for micro in _divisors(local):
        candidate = replace(config, batch_size=micro, grad_accum=local // micro)
        plan = BatchPlan(target_batch, candidate, estimate_vram(arch, candidate, hardware))
        if plan.feasible or micro == 1:
            return plan
    raise AssertionError("A positive batch always has divisor one.")
