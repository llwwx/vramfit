# Changelog

## Unreleased

- Add `--target-batch` and `vramfit.planner.plan_batch` to select a per-GPU batch size and accumulation count for a specific global batch.
- Report an infeasible plan with exit code 1 and withhold its export. Reject impossible partitions and numeric overflow with exit code 2.
- Keep the effective sample count exact when an OOM recommendation reduces an odd batch. Flag changes caused by adding devices.
- Keep LLaMA-Factory exports on the requested ZeRO stage and avoid a TorchTune inline comment that interrupted shell line continuation.
