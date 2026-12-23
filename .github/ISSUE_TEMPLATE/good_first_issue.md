---
name: Good First Issue
about: Scoped hardware benchmark, codec-safe audit, or director-craft primitive contribution.
title: "[gfi]: "
labels: ["good first issue"]
assignees: []
---

> Strip absolute user-home paths (`<USER_HOME>`), emails, and private media before submitting.

## Category (pick one)

- [ ] Hardware Benchmark (`KomaBench` / `VRAMStageGuard`)
- [ ] Codec-Safe Audit / Critic Gate
- [ ] Director-Craft Primitive (`wish_brain` / `audio_acting`)

## Scope

Describe the exact module(s) or GPU configuration covered and what stays out of scope.

## Telemetry / Fixture Details

For **Hardware Benchmarks**, paste your measured values (use `null` if unavailable):

- GPU model / VRAM / Driver:
- Resolution x frames / steps:
- `use_stream` / `step_cache`:
- Avg `s/step`:
- `device_used_peak_mib` (driver VRAM peak):
- Torch alloc / reserved / gap (MiB):
- `host_rss_peak_mib` / `host_private_bytes_mib`:
- `open-koma doctor --json` summary:

For **Codec-Safe Audits** or **Director-Craft Primitives**, link the defect code, test module, or benign/exploit fixture you plan to add.

## Verification Checklist

- [ ] Offline CPU tests pass with `CUDA_VISIBLE_DEVICES=-1`.
- [ ] No top-level `torch`, `diffusers`, `PIL`, `cv2`, or `voxcpm` imports added.
- [ ] All JSON serialization uses `allow_nan=False`.
- [ ] Files use UTF-8 (no BOM) and LF line endings.
- [ ] No model weights, media binaries, or personal paths committed.
