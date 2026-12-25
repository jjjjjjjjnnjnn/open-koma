---
name: open-koma-qa
version: 0.6.0a0
description: Offline, pure-stdlib validator for open-koma 0.6.0a0 ShotGraphV3 JSONs, VideoDesignCapsule recipes, and declarative preset packs. Zero GPU, zero weights, Apache-2.0.
---

# open-koma-qa

Standalone preflight validator (`scripts/open_koma_qa.py`) that exits `0` on pass and `1` on fail. Runs offline with `CUDA_VISIBLE_DEVICES=-1`, zero `torch`/`cv2` imports, strict RFC-8259 JSON parsing (`allow_nan=False`), and UTF-8 LF enforcement.

## CLI Usage

```bash
python -X utf8 -B scripts/open_koma_qa.py --graph path/to/draft_graph_v3.json --json
python -X utf8 -B scripts/open_koma_qa.py --capsule path/to/capsule.json --json
python -X utf8 -B scripts/open_koma_qa.py --preset presets/yofukashi_night_v1/preset.json --json
python -X utf8 -B scripts/open_koma_qa.py --graph draft_graph_v3.json --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
```

Exit codes: `0` when all requested artifacts pass; `1` on missing files, BOM/CRLF, non-finite JSON (`NaN`/`Infinity`), PII home-path leaks, invalid schemas, `--apache-only` license violations, or failed design/pacing checks.

## Integration Patterns

### 1. `shuohao-skills` Pipelines
Call `scripts/open_koma_qa.py --graph <draft_graph_v3.json> --json` immediately after storyboard/script emission and before dispatching any render worker. Gate downstream stages on exit code `0` and parse `checks[].passed` from stdout.

### 2. `freefield`-Style Preset Folders
Each style pack lives in one directory (`presets/<id>/preset.json`) with zero bundled weights, copyrighted frames, or fonts. Validate packs in CI with:

```bash
python -X utf8 -B scripts/open_koma_qa.py --preset presets/yofukashi_night_v1/preset.json --json
python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --json
```

The validator checks `VideoDesignCapsule.from_dict()`, `$0` pacing rehearsal settings (`target_cps_max`, `hard_cps_max`, `cost_usd == 0.0`), Apache-2.0 ComfyUI compiler options (`wan22*` allowlist), and RTX 5060 `sm_120` 8 GB / Colab L4 22 GB VRAM tables.

### 3. ComfyUI Graph Runners
Validate the shot graph before calling `koma_h3.v3.engines.graph_accel_nodes.patch_workflow_accel_nodes()`. Under `--apache-only`, only `wan22*` video backends and Tier-1 code engines pass; `minimax_h3*`, `pi_h3*`, and `ltx2*` fail closed with exit code `1`.

## Regression Suite

Run `python -X utf8 -B scripts/run_koma_bench.py --json` to verify all 6 deterministic defect detectors (`360_rim_halo`, `sleeve_bleed`, `on_2s_vs_stutter`, `axis_180_flip`, `tail_braking_freeze`, `critic_s07_hallucination`) maintain `6/6` recall, `0` false rejects, and `AWE=0.0`.
