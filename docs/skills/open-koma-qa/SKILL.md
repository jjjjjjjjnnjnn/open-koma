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
python -X utf8 -B scripts/open_koma_qa.py --provenance path/to/provenance.json --apache-only --json
python -X utf8 -B scripts/open_koma_qa.py --edit-continuity path/to/edit_manifest.json --json
python -X utf8 -B scripts/open_koma_qa.py --ledger path/to/continuity_ledger.json --json
python -X utf8 -B scripts/open_koma_qa.py --audio-mix path/to/audio_mix_plan.json --json
python -X utf8 -B scripts/open_koma_qa.py --bundle path/to/production_bundle.json --apache-only --json
python -X utf8 -B scripts/open_koma_qa.py --preset presets/beat_pop_mv_v1/preset.json --apache-only --json
python -X utf8 -B scripts/open_koma_qa.py --graph draft_graph_v3.json --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
```

Exit codes: `0` when all requested artifacts pass; `1` on missing files, BOM/CRLF, non-finite JSON (`NaN`/`Infinity`), PII home-path leaks, invalid schemas, `--apache-only` license violations, or failed design/pacing/provenance/edit-continuity/ledger/audio-mix/bundle checks.

## New Continuity & Provenance Flags

- `--provenance <manifest.json>`: runs `audit_video_provenance()` on shot arrays or `{"shot_manifest": [...]}`/`{"shots": [...]}` objects (optional `deliverable_kind`, `min_real_video_ratio`, `output_name`), rejecting fallback slideshows and non-real video shots in `final_video` deliverables.
- `--edit-continuity <edit_manifest.json>`: runs `audit_edit_timeline_continuity()` on timeline arrays or `{"timeline": [...]}`/`{"shots": [...]}` objects, checking `same_camera_internal_jump_cut`, `uniform_shot_rhythm_low_cv`, `excessive_black_bridge_crutch`, and `mixed_render_origin_mismatch`.
- `--ledger <continuity_ledger.json>`: runs `validate_continuity_ledger()` on strict JSON ledgers, checking `floorplan_empty_or_missing`, `floorplan_empty_room`, `invalid_practical_light_side`, `missing_screen_axis`, `prop_scene_contradiction`, `contaminated_base_ref_used`, and `planned_rhythm_low_cv`.
- `--audio-mix <audio_mix_plan.json>`: runs `validate_comedy_audio_mix_plan()` on declarative audio mix specs, checking cut monotonicity, BGM glue/HPF/vocal carve bounds, `Ma` drop overlap/duplicate/duration/ratio limits, J/L-cut anchor bounds, `PROP_MASS_HPF_HZ` foley filters, dialogue span bounds, tail fade range, stereo room-reverb risk, and LUFS/true-peak ceilings. Returns `allow_intentional_ma_cuts` for handoff to `audit_cut_audio_continuity()`.
- `--bundle <production_bundle.json>`: runs `audit_production_bundle_preflight()` across `timeline`, story-shot provenance (`--apache-only` aware), `continuity_ledger`, `audio_mix_plan`, and optional `session_plan`/`session_stages`, enforcing cross-section duration parity, cut-count parity, and `exit_assertion.listen_port_closed == true`.
- `--apache-only`: enforces Apache-2.0/MIT backend rules on `--graph` (`wan22*` plus Tier-1/allowlisted backends; `minimax_h3*`, `pi_h3*`, `ltx2*` fail closed), requires `apache_only_default: true` with a `wan22*` default on `--preset`, and runs `assert_backend_allowed(..., "apache_only", region)` per shot on `--provenance` and `--bundle`.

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

Run `python -X utf8 -B scripts/run_koma_bench.py --json` to verify all 18 deterministic defect detectors (6 core: `360_rim_halo`, `sleeve_bleed`, `on_2s_vs_stutter`, `axis_180_flip`, `tail_braking_freeze`, `critic_s07_hallucination`; 7 extended: `checkerboard_s05`, `prop_3can_s06`, `f0_polarity_swap`, `ai_slop_dialogue`, `lofi_real_cel_overglow`, `pillow_affine_slideshow`, `stiff_veo_mannequin`; 5 v0.6.1 craft/continuity: `internal_jump_cut_timeline`, `cel_ping_pong_vs_on2s`, `seam_28px_blur_strip`, `motion_coupled_sharpness_drop`, `tome_and_impact_hitstop`) maintain `18/18` recall, `18/18` clean controls, `0` false rejects, and `AWE=0.0`.

Verified offline baseline (`CUDA_VISIBLE_DEVICES=-1`): `784/784` CPU unit tests, `zero_trust --phase 3 --strict PASS` (`files=274`, `total_loc=69399`, `active_errors=0`), `loc_ratchet --strict PASS` (`v3_loc=15685<=15750`, `legacy_loc=49625<=49645`, `facades=0`, `islands=0`, `violations=0`), `oss_preflight --skip-tests PASS` (`file_count=492`, `error_count=0`).
