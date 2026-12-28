# Phase 10: Narrative Cinema & V-Conte Pre-GPU Gate

Phase 10 enforces story causality, visual-novel anti-streak coverage, 2D spatial 180-degree blocking, verified audio J/L crossings, linear two-pass loudnorm verification, and procedural `on-2s` graphic inserts inside `open-koma` (pure Apache-2.0, zero heavy top-level imports, zero bundled weights/media).

## 1. New Modules

- **`koma_h3/v3/design/narrative_causality.py`**: `NarrativeShotSpec`, `NarrativeStructureSpec` (`kishotenketsu` / `furi_ochi` / `rule_of_three`), and `audit_narrative_causality_and_grammar` enforcing `STR-01..STR-05` (hook latency, tension rise, planted payoff props, motif state progression, speech ratio, mute-test visual action, causal triad), `CAM-01..CAM-03` (same-position jump cut, talking-head streak `<= 2`, non-frontal coverage/insert ratio `>= 0.30`), `GLU-01` (explicit cut glue), and `TIM-01..TIM-02` (recognition floors, camera settle hold, metronome CV/run).
- **`koma_h3/v3/continuity/spatial_stage_contract.py`**: `ActorPlacement2D`, `LightPlacement2D`, `StageAnchorView`, `StageFloorplan2D`, `CameraStation2D`, `audit_spatial_stage_and_180_axis` (`SPC-01..SPC-05`: 180-degree axis signed cross product, screen-slot & opposing eyeline projection, 30-degree camera angle rule, practical light side projection, Stage Pack anchor completeness), and pure-stdlib `render_floorplan_180_svg`.
- **`koma_h3/v3/qa/vconte_animatic_gate.py`**: `audit_real_audio_bridges_and_causality` (real `>= 0.08s` cut-crossing check, bridge ratio, `triggered_by_foley_id` causality, closed-mouth desync), `audit_post_mix_loudness` (post-AAC LRA, true peak, linear loudnorm type, quiet ratio), and `audit_vconte_pre_gpu_gate` (combined 4-pass director sign-off).
- **`koma_h3/v3/satsuei/graphic_insert_v3.py`**: lazy NumPy/Pillow animated `on-2s` generators (`render_clock_countdown_frames`, `render_monitor_alert_frames`, `render_phone_notification_frames`).

## 2. Targeted Integrations

- `koma_h3/v3/audio/comedy_mix_spec.py`: cross-checks `jl_bridges` against dialogue/foley spans (`warnings` by default for backward compatibility; hard defect when `enforce_jl_bridge_crossing=True` or `require_jl_bridge_ratio > 0.0`), validates `triggers_dialogue_index` causality, adds subtle `-3.0 dB` J/L pre-lap/tail-lap ducking in `synthesize_bgm_ducking_envelope()`, and records `loudnorm_two_pass_linear: True`.
- `koma_h3/v3/nle_jianying.py`: honors `audio_in_offset_ms`/`audio_out_tail_ms` (and timeline lead/lag) on non-dialogue `clip_audio` segments across non-overlapping lanes.
- `koma_h3/v3/qa/production_preflight.py`: wires `narrative_structure`, `spatial_stage`, `vconte_gate`, `story_arc`, `cinema_shots`, and `subtext_bible` plus `strict_cinema=True` / `profile_mode="narrative_cinema"`.
- `koma_h3/v3/design/_pixel_common.py` & `koma_h3/v3/satsuei/cel_purify_v3.py`: diagonal stair-step edge anti-aliasing helper and non-breaking `hsv_sat_p90_warn` (`> 0.65`).
- `scripts/open_koma_qa.py`: `--cinema-narrative <path.json>` and `--strict-cinema` for `--bundle`.
- `benchmarks/koma_bench/v063_cinema_fixtures.py`: expands `koma-bench` from `30` to `36` defect/control pairs.

## 3. Offline CLI Usage

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --cinema-narrative vconte_plan.json --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --bundle production_bundle.json --strict-cinema --apache-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```
