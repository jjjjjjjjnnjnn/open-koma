# Phase 11: TV Slice-of-Life Craft, Diegetic Homography Inserts, BG-Lock & Zero-BGM Room-Tone

Phase 11 adds pure-CPU Apache-2.0 modules for TV slice-of-life pastel cel craft, perspective-mapped diegetic screen inserts, static painted-background locking with `on-3s`/`tome` cadence economy, and room-tone-driven zero-BGM audio mixes. Zero bundled weights, zero media assets, zero top-level heavy imports.

## 1. New Modules & Preset

- **`koma_h3/v3/satsuei/diegetic_insert_compositor_v3.py`**: `DiegeticQuadSpec`, `composite_diegetic_insert_sequence` (reusing `homography_satsuei` with bokeh surround, ambient tint, diagonal glass sheen, bezel shadow, and optional occlusion mask), and `audit_diegetic_insert_authenticity` (`flat_fullscreen_ui_card_detected`, `missing_painted_environment_surround`, `static_diegetic_insert`).
- **`koma_h3/v3/satsuei/layered_bg_lock_v3.py`**: `prepare_painted_bg_plate`, `lock_painted_background_sequence` (external alpha or dilated motion+edge hysteresis matte), `remap_to_sol_cadence` (`on-3s` holds, `on-2s` bursts, `0.0-MAD` `tome` settles), and `audit_sol_bg_lock_and_cadence` (`boiling_background_unanchored`, `viscous_high_fps_ai_drift`, `insufficient_on3s_tome_economy`, `flat_jelly_motion_curve`).
- **`koma_h3/v3/design/tv_sol_pastel_craft.py`**: `TvSolPastelSpec`, `apply_tv_sol_pastel_satsuei` (lifted shadow floor, `hsv_sat_p90 <= 0.53`, warm-brown/slate `irotresu` ink desaturation), `compile_tv_sol_simplified_prompt` (blocks unnegated gacha over-detail tokens), and `audit_tv_sol_visual_craft`.
- **`presets/nichijou_pastel_tv_cel_v1/preset.json`**: zero-weight Apache-2.0 preset (`wan22_ti2v_5b` default, `hsv_sat_p90_max: 0.55`, `negative_space_pct_min: 45.0`, `diegetic_ambient_only: true`).

## 2. Targeted Integrations

- `koma_h3/v3/qa/real_video_gate.py`: opt-in `allow_diegetic_inserts=False`, `max_diegetic_insert_ratio=0.35` accepting `diegetic_homography_insert` ONLY with `quad_area_ratio <= 0.65`, `has_painted_plate=True`, `used_fallback=False`. Full-screen `svg_canvas_2d` remains banned on `final_video`.
- `koma_h3/v3/audio/comedy_mix_spec.py`: `soundscape_mode="comedy_bgm" | "zero_bgm_roomtone"` enforcing continuous room tone (`-48..-24 dBFS`) and minimum Foley anchors when BGM is absent across multi-cut timelines.
- `koma_h3/v3/qa/production_preflight.py` & `scripts/open_koma_qa.py`: `--allow-diegetic-inserts` on `--provenance`/`--bundle`, plus optional `diegetic_inserts` and `tv_sol_craft` audit sections.
- `benchmarks/koma_bench/v064_tv_sol_fixtures.py`: expands `koma-bench` from `36` to `42` defect/control pairs.

## 3. Offline Verification

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --preset presets/nichijou_pastel_tv_cel_v1/preset.json --apache-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```
