# Phase 8: Real-Anime Calibration, Story-Driven Demo Engine & Beat-FX Compositor

Phase 8 calibrates `open-koma` cel/motion gates against empirical broadcast anime measurements, adds a two-act story-driven anime demo contract, and ships a pure-CPU 60fps beat-sync FX and comic-inset compositor. All modules stay clean-room Apache-2.0 with zero bundled weights, zero GPL/AGPL code, and zero top-level array/GPU imports.

## 1. Empirical Calibration Evidence

| Source | Sample | Key Measured Values | Phase 8 Calibration Change |
| :--- | :--- | :--- | :--- |
| Sakugabooru SFW BD/NCOP corpus (`real_anime_calibration_matrix.json`) | 9 cuts, 94 shots, 72 bursts | `halo_excess_ratio` P90 `0.1813` (max `0.1867`, 22/72 bursts `>0.18`); `boil_flat_mad` P10-P90 `0.72-3.29` (camera pans); `vel_kurtosis` P50 `-0.22`; `center_sym > 0.30` in `90/94` (`95.74%`) border-diff shots; `flat_region_pct` P10 `66.77`, P50 `74.68`; `hsv_sat_p90` P90 `0.77`, max `0.91`; `centered_bbox_trigger_rate` `1.0` without subject mask | `cel_purify_v3.py`: `halo_warn_ratio=0.18` (warn) / `max_halo_excess_ratio=0.25` (fail), `flow_compensate_boil=True`, optional `touka_strength in [0.0, 0.25]`. `anime_acting_and_staging.py`: `motion_mode="sakuga_pan_action"`, `subject_mask` + `strict_border_sym=False` diagnostic warning. `lighting_and_cel.py`: `composed_scene=True` (`min_flat_pct=62.0`, warn `<68.0`; `max_hsv_sat_p90=0.85`, warn `>0.75`). `anti_slop_gates.py`: `diagnostic_only=True` on `audit_centered_portrait_bbox` |
| `BV12c2LzDEwF` (public 480p H.264 narrative comedy short) | 102.1s, 30 shots | `duration_cv=0.9016` (`nonblack=0.8708`), `loudnorm LRA=9.1 LU`, `hsv_sat_p90` P50 `0.69` / P90 `0.79` | `anime_story_demo.py`: `duration_cv >= 0.45`, `target_lra_lu >= 7.0`, two-act palette flip across blackout pivot, unified stage share `>= 0.65`, recurring props across both acts, `hold_share` in `[0.35, 0.75]` |
| `vedio-cut` vs local 1080p purified MV (`forensic_report.md`) | 30 shots @ 60fps vs 20 shots @ 24fps | `vedio-cut` beat err `5.20 ms`, shot recycling `10.0%` vs local `90.0%`, `duration_cv=0.421`, crisp punch-zoom / RGB split / bloom flashes vs harsh binary Canny B&W flashes | `beat_fx_compositor_v3.py`: 60fps exponential punch-zoom, damped shake, horizontal RGB split, soft decaying tinted bloom flash, monotonic speed ramp (`0.2x-2.2x`), 5 act color grades, black-bordered comic inset panel, and `audit_beat_fx_edl` (`recycle <= 0.35`, `mean_beat_err_ms <= 20`, WCAG `<= 3 Hz`, `>= 2` acts) |

## 2. Backward Compatibility

All calibration relaxations are opt-in or warn-split without weakening flat reference-sheet gates:
- `audit_cel_saturation_and_cleanliness(..., composed_scene=False)` preserves `88.0%` flatness and `0.65` saturation ceiling verbatim.
- `audit_centered_portrait_bbox(..., diagnostic_only=False)` preserves strict failure behavior unless callers opt into diagnostic mode without a subject mask.
- `audit_anime_motion_fluidity(..., motion_mode="tome_acting")` preserves strict kurtosis/accel checks on acting shots; pass `strict_border_sym=True` or `subject_mask=...` to enforce hard twinning failure.
- `CelPurifyConfig.touka_strength` defaults to `0.0` (zero change to Stage 2 Candidate A output unless enabled).

## 3. New Modules & Preset

- `koma_h3/v3/design/anime_story_demo.py` (`TwoActStoryArcSpec`, `audit_anime_story_demo_arc`, `AnimeDemoShotSpec`, `compile_anime_demo_shot_prompt`).
- `koma_h3/v3/satsuei/beat_fx_compositor_v3.py` (`BeatFxShotSpec`, `render_beat_fx_shot`, `audit_beat_fx_edl`, `VALID_COLOR_GRADES`).
- `presets/anime_story_demo_v1/preset.json` (Apache-2.0, `wan22_ti2v_5b` default, zero bundled weights/frames/fonts).

## 4. Offline Checks

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --preset presets/anime_story_demo_v1/preset.json --apache-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```
