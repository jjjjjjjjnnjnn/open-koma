# Phase 12: Clean Boutique Selective-Chroma Cel & Sakuga Action Continuity

Phase 12 adds pure-CPU Apache-2.0 finishing, continuity planning, adaptive velocity trimming, and quality audits calibrated to BD fight sakuga cuts (`luma_p05=12.5`, `focal_sat_p95=0.783`, `selective_chroma_ratio=1.39`, `mid_motion_cut_pct=79%`). Zero bundled weights, zero media assets, zero top-level heavy imports.

## 1. Fixes & New Modules

- **`koma_h3/v3/design/tv_sol_pastel_craft.py`**: Replaces the hard `val <= 0.36` opaque brown-paint cliff with a C1 Hermite `smoothstep` ramp along each pixel's own hue (`<= 0.12` warm `irotresu` tint restricted strictly to mid-bright neon shadows `val in [0.28, 0.42]`), and guards clean whites (`val >= 0.88`) from shadow-lift tint casts.
- **`koma_h3/v3/satsuei/boutique_clean_cel_v3.py`**: `BoutiqueCleanCelSpec`, `apply_boutique_selective_chroma_cel` (clean white neutralization, dark ink toe anchor, selective chroma split `BG x0.88 / focal x1.10 <= 0.92`, float32 `L >= 0.80` 2-tier `touka` bloom keeping dark `主線` contours on top), `apply_sakuga_hitstop_and_clash_accent` (2-4f damped border-replicated hitstop + 1f WCAG-safe cool rim accent), and `audit_boutique_clean_cel_quality` (reusing `cel_purify_v3` edge/flat metrics + dark-region YCbCr chroma discontinuity).
- **`koma_h3/v3/design/sakuga_action_continuity.py`**: `ActionCutSpec`, `SakugaSequenceSpec`, `audit_sakuga_action_plan` (head/tail trims, hotspot eye-trace jump, flow/clash vector momentum, effective FPS, subject density, impact flash cooldown), `trim_clip_head_tail_by_velocity`, and `audit_sakuga_cut_momentum_pixels`.
- **`presets/frieren_clean_sakuga_v1/preset.json`**: Zero-weight Apache-2.0 capsule preset (`wan22_ti2v_5b` default, finishing order `boutique_selective_chroma_then_cel_purify_v3`).

## 2. Wiring & Benchmark Expansion

- Exported in `koma_h3/v3/satsuei/__init__.py` and `koma_h3/v3/design/__init__.py`.
- Optional `boutique_clean_cel` and `sakuga_continuity` sections wired into `koma_h3/v3/qa/production_preflight.py` and `scripts/open_koma_qa.py --cinema-narrative`.
- `benchmarks/koma_bench/v065_clean_sakuga_fixtures.py` expands `koma-bench` from `42` to `48` defect/control pairs (`dark_threshold_brown_blotch`, `post_purify_edge_blur_regression`, `muddy_yellow_whitepoint_wash`, `dead_startup_inertia_cut`, `broken_action_eye_trace_jump`, `choppy_5fps_action_freeze`).

## 3. Offline Verification

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --preset presets/frieren_clean_sakuga_v1/preset.json --apache-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```
