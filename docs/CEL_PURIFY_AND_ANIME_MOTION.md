# Pure-Code Cel Purification & Anime Motion Staging (Phase 7)

This guide documents the Phase 7 Apache-2.0 modules for pure-code cel block purification, anime spacing-chart retiming, motion fluidity checks, and long-hair sakuga staging. All code under `koma_h3/v3/` uses zero top-level GPU or array imports (`cv2` and `numpy` load lazily inside functions) and bundles zero model weights or GPL/AGPL code.

## 1. Modules & Preset

| Module / File | Key Symbols | Purpose |
| :--- | :--- | :--- |
| `koma_h3/v3/satsuei/cel_purify_v3.py` | `CelPurifyConfig`, `purify_cel_frame`, `purify_cel_sequence`, `audit_cel_block_cleanliness` | Clean-room port of Stage 2 Candidate A: `DISOpticalFlow` forward-backward + SAD-gated causal EMA (with cut/flash reset) -> protection-masked `rollingGuidanceFilter` (with `bilateralFilter` fallback when `ximgproc` is absent) -> `AWarp` inward edge contraction (`chroma 2.20` vs `luma 0.80`) -> 1-step edge-gated `tanh` Shock + `FineDehalo` outer-collar clamp + `Darken_HQ` dark-only DoG -> `Clamp_Highlights` + optional CAS + luma-guided chroma alignment |
| `koma_h3/v3/design/anime_acting_and_staging.py` | `retime_to_anime_spacing_chart`, `audit_anime_motion_fluidity`, `LongHairCharacterArchetype`, `compile_sakuga_acting_and_hair_prompt` | Shot-cut-locked nonlinear spacing-chart retiming (`ease_in_burst_overshoot_settle` / `anticipate_snap` / `linear`), mixed `1s/2s/3s` slot quantization with `argmax Var(Laplacian)` frame picking, motion fluidity checks (velocity excess kurtosis, accel contrast, quadrant simultaneous-stop index, center symmetry, optional hair/torso lag), and long-hair `K=4..8` chain prompt compiler rejecting short bobs when `forbid_short_bob=True` |
| `presets/sakuga_longhair_cel_v1/preset.json` | `sakuga_longhair_cel_v1` | Apache-2.0 (`wan22_ti2v_5b` default), zero bundled weights/frames/fonts, locking Candidate A defaults, `long_styled_only` hair policy, `2s` body / `1s` hair-tip cadence, and `Anim2D V1` usage notes |

## 2. Stage 2 Empirical Benchmark (1080p Local MV, Pure CPU)

Candidate A (`cand_a_rgf_awarp_shock_gchr_ema`) measured before final encode across 4 burst modes (compared with L0 Candidate B and Guided Candidate C):

| Metric | Raw | Candidate A | Candidate B (`l0`) | Candidate C (`guided`) |
| :--- | ---: | ---: | ---: | ---: |
| `flat_std_255` | `0.634` | `0.377` (`-40.5%`) | `0.326` | `0.316` |
| `hp_std_255` | `0.534` | `0.198` (`-62.9%`) | `0.236` | `0.211` |
| `edge_10_90_px` | `2.754` | `1.736` (`-37.0%`) | `1.740` | `2.402` |
| `chroma_edge_px` | `4.968` | `2.025` (`-59.2%`) | `1.930` | `2.341` |
| `halo_excess_ratio` | `15.2%` | `7.6%` (`-50.0%`) | `6.4%` | `11.2%` |
| `boil_flat_mad` | `0.303` | `0.209` (`-31.0%`) | `0.314` | `0.166` |
| `max_rgb_shift` | `0.0` | `0.198/255` | `1.207/255` | `0.126/255` |
| Single-core speed | - | `3.054 s/f` | `10.104 s/f` | `2.329 s/f` |

Observed limits:
- `yuv420p10le` 4:2:0 subsampling widens encoded chroma edge width from RGB `2.03 px` back to `3.35 px` (still `30.7%` narrower than raw `4.83 px`).
- Steeper `1.6-1.9 px` luma edges amplify sub-pixel optical-flow edge residuals (`boil_edge_mad` rises from `3.18` to `4.24`).
- Eye catchlights (`lap_var_ratio 1.81-2.20`) and manga halftones (`hf_fft_ratio 1.08-1.27`) are preserved by protection masks.

## 3. SPDX Isolation Table

| Upstream Reference | License | Isolation |
| :--- | :--- | :--- |
| `opencv` / `opencv_contrib` (`4.10.0`) | Apache-2.0 | `PERMISSIVE_OK` (runtime dependency, lazy-loaded) |
| `bloc97/Anime4K` (`Clamp_Highlights`, `Darken_HQ`, `Thin_HQ` math) | MIT | `PERMISSIVE_OK` (clean-room math port; zero CNN weights) |
| `HolyWu/VapourSynth-AWarp`, `FidelityFX-CAS`, `havsfunc` (`FineDehalo`) | MIT / MIT / Unlicense | `PERMISSIVE_OK` (clean-room OpenCV math port) |
| `tuelwer/shock-filter`, `tazmannner/ComfyUI-H3-AnimeCadence`, `Practical-RIFE` | BSD-2 / MIT / MIT | `PERMISSIVE_OK` |
| `libplacebo`, `FFmpeg`, `mpv-prescalers`, `vapoursynth` | LGPL-2.1/3.0 | `COPYLEFT_BRIDGE_ONLY` (external CLI only) |
| `pykuwahara`, `gpuakf`, `mvtools`, `znedi3`, `neo_f3kdb`, `DFTTest`, `EEDI3`, `REAL-Video-Enhancer` | GPL-2/3 / AGPL-3 | `D4_IDEAS_ONLY` (zero code copied) |

## 4. `Anim2D V1` Opt-In Usage Note

`presets/sakuga_longhair_cel_v1/preset.json` bundles zero weights and documents the official opt-in `Anim2D V1` card requirements for external workflows:
- `FL2VA` mode only.
- Trigger prefix: `"Anim2D, "` (include trailing comma and space).
- Schedule: `start_sigma = 1.0`, `end_sigma = 0.75-0.82`.
- `BypassLoRA` required.

## 5. Offline Verification CLI

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --preset presets/sakuga_longhair_cel_v1/preset.json --apache-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```
