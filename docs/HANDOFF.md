# open-koma Session Handoff (`0.5.2.dev0` -> Phase 2B `0.5.3.dev0`)

> **Updated**: `2026-12-24` | **Base Code Commit**: `4d3fb24` (Phase 1: `ae23cf7`, Phase 0: `47be8be`) | **Version**: `0.5.2.dev0` (`Development Status :: 3 - Alpha`)
> **Remote Policy**: **Local commits only** — NO `git push`, NO PyPI/HF release until new cross-genre 4K renders pass human review.

## 1. Current Verified State

- **Strict Audits (`4d3fb24`)**:
  - `576/576` offline unit tests PASS.
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=252`, `configs=5`, `total_loc=56685`, `over550=2`, `active_errors=0`).
  - `scripts/oss_preflight_audit.py`: `PASS` (`AWE=0.0`, `exploits=25/25`, `torch_loaded=false`, `error_count=0`).
  - `R26-p2a-v3-colab`: first live v3 Hybrid 4K E2E render on Colab NVIDIA L4 (`22 GB`), `border_guard` `4/4` clean, `biometric_clones=0`.
- **License & Clean-Room Boundaries**:
  - `open-koma` kernel is strictly `Apache-2.0`; zero bundled weights; zero `insightface`.
  - `minimax_h3_*` remain opt-in (`regional_community_opt_in`) and blocked under `--apache-only` and `EU/DE/UK/US/KR` exclusions.
  - External non-commercial prompt packs or tutorials must never be copied, quoted, or paraphrased into this repository. Only original clean-room data structures and filmmaking engineering contracts belong in `koma_h3/v3/`.

## 2. Phase 2A v3 Module Inventory (`koma_h3/v3/`, `12` modules, `2,536 LOC`)

| Path | LOC | Role |
| --- | ---: | --- |
| `koma_h3/v3/__init__.py` | 50 | Public v3 package exports (incl. continuity IR) |
| `koma_h3/v3/ir/__init__.py` | 64 | IR exports (incl. continuity IR) |
| `koma_h3/v3/ir/capabilities.py` | 136 | Backend capability/license registry, `normalize_region`, `assert_backend_allowed` |
| `koma_h3/v3/ir/continuity_state.py` | 285 | `VisualStateHandover` (5 elements), synthetic-only `VoiceIdentitySpec`, 4-slot `ActionPhysicsSpec`, `lint_keyframe_instant_prompt`, `lint_motion_process_prompt`, `compute_net_frame_budget` |
| `koma_h3/v3/ir/shot_graph_v3.py` | 439 | `STYLE_PRESETS`, `CanonicalAssetLock`, `DiegeticSignageSpec`, continuity-aware `ShotNodeV3`, `DependencyEdgeV3`, `ShotGraphV3` (handover source validation), DAG sort, `diff_shot_graphs`, OTIO bridge |
| `koma_h3/v3/engines/__init__.py` | 36 | Engine exports |
| `koma_h3/v3/engines/code_hyperframes.py` | 307 | Apache-2.0 `window.renderAt(timeMs)` HTML/SVG/CSS native-4K `0 MiB VRAM` renderer |
| `koma_h3/v3/engines/liveportrait_adapter.py` | 274 | MIT `liveportrait_silent` lane, adaptive face/eye-band ROI + feathered column blink, recursive anti-`insightface` guard + AMX room tone |
| `koma_h3/v3/engines/h3_adapter.py` | 314 | Purified H3 wrapper: strips file paths/scaffold labels, consumes full continuity IR, forwards `extra_loras` into `fl2va` |
| `koma_h3/v3/satsuei/__init__.py` | 18 | Satsuei v3 exports |
| `koma_h3/v3/satsuei/anime_vfx_overlay.py` | 301 | Diegetic signage overlay, speed lines, impact frame + hitstop, 2x2 storyboard collage |
| `koma_h3/v3/compiler.py` | 312 | `HybridShotGraphCompiler` (`PaperContract` cache, net-duration `J/L-cut` audio spans, RFC-8259 ledger) |

Supporting Phase 2A critic/runtime fixes:
- `koma_h3/critic/lip_audit.py` (±6 px two-stage rigid head-motion compensation, 1-frame co-articulation buffer, thirds-friendly ROI prior).
- `koma_h3/critic/gate_checks.py`, `koma_h3/critic/gate_runner.py`, `koma_h3/runtime/wish_pipeline.py` (`dynamic_action_insert` local highlight-burst exemption, `shot_kind` propagation).
- `koma_h3/satsuei/border_margin_guard.py` (micro-white `232` and bright-cream `185` low-variance edge strips).
- `koma_h3/runtime/h3/h3_workflows.py` (`build_fl2va_workflow(..., extra_loras=...)`).

Tests (clean subprocess isolation for heavy-import checks):
- `tests/test_p2a_continuity_ir_and_critics.py` (435 LOC, 20 tests)
- `tests/test_p1_shot_graph_v3_and_capabilities.py` (222 LOC)
- `tests/test_p1_hybrid_engines_and_compiler.py` (174 LOC)
- `tests/test_p1_anime_vfx_and_h3_adapter.py` (318 LOC)
- `tests/test_p0_story_and_version.py` (155 LOC, `^0\.5\.\d+\.dev0$` parity)

## 3. `R26-p2a-v3-colab` First Live L4 v3 Hybrid 4K Baseline

Original clean-room 5-shot short *Bronze Bell & Frost Blade*, Colab NVIDIA L4 (`22 GB`), `HybridShotGraphCompiler` v3 hybrid lanes:

| Metric | `R26-p2a-v3-colab` (Phase 2A L4 22GB) |
| --- | --- |
| Output master | `3840x2160`, `244f`, `10.17s`, `32.41 MB` |
| Loudness | `-16.2 LUFS / -2.0 dBTP` |
| Full pipeline wall time | `1,204.79s` (warm recheck `63.69s`) |
| `VoxCPM2` 48 kHz voice lock (`guide_only`) | Cross-shot identity lock, `biometric_clones=0`, F0 `242.3 vs 239.1 Hz` |
| Dialogue lip correlation | `S03 +0.483 (0.0ms)`, `S05 +0.404 (125.0ms)` — `2/2` BT.1359 PASS |
| `S02` `fl2va + Anime-Motion-LoRA` | `frozen_ratio=0.0638`, `flow_px=0.807/1.262` |
| `S01` Tier-1 HyperFrames | Native 4K `0 VRAM`, upscaling skipped |
| `S03` Tier-3 `DiegeticSignageSpec` | Crisp 4K text overlay, zero garbled glyphs |
| `S04` `liveportrait_silent` | Post-fix background wall max change `0 px` |
| `Real-CUGAN` 4K | `tile=1024`, `0.210 s/f` |
| `border_guard` | `4/4` clean |
| Honest residual | `S03` (`0.583`) and `S05` (`0.364`) retain light mouth motion on H3 silent breath tail frames (Phase 2B surgical-repair target) |

### Second Direct Look-Review (`< 80 KB` Compressed JPEG Frames)

The deferred Phase 0 review-strip inspection was closed by pulling compressed JPEG frames (`< 80 KB`) and inspecting them directly:
- `S01`: native 4K HyperFrames title/graphic frame is sharp with zero diffusion or upscale smear (`0 VRAM` path confirmed).
- `S02`: `fl2va + Anime-Motion-LoRA` shows real motion (`frozen_ratio=0.0638`, `flow_px=0.807/1.262`) with consistent cel styling.
- `S03`: Tier-3 `DiegeticSignageSpec` overlay glyphs are crisp at 4K with zero garbled faux-text; residual light mouth motion on the silent breath tail (`0.583`) is visible and recorded honestly.
- `S04`: `liveportrait_silent` no longer paints an off-center color bar across the background wall (wall max change `0 px`); the micro-white/bright-cream edge strip on `S04.png` was caught uniquely by the upgraded `border_margin_guard.py` (`232`/`185` thresholds).
- `S05`: dialogue lip lock holds (`+0.404` at `125.0ms`); residual light mouth motion on the silent breath tail (`0.364`) remains.
- `border_guard` reports `4/4` clean across all shots.

## 4. Honest Residual Caveats & Phase 2B (`0.5.3.dev0`) Start Checklist

Residual caveats:
- `S03` (`0.583`) / `S05` (`0.364`) H3 silent breath tail frames still show light mouth motion; keep as the primary Phase 2B surgical-repair target.
- `R26-p2a-v3-colab` is a first live v3 hybrid 4K baseline only; human visual/audio sign-off is still pending before any push, PyPI, or HF release.
- Cloud L4 (`22 GB`) remains primary R&D/render target; local RTX 5060 (`8 GB`) remains offline CPU test and lightweight-check co-processor.

Phase 2B (`0.5.3.dev0`) start checklist:
1. **Non-template 3-stage QD creative brain** under `koma_h3/v3/brain/`.
2. **Playable-script abstract-verb linter**.
3. **Live end-frame VLM `FrameStateReader`** feeding `VisualStateHandover` and `ActionPhysicsSpec`.
4. **Layered surgical repair** (first target: silent breath tail-frame mouth cleanup on dialogue shots such as `S03`/`S05`).
5. **Mode A default two-stage funnel**: `open-koma run "<wish>"` runs `--draft -> --hero` automatically, with optional `--pause-after-draft` for human rough-cut review.
6. **Cross-genre verification**: verify 2 net-new unhardcoded genres end-to-end before Phase 3 (`0.5.4.dev0`) strangler convergence (`56K -> 12-16K LOC`), `stdio MCP` plugin, and 4 original Apache-2.0 templates.

## 5. Prior Phase 0 Dual-GPU Baselines (Historical)

| Metric | `R25-001` (pre-P0 Local 5060) | `R25-001-p0` (P0 Local 5060 8GB) | `R25-001-p0-colab` (P0 Cloud L4 22GB) |
| --- | --- | --- | --- |
| Total wall time | `4,379.1s` (`73.0m`) | `4,288.3s` (`71.5m`, `comfy_starts=1`) | `1,622.41s` (`27.0m`, incl. dual 4K VSR) |
| `ACE-Step 1.5` BGM | reused M2 | reused M2 | `27.848s` (`10,766 MiB`, `-21.79 dBFS`) |
| `NetaYumev4` 7 KFs | `430.25s` (`61.46 s/img`) | `427.31s` (`61.04 s/img`, `7/7 border=False`) | `174.16s` (`24.88 s/img`, `2.45x`) |
| `MiniMax-H3` 7 shots (`a0`) | `1,598.53s` | `1,613.74s` (+3 retries `937.07s`) | `757.89s` (`2.13x`, zero OOM) |
| Warm H3 shot speed / util | silent `170-176s`, dlg `342s` | silent `171-179s`, dlg `341-361s` | silent `69.0s` (`95-96.5%`), dlg `107.1s` (`96.3-96.6%`) |
| `Real-CUGAN` 4K | `p1 fp16`, `392f`: `572.81s` (`1.461 s/f`) | `p1 fp16`, `392f`: `651.98s` (`1.663 s/f`) | `tile=1024`, `477f`: `184.58s` (`0.387 s/f`, `4.30x`) |
| `SeedVR2 3B int8` 4K | not run | not run | `48f`: `554.57s` (`11.554 s/f`, `22,548 MiB`, `lap_f0=206.59`) |
| Loudness (4K) | `-15.6 LUFS / -1.5 dBTP` | `-15.4 LUFS / -1.5 dBTP` | `-16.4 LUFS / -1.9 dBTP` |
| Silent blocks (`S02/03/05/06`) | whisper boosted `+0.7..+3.0 dB` | hard-locked `-42.0 dBFS` (`gain=0.0 dB`) | hard-locked `-42.0 dBFS` (`gain=0.0 dB`) |
| Dialogue lip-sync (`S04`/`S07`) | `r=0.694` / `0.440` (lantern ROI) | `r=0.618` / `0.658` (fixed mouth ROI) | `flow=0.100/0.133`, `av_r=-0.190/-0.273` (no `VoxCPM2` lock) |

Historical caveats resolved in Phase 2A:
- Local `R25-001-p0` retries traced to `S01` soup-splash `lighting_pop_discontinuity` and `S04/S07` uncompensated head-motion `silent_mouth_twitch` are now covered by the Phase 2A critic fixes.
- Garbled faux-text in diffusion frames is addressed by Tier-3 `DiegeticSignageSpec`; the `S04` bright cream bottom strip is caught by the upgraded `border_margin_guard.py`.
- Colab L4 dialogue `S04/S07` lacking `VoxCPM2` audio-guide lock was resolved in `R26-p2a-v3-colab` (`guide_only` lock, `2/2` BT.1359).
- `FlashVSR v1.1` weights remain cached on L4, awaiting upstream Triton/BlockSparse compatibility check against Torch `2.14+cu130`.

## 6. Offline Verification Commands

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B scripts/zero_trust_audit.py --phase 3 --strict
python -X utf8 -B scripts/oss_preflight_audit.py --json
```
