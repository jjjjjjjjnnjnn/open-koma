# open-koma Session Handoff (`0.5.1.dev0` -> Phase 2A `0.5.2.dev0`)

> **Updated**: `2026-12-24` | **Base Code Commit**: `ae23cf7` (Phase 0: `47be8be`) | **Version**: `0.5.1.dev0` (`Development Status :: 3 - Alpha`)
> **Remote Policy**: **Local commits only** — NO `git push`, NO PyPI/HF release until new cross-genre 4K renders pass human review.

## 1. Current Verified State

- **Strict Audits (`ae23cf7`)**:
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=251`, `configs=5`, `total_loc=56046`, `over550=2`, `active_errors=0`)
  - `scripts/oss_preflight_audit.py --json`: `PASS` (`file_count=427`, `binary_count=0`, `curated_binary_mib=14.352`, `Ran 553 tests in 170.293s`, `awe=0.0`, `false_rejects=0`, `exploits_caught=25/25`, `torch_loaded=false`, `error_count=0`)
  - Dual cross-genre E2E (`ramen_p1` + `myth_p1 --apache-only DE`): verified zero H3 dispatch in `DE` under `--apache-only` and selective `PaperContract` caching.
- **License & Clean-Room Boundaries**:
  - `open-koma` kernel is strictly `Apache-2.0`; zero bundled weights; zero `insightface`.
  - `minimax_h3_*` remain opt-in (`regional_community_opt_in`) and blocked under `--apache-only` and `EU/DE/UK/US/KR` exclusions.
  - External non-commercial prompt packs or tutorials must never be copied, quoted, or paraphrased into this repository. Only original clean-room data structures and filmmaking engineering contracts belong in `koma_h3/v3/`.

## 2. Phase 1 Strangler Core Inventory (`koma_h3/v3/`, `11` modules, `2,018 LOC`)

| Path | LOC | Role |
| --- | ---: | --- |
| `koma_h3/v3/__init__.py` | 38 | Public v3 package exports |
| `koma_h3/v3/ir/__init__.py` | 50 | IR exports |
| `koma_h3/v3/ir/capabilities.py` | 136 | Backend capability/license registry, `normalize_region`, `assert_backend_allowed` |
| `koma_h3/v3/ir/shot_graph_v3.py` | 390 | `STYLE_PRESETS`, `CanonicalAssetLock`, `DiegeticSignageSpec`, `ShotNodeV3`, `DependencyEdgeV3`, `ShotGraphV3`, DAG sort, `diff_shot_graphs`, OTIO bridge |
| `koma_h3/v3/engines/__init__.py` | 36 | Engine exports |
| `koma_h3/v3/engines/code_hyperframes.py` | 307 | Apache-2.0 `window.renderAt(timeMs)` HTML/SVG/CSS native-4K `0 MiB VRAM` renderer |
| `koma_h3/v3/engines/liveportrait_adapter.py` | 221 | MIT `liveportrait_silent` lane + recursive anti-`insightface` guard + AMX room tone |
| `koma_h3/v3/engines/h3_adapter.py` | 220 | Strangler wrapper around `h3_prompt.py` / `h3_shot_router.py` / `h3_workflows.py` |
| `koma_h3/v3/satsuei/__init__.py` | 18 | Satsuei v3 exports |
| `koma_h3/v3/satsuei/anime_vfx_overlay.py` | 301 | Diegetic signage overlay, speed lines, impact frame + hitstop, 2x2 storyboard collage |
| `koma_h3/v3/compiler.py` | 301 | `HybridShotGraphCompiler` (`PaperContract` cache, `J/L-cut` audio spans, RFC-8259 ledger) |

Tests (clean subprocess isolation for heavy-import checks):
- `tests/test_p1_shot_graph_v3_and_capabilities.py` (222 LOC)
- `tests/test_p1_hybrid_engines_and_compiler.py` (174 LOC)
- `tests/test_p1_anime_vfx_and_h3_adapter.py` (176 LOC)
- `tests/test_p0_story_and_version.py` (updated for `^0\.5\.\d+\.dev0$` parity)

## 3. Dual-GPU Phase 0 Measured Baselines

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

Honest residual caveats:
- Local `R25-001-p0` triggered 3 retries (`S01` soup-splash `lighting_pop_discontinuity` `83.3 vs 24.0`; `S04/S07` `silent_mouth_twitch` from uncompensated head movement in tail silent frames).
- Garbled faux-text still appeared on lanterns/posters in diffusion frames (motivating `DiegeticSignageSpec` Tier-3 overlays); `S04` retained a bright cream bottom strip (`mean=195.7-199.7`).
- Colab L4 `S04/S07` require `VoxCPM2` 48 kHz audio-guide lock before trusting dialogue quality.
- `FlashVSR v1.1` weights are cached on L4, awaiting upstream Triton/BlockSparse compatibility check against Torch `2.14+cu130`.
- Colab L4 `colab_review_strip.png` was not visually inspected in the prior session due to RPC timeout; pull a compressed JPEG (`< 80 KB`) in Phase 2A.

## 4. Approved Phase 2A (`0.5.2.dev0`) Execution Checklist

Approved design choices:
- **Two-stage funnel (`Mode A`)**: `open-koma run "<wish>"` runs `--draft -> --hero` automatically by default; provide `--pause-after-draft` for optional human rough-cut review.
- **Compute split**: Cloud Colab L4 (`22 GB`) is primary R&D and render target; local RTX 5060 (`8 GB`) is co-processor for offline CPU tests and lightweight checks.

Implementation tasks:
1. **Clean-room director IR upgrades** (`koma_h3/v3/ir/shot_graph_v3.py`, new `koma_h3/v3/ir/continuity_state.py`, each `<= 450 LOC`):
   - Add `VisualStateHandover` (5-item live end-frame continuity: screen left/right & depth plane, body support, eye-line target, prop state, residual environment effect).
   - Add `VoiceIdentitySpec` (fixed voiceprint descriptor vs mutable performance/acoustic state).
   - Split `keyframe_instant_prompt` (single instant, lint blocks camera-motion/duration verbs) vs `motion_process_prompt` (temporal action, lint blocks file paths/internal tags).
   - Add `ActionPhysicsSpec` (windup, contact point, environment consequence, recovery balance).
   - Add `trim_head_frames`, `trim_tail_frames`, `listener_silent_action`, `end_state_ongoing_motion`, and `continuity_ambient_bed`.
2. **Purify `koma_h3/v3/engines/h3_adapter.py`**:
   - Remove internal file paths (`refs/...png`) and scaffold prefixes (`Blocking geometry:`) from diffusion prompt body.
   - Forward `extra_loras` into `build_fl2va_workflow` (resolving deferred red-team note).
3. **Fix 3 Phase 0 critic gaps**:
   - `silent_mouth_twitch`: add global head-motion optical-flow compensation so tail breathing/nods do not trigger false retries.
   - `lighting_pop_discontinuity`: exempt local highlight bursts on `dynamic_action_insert` shots.
   - `border_guard`: detect bright cream/white low-variance horizontal edge strips (`S04` bottom-edge case).
4. **First Live Cloud L4 v3 Hybrid 4K Run**:
   - Wire `VoxCPM2` 48 kHz audio-guide lock into L4 `MiniMax-H3 w6a8` dialogue shots (target `mouth_av_r >= +0.25`).
   - Run `HybridShotGraphCompiler` live: `Tier-1 HyperFrames 4K` + `Tier-3 DiegeticSignageSpec` + `liveportrait_silent` + `MiniMax-H3 w6a8` + `ACE-Step 1.5` global BGM + `Real-CUGAN tile=1024`.
   - Pull compressed JPEG review frames (`< 80 KB`) for direct visual inspection.
5. **Subsequent Phases (summary)**:
   - **Phase 2B (`0.5.3.dev0`)**: 3-stage QD creative brain (`koma_h3/v3/brain/`), playable-script abstract-verb linter, live end-frame VLM `FrameStateReader`, layered surgical repair, Mode A `--draft -> --hero` with `--pause-after-draft`.
   - **Phase 3 (`0.5.4.dev0`)**: `56K -> 12-16K LOC` strangler convergence + LOC ratchet, lightweight `stdio MCP` plugin, 4 original Apache-2.0 templates in `examples/templates/`, unified `--profile colab-l4 / local-8gb`.
   - **Phase 4 (`0.6.0-alpha`)**: After human sign-off on new cross-genre 4K renders, refresh 4-language READMEs and resume community outreach.

## 5. Offline Verification Commands

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B scripts/zero_trust_audit.py --phase 3 --strict
python -X utf8 -B scripts/oss_preflight_audit.py --json
```
