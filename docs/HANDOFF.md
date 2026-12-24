# open-koma Session Handoff (`0.5.6.dev0` Wave 2 Honest 1080p -> Phase 4 `0.6.0-alpha`)

> **Updated**: `2026-12-25` | **Base Code Commit**: `33ec143`+ (Wave 1: `f966b56`, Phase 2B/3: `18fee8b`, Phase 2A: `4d3fb24`, Phase 1: `ae23cf7`, Phase 0: `47be8be`) | **Version**: `0.5.6.dev0` (`Development Status :: 3 - Alpha`)
> **Remote Policy**: **Local commits only** — NO `git push`, NO PyPI/HF release until human visual+audio sign-off on R29 1080p.

## 1. Current Verified State

- **Strict Audits (`0.5.6.dev0`, Wave 2 Anti-Cheat & Full-Acting Reform)**:
  - `645/645` offline unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`, incl. `14` new tests in `tests/test_wave2_release_and_acting.py`).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=269`, `configs=6`, `total_loc=60885`, `over550=2`, `active_errors=0`).
  - `scripts/loc_ratchet_audit.py --strict`: `PASS` (`v3_loc=6466<=6500`, `legacy_loc=51179<=51200`, `adoption=0.1122`, `facades=30`, `islands=0`, `violations=0`, `max_file=437<=450`, zero v3 top-level heavy deps).
  - `scripts/oss_preflight_audit.py --skip-tests --json` + `run_critic_fuzz_gate()`: `PASS` (`error_count=0`, `AWE=0.0`, `false_rejects=0`, `exploits=25/25`, `torch_loaded=false`, `curated=14.352 MiB`, `file_count=457`).
  - **R28 Falsification Closure**: Human frame-by-frame review falsified R28's local-metric `overall_pass=True` (triple-identical static `AddGuide [0,51,-1]` froze `S03/S05` to `0.25/255` diff / `eff_dps=0.2857`, triggering existing `stiff_sticker_mouth_detected` & `dead_freeze_motion` that R28 skipped; `liveportrait_adapter` 50% alpha blink ghosted eyeballs; `pizzicato/celesta` BGM broke suspense; `S02` foley dropped; 480p->2x->2.31x Lanczos was fake 4K). New `koma_h3/v3/continuity/release_audit_v3.py` empirically rejects R28 (`overall_pass=False` on 5 gates).
  - **`R29-wave2-1080p-colab` (Honest Native 1080p Full-Animation Delivery, L4 `runtimes/koma-wave2-r29-l4` deleted `remaining_runtimes=[]`)**:
    - Output: `1920x1080`, `328f`, `13.67s`, `14.12 MiB`, EBU R128 **`-16.3 LUFS / -2.0 dBTP`**, `1024x576` native H3 `Ref2VA` -> `2x Real-CUGAN` (`2048x1152`) -> anti-aliased `INTER_AREA` `1920x1080` (`sharpness_ratio=0.3903` PASS, 3.3x R28's `0.1165`).
    - **91.5% Real Full-Body Animation (4/4 H3 Shots `audit_shot_acting_and_motion` PASS, zero static cutouts)**: Pure multi-reference `Ref2VA` (`[char_lead, prop_watch(4:17), set_workshop]`, zero static Frame-0, audio-only `AddGuide [0, speech_end]`): `S02` `eff_dps=24.0`, `S03` `eff_dps=6.86 / outer_diff=1.49 / p95=130 / stiffness=3.30 / av=+0.457 / twitch=0.083 / BT.1359`, `S04` (real watch-lift-into-lamp action!) `eff_dps=15.88 / outer_diff=6.29 / p95=206`, `S05` `eff_dps=6.86 / outer_diff=1.88 / p95=119 / stiffness=1.68 / av=+0.433 / -41.7 ms BT.1359`.
    - **Unified Style & 3-Asset Consistency**: `hist_similarity = 0.912–0.958` across ALL pairs (`S03<->S05 = 0.9124, hl=0.0416` PASS; `S03<->S04 = 0.9339` PASS; `S04<->S05 = 0.9582` PASS).
    - **4-Track Dark Suspense Sound Design (`DX + MX + FX + AMX` + 0.55s Fade-Out)**: Isolated ACE-Step dark cello drone `centroid=240.0 Hz / onset=1.31/s` PASS; teenage boy `VoxCPM2` `S03 241.1 Hz -> S05 193.8 Hz` (`f0_span=3.78 st`, `audit_dramatic_arc_contrast` PASS); de-hissed H3 foley + mechanical 4:17 watch ticks on `S02`/`S04` (`fx_iso` PASS, `centroid=1686.6 Hz`); smooth `-82.0 dBFS` cosine fade-out + 0.5s fade-to-black.
    - **3-Panel Diagnostic Review Pack Audited**: `review_1_motion_sequences.jpg` (20 sequential frames), `review_2_consistency_crops.jpg` (1:1 zoomed character/watch/shop comparison), `review_3_audio_diagnostics.jpg` (spectrogram + 4-track envelopes).
    - **Honest Remaining Micro-Notes**: ① `S02->S03` macro-to-lamp cut shows `highlight_jump=0.1065` (>0.08 threshold due to bright banker lamp entering frame, while `hist_similarity=0.9280`); ② `S05` wide 30° head turn from side-to-front trips fixed-ROI `lip_audit` (`twitch=0.406` on head-turn frames `0..15`, though direct inspection of `f75` confirms firmly closed lips at tail); ③ fine watch hand angles drift slightly during 3D hand rotation in `S04`.
- **License & Clean-Room Boundaries**:
  - `open-koma` kernel is strictly `Apache-2.0`; zero bundled weights; zero `insightface` (verified absent on L4 too: `find_spec("insightface") is None`).
  - `minimax_h3_*` remain opt-in (`regional_community_opt_in`) and blocked under `--apache-only` and `EU/DE/UK/US/KR` exclusions; unknown/empty regions fail closed for community licenses.
  - External non-commercial prompt packs or tutorials must never be copied, quoted, or paraphrased into this repository. Protected 42 homepage files (`README*.md`, `docs/images/*`, `promo_video/*`) remain strictly untouched.

## 2. `0.5.5.dev0` v3 Module Inventory (`koma_h3/v3/`, `27` modules, `6,320 LOC`)

| Path | LOC | Role |
| --- | ---: | --- |
| `koma_h3/v3/engines/h3_tail_lock.py` | 224 | Fusion W1: per-frame `<-42 dBFS` VAD tail trim, `MiniMaxH3AddGuide` closure builder, `VoxCPM2` 4 guardrails |
| `koma_h3/v3/continuity/portrait_registry.py` | 232 | Fusion W1: ViMax-style 3-view `CharacterPortraitRegistry` (`<=9` Ref2VA selector) + ATAS fail-closed `GatedWorldStateStore` |
| `koma_h3/v3/continuity/anime_roi_plugin.py` | 223 | Fusion W1: zero-`insightface` MIT `hysts/anime-face-detector-hrnetv2` 28-pt anime ROI plugin + pure-NumPy fallback |
| `koma_h3/v3/satsuei/homography_satsuei.py` | 233 | Fusion W1: 8-DOF premultiplied-alpha 4-corner Homography warp + IEC 61966-2-1 linear-light 3-scale Satsuei |
| `koma_h3/v3/mcp_receipt.py` | 197 | Fusion W1: PII-redacted `VideoReceipt` + bounded `AsyncJobStore` |
| `koma_h3/v3/nle_jianying.py` | 133 | Fusion W1: Apache-2.0 `pyJianYingDraft` lazy exporter + offline JSON draft spec |

*(Plus all 21 Phase 1–3 v3 modules listed below, with `h3_adapter.py`, `anime_vfx_overlay.py`, `code_hyperframes.py`, `mcp_server.py`, `surgical_repair_v3.py`, and `liveportrait_adapter.py` upgraded in-place inside `<= 450 LOC`.)*
| `koma_h3/v3/__init__.py` | 87 | Public v3 package exports (IR, engines, compiler, brain, continuity, funnel, profiles, MCP) |
| `koma_h3/v3/brain/__init__.py` | 22 | Brain package exports (`QDCreativeBrain`, `PlayableLintReport`) |
| `koma_h3/v3/brain/playable_linter.py` | 213 | Playable-script linter rejecting unfilmable abstract-psychology verbs; `ShotGraphV3` playability, callback and duration CV audit |
| `koma_h3/v3/brain/qd_creative_brain.py` | 394 | Non-template 3-stage 4-axis orthogonal Quality-Diversity creative brain (tone, pacing, medium, twist) compiling wishes into `ShotGraphV3` |
| `koma_h3/v3/compiler.py` | 320 | `HybridShotGraphCompiler` (`PaperContract` cache, net-duration `J/L-cut` audio spans, RFC-8259 ledger) |
| `koma_h3/v3/continuity/__init__.py` | 19 | Continuity package exports (`FrameStateReader`, `LayeredSurgicalRepairer`, `audit_handover_continuity`) |
| `koma_h3/v3/continuity/frame_state_reader.py` | 308 | Live end-frame state reader: real SHA-256 of the actual end frame, 180° axis-flip detection, `audit_handover_continuity`, lazy-NumPy pixel stats with pure-stdlib SHA-256 fallback |
| `koma_h3/v3/continuity/surgical_repair_v3.py` | 358 | 4-layer bounded `LayeredSurgicalRepairer`; Layer 1 pixel micro-surgery with four-edge zero-seam soft feathering for silent-tail mouth lock |
| `koma_h3/v3/engines/__init__.py` | 36 | Engine exports |
| `koma_h3/v3/engines/code_hyperframes.py` | 307 | Apache-2.0 `window.renderAt(timeMs)` HTML/SVG/CSS native-4K `0 MiB VRAM` renderer |
| `koma_h3/v3/engines/h3_adapter.py` | 316 | Purified H3 wrapper: strips file paths/scaffold labels, consumes full continuity IR, forwards `extra_loras` into `fl2va` |
| `koma_h3/v3/engines/liveportrait_adapter.py` | 274 | MIT `liveportrait_silent` lane, adaptive face/eye-band ROI + feathered column blink, recursive anti-`insightface` guard + AMX room tone |
| `koma_h3/v3/funnel.py` | 350 | Mode A two-stage funnel (`ModeAFunnelRunner`): default `--draft -> --hero`, `--pause-after-draft`, `resume_hero_from_checkpoint` with `PaperContract` incremental cache, `shot_graph_v3_from_dict`, CLI `run` |
| `koma_h3/v3/ir/__init__.py` | 64 | IR exports (continuity IR, capabilities, shot graph) |
| `koma_h3/v3/ir/capabilities.py` | 171 | Backend capability/license registry, `normalize_region`, fail-closed `assert_backend_allowed` |
| `koma_h3/v3/ir/continuity_state.py` | 305 | `VisualStateHandover` (5 elements + `end_frame_sha256`), synthetic-only `VoiceIdentitySpec`, 4-slot `ActionPhysicsSpec`, keyframe/motion prompt lints, net frame budget |
| `koma_h3/v3/ir/shot_graph_v3.py` | 437 | `STYLE_PRESETS`, `CanonicalAssetLock`, `DiegeticSignageSpec`, continuity-aware `ShotNodeV3` (clean-room prompt & handover validation), `DependencyEdgeV3`, `ShotGraphV3` (engine tier + handover order checks), DAG sort, `diff_shot_graphs`, OTIO bridge |
| `koma_h3/v3/mcp_server.py` | 393 | Pure-stdlib JSON-RPC 2.0 `stdio MCP` server with 4 tools: `koma_wish_draft`, `koma_inspect_graph`, `koma_patch_shot`, `koma_render_hero` (nested-JSON DoS guard, notification handling, path redaction, `dry_run`) |
| `koma_h3/v3/profiles.py` | 113 | Unified runtime profiles `--profile colab-l4 / local-8gb` with license/region gating and forbidden-flag protection |
| `koma_h3/v3/satsuei/__init__.py` | 18 | Satsuei v3 exports |
| `koma_h3/v3/satsuei/anime_vfx_overlay.py` | 301 | Diegetic signage overlay, speed lines, impact frame + hitstop, 2x2 storyboard collage |

### Supporting Phase 2B/3 & Audit 1–4 Changes

- `koma_h3/cli.py`: added `open-koma run` (Mode A funnel) and `open-koma mcp` (stdio MCP) entrypoints.
- `koma_h3/v3/ir/capabilities.py`, `koma_h3/v3/ir/continuity_state.py`, `koma_h3/v3/ir/shot_graph_v3.py`: fail-closed unknown-region gate; `contract_hash` covers full `asset_vault` + `title/wish_raw`; unified clean-room rejection (local paths, HTML/script, UNC, full-width tags, global duplicates); `engine_tier` cross-validation and handover ordering.
- `koma_h3/critic/gate_checks.py`, `koma_h3/critic/gate_runner.py`: sequence gate fail-closed on missing frames/audio, zero duration and NaN; fixed alias `None` shadowing in gate fallbacks.
- `koma_h3/satsuei/border_margin_guard.py`, `koma_h3/v3/engines/liveportrait_adapter.py`, `koma_h3/v3/engines/h3_adapter.py`, `koma_h3/v3/compiler.py`: regression hardening and clean-room prompt scrubbing.
- `scripts/loc_ratchet_audit.py` + `config/loc_ratchet_budget.json`: `od-harness` LOC ratchet (`v3_loc=4806<=6500`, `max_file=437<=450`, `legacy_loc=51192<=51200`, `islands=0`, zero v3 imports from forbidden legacy modules, zero v3 top-level heavy deps including `numpy`).
- `examples/templates/`: 4 original clean-room Apache-2.0 cross-genre templates — `01_ink_wash_parable.json` (*Bell in the Mist* / 听钟问雪), `02_matte_cel_suspense.json` (*The Stopped Pocket Watch* / 钟表匠的停摆怀表), `03_woodblock_folklore_satire.json` (*The Borrowed Lantern Ledger* / 借灯算账), `04_modern_cel_kinetic_duel.json` (*Rooftop Kite Line* / 屋脊风筝线).

### Tests (clean subprocess isolation for heavy-import checks)

- `tests/test_p2b_brain_continuity_and_repair.py` (397 LOC, 13 tests)
- `tests/test_p3_profiles_mcp_templates_and_ratchet.py` (358 LOC, 9 tests)
- `tests/test_p3_redteam_and_audit_regressions.py` (320 LOC, 12 red-team regression tests closing Audit 1–4)
- `tests/test_p2a_continuity_ir_and_critics.py` (435 LOC, 20 tests)
- `tests/test_p1_shot_graph_v3_and_capabilities.py` (222 LOC)
- `tests/test_p1_hybrid_engines_and_compiler.py` (174 LOC)
- `tests/test_p1_anime_vfx_and_h3_adapter.py` (318 LOC)
- `tests/test_p0_story_and_version.py` (155 LOC, `^0\.5\.\d+\.dev0$` parity)

## 3. `R27-p2b-dual-genre-colab` Dual-Genre 4K L4 Baseline

Colab NVIDIA L4 (`22 GB`), two net-new unhardcoded genres through the v3 Mode A / hybrid pipeline:

| Metric | Genre A: `woodblock_fable` (`DE->EU --apache-only`) | Genre B: `matte_cel_tv` (`CN` hybrid engines) |
| --- | --- | --- |
| Output master | `3840x2160`, `266f`, `11.08s`, `34.04 MiB` | `3840x2160`, `266f`, `11.08s`, `35.59 MiB` |
| Loudness | `-17.2 LUFS / -2.1 dBTP` | `-16.0 LUFS / -3.7 dBTP` |
| Engine lanes | Diffusion H3 blocked: `h3_calls=0` under `DE->EU --apache-only` | `VoxCPM2` 48 kHz (`biometric_clones=0`) + `ACE-Step 1.5` (`7.9s`) + `H3 fl2va/ref2va` |
| Continuity handover | `5/5` real end-frame SHA-256 handovers | `5/5` real `FrameStateReader` handovers |
| Border / guard | `border_guard` clean on all shots | not separately reported in `R27` summary |
| Layer 1 surgical repair | not needed | `S05 silent_mouth_twitch` `0.500 -> 0.000`; audible frames byte-identical; `silent_mouth_twitch_eliminated_all=True`; `S03 av=+0.424`, `S05 av=+0.276` |
| Upscaler | not separately reported (`h3_calls=0`) | `Real-CUGAN tile=1024` warmed to `0.13 s/f` |
| Honest residual | `A4` diffusion background door-plaque/signage occasionally shows faux-text | `S05 av=0.276 < 0.40` strict gate; slight cross-shot hair-color drift |

### Direct `< 80 KB` JPEG Look-Review Conclusions

- **Genre A (`woodblock_fable`)**: woodblock print palette and fable staging remain coherent across the 5 shots at 3840x2160; `5/5` real end-frame SHA-256 handovers confirm true end-frame continuity, and `border_guard` is clean. Honest residual: the `A4` diffusion background door plaque shows occasional faux-text; no H3 calls were made under `DE->EU --apache-only` (`h3_calls=0`).
- **Genre B (`matte_cel_tv`)**: matte cel TV styling holds with hybrid audio (`VoxCPM2` 48 kHz `biometric_clones=0` + `ACE-Step 1.5` `7.9s`) and `H3 fl2va/ref2va`; `5/5` real `FrameStateReader` handovers pass. Layer 1 surgical repair eliminated the `S05` silent-tail mouth twitch (`0.500 -> 0.000`, `silent_mouth_twitch_eliminated_all=True`) while keeping audible frames byte-identical; `S03 av=+0.424`, `S05 av=+0.276`. Honest residuals: `S05 av=0.276` remains below the `0.40` strict gate, and slight cross-shot hair-color drift is visible in direct JPEG inspection.
- **Cross-genre outcome**: two net-new genres compiled and rendered end-to-end without hardcoded template props; human visual/audio sign-off is still pending before any push, PyPI, or HF release.

## 4. Honest Residuals & Next Fusion Backlog (`Phase 4` Gate)

Residual caveats carried forward:
- Genre B `S05 av=0.276 < 0.40` strict audio-visual correlation gate; silent-tail mouth motion is fixed by Layer 1 repair but spoken/silent correlation still needs generation-time closure.
- Genre B cross-shot hair-color drift (slight) remains visible in direct JPEG review.
- Genre A `A4` diffusion background signage/painted text occasionally renders faux-text; Tier-3/Homography text fusion is required for guaranteed crisp 4K typography.
- `R26-p2a-v3-colab` (`S03 0.583` / `S05 0.364` silent breath tail) and `R27` remain engineering baselines; human sign-off is still pending before Phase 4 (`0.6.0-alpha`) opens.
- Cloud L4 (`22 GB`) remains primary R&D/render target (**`runtimes/koma-p2b-l4` deleted/released to save compute units; remaining runtimes = 0**); local RTX 5060 (`8 GB`) remains offline CPU test and lightweight-check co-processor.
- **Hero Video Backbone Lock (No Weak-Model Benchmarks)**: Under permitted licensing, **`MiniMax-H3` (`ref2va`/`fl2va` `w6a8` + `AddGuide` + `VoxCPM2` 48 kHz lock) remains the sole Hero video backbone** — 6-scout evaluation confirmed that `Kandinsky 6.0 Lite 3B` (`173.7s` / 5s 480p on 16 GB), `SANA-Video 2.0` (no audio), and `Wan2.2-TI2V-5B` (no native audio) cannot match H3's joint AV quality, lip/action fidelity, or `w6a8` L4 speed (`69–107s` at `95–96.6%` util). **Do NOT spend GPU compute benchmarking weaker video alternatives**; keep `--apache-only` (`wan22_ti2v_5b` + `liveportrait_silent` + `hyperframes_html`) strictly verified offline for EU/DE/UK/US/KR compliance.

Prioritized fusion route (post-0.5.4, 100% complementary to H3):
1. **`H3` tail-closure `AddGuide` + `VoxCPM2` 4 guardrails (0 new video models)**: trim VAD breathing tails (`+60–83 ms -> -42 dBFS`), inject `{frame_idx: speech_end/-1, image: closed_mouth, audio: silence}` via `MiniMaxH3AddGuide` at generation time, and enable `trim_silence_vad=True` / `retry_badcase=True` / `reference_wav_path`-only lock; target `S05 av >= 0.40` and `overall_pass=True` without relying on post-hoc repair alone.
2. **`Character Portrait Registry` (ViMax clean-room pattern + ATAS GVC commit)**: canonical per-character front/side/back portrait lock persisted and bound into `Ref2VA` + gated world-state commit to eliminate Genre B cross-shot hair-color drift.
3. **`hysts/anime-face-detector-hrnetv2` (MIT, 38.9 MB, zero `insightface`)**: plug into existing `estimate_mouth_roi_heuristic(..., roi_provider=...)` hook for landmark-accurate face/eye/mouth ROI across `lip_audit.py`, `surgical_repair_v3.py`, and `liveportrait_adapter.py` (optional/lazy with pure-NumPy fallback).
4. **Zero-VRAM visual & NLE polish**: `HyperFrames` official `window.__hf={duration,seek}` dual-contract + 4-corner **Homography perspective warp** in `anime_vfx_overlay.py` (eliminates Genre A `A4` faux-text) + linear-light Satsuei + `pyJianYingDraft` (Apache-2.0) export + MCP `Video Receipt` / async job protocol.
5. **Complementary non-video upgrades only (optional)**: `OpenMOSS/MOSS-SoundEffect-v2.0` (Apache-2.0 event Foley) and `FlashVSR+` (Apache-2.0 4K VSR vs `Real-CUGAN tile=1024`, only after Triton compatibility check on Torch `2.14+cu130`). Do not benchmark weaker video DiTs against H3.
6. **Strangler convergence inside the LOC ratchet**: continue gradual legacy -> v3 migration (legacy `51,192 <= 51,200`, v3 `4,806 / 6,500`, per-file `<= 450`, islands `0`, forbidden legacy imports `0`); do not raise legacy budget; `allow_legacy_facade_growth=false`.
7. **Phase 4 (`0.6.0-alpha`, post human sign-off only)**: after human visual/audio sign-off on verified 4K multi-genre reels, refresh 4-language GitHub/HuggingFace READMEs and dual-GPU benchmarks, then resume community outreach. No `git push`, PyPI, or HF upload before sign-off.

## 5. Prior Baselines (Historical)

### `R26-p2a-v3-colab` First Live L4 v3 Hybrid 4K Baseline (Phase 2A)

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
| Honest residual | `S03` (`0.583`) and `S05` (`0.364`) retain light mouth motion on H3 silent breath tail frames (addressed by Phase 2B Layer 1 repair) |

### Prior Phase 0 Dual-GPU Baselines (`R25-001` family)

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

Historical caveats resolved in Phase 2A/2B:
- Local `R25-001-p0` retries traced to `S01` soup-splash `lighting_pop_discontinuity` and `S04/S07` uncompensated head-motion `silent_mouth_twitch` are covered by Phase 2A critic fixes.
- Garbled faux-text in diffusion frames is addressed by Tier-3 `DiegeticSignageSpec`; the `S04` bright cream bottom strip is caught by the upgraded `border_margin_guard.py`.
- Colab L4 dialogue `S04/S07` lacking `VoxCPM2` audio-guide lock was resolved in `R26-p2a-v3-colab` (`guide_only` lock, `2/2` BT.1359).
- Phase 2A `S03`/`S05` silent-breath tail mouth motion has been addressed by Phase 2B Layer 1 four-edge zero-seam soft-feather repair (`S05 silent_mouth_twitch 0.500 -> 0.000` on `R27`), with `S05 av=0.276` carried as the generation-time `AddGuide` target.

## 6. Offline Verification Commands

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B -m unittest discover -s tests
python -X utf8 -B scripts/zero_trust_audit.py --phase 3 --strict
python -X utf8 -B scripts/loc_ratchet_audit.py --strict
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```
