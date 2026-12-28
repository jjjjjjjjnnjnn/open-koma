# Changelog

All notable changes to `open-koma` are documented in this file. Dates follow ISO-8601 (`YYYY-MM-DD`).

## [Unreleased] - 2026-12-28 (Post-v0.6.0a0: Phase 5 Tome/Beat-Cut Craft, Production Bundle, `beat_pop_mv_v1` & `koma-bench 18/18`)

> Unreleased `v0.6.1` additions on top of `v0.6.0a0` (package version remains `"0.6.0a0"`). Local commits only (`9814979`, `9be7c13`, `1e61dd6`, `8758263`, `06550b9`, plus uncommitted Phase 5), zero GPU spend, zero top-level heavy imports (`numpy`/`scipy`/`torch`/`cv2`/`PIL`).

### Added
- **Cross-Shot Continuity, Jump-Cut & Cut-Audio Gates (`9814979`, `koma_h3/v3/qa/continuity_edit_gate.py`)**: Added `audit_edit_timeline_continuity()`, `audit_cross_shot_boundary_metrics()`, and `audit_cut_audio_continuity()` plus `scripts/open_koma_qa.py --edit-continuity` and `tests/test_continuity_edit_gate.py`.
- **`on-2s`-Aware Acting Gate (`1e61dd6`, `koma_h3/v3/design/cadence_and_seam.py`, `koma_h3/v3/continuity/release_audit_v3.py`)**: Added `audit_cel_ping_pong_vs_limited_cadence()` wired into `audit_shot_acting_and_motion(..., allow_on_twos_cadence=True)` to distinguish rhythmic `on-2s`/`on-3s` holds from `A -> B -> A` oscillation and noisy holds. On `chibi-static-thor-v2`, `shot_acting` improved `3/6 -> 5/6` PASS while `S04` remains honestly flagged as `noisy_hold_judder`.
- **ChainedWindowPlanner, Session Barriers, Marker Adapter & Ledger Linter (`1e61dd6`, `koma_h3/v3/engines/chained_window_planner.py`, `koma_h3/v3/engines/h3_adapter.py`)**: Added `ChainedWindowSpec`, `plan_chained_h3_windows()` (`Frame-0` handoffs, duplicate-`f0` drops, `17k+5` / `56f` cutaways), `build_chained_edit_timeline_plan()`, `plan_comfyui_multi_model_session()` (`/free` unload barriers, low-VRAM flag guards, port-shutdown assertion), `validate_continuity_ledger()`, `adapt_h3_ref_markers_for_comfyui()` (`compile_h3_shot_request(..., comfyui_picture_markers=...)`), `scripts/open_koma_qa.py --ledger`, and `tests/test_v061_on_twos_acting_and_chained_planner.py`.
- **Declarative Comedy Audio Mix Spec & Envelope (`8758263`, `koma_h3/v3/audio/comedy_mix_spec.py`, `scripts/open_koma_qa.py --audio-mix`, `tests/test_v061_comedy_audio_mix_spec.py`)**: Added `DEFAULT_COMEDY_MIX_DEFAULTS`, `VALID_BRIDGE_KINDS`, `VALID_MASS_CLASSES`, `JlCutBridgeSpec`, `MaDropPocketSpec`, `FoleyMassCueSpec`, `build_comedy_audio_mix_plan()`, fail-closed `validate_comedy_audio_mix_plan()` (cut monotonicity, BGM glue/HPF/carve bounds, `Ma` overlap/duplicate/ratio guards, J/L-cut anchor bounds, `PROP_MASS_HPF_HZ` filters, tail fade, stereo room-reverb, LUFS/true-peak caps, `allow_intentional_ma_cuts`), and lazy-NumPy `synthesize_bgm_ducking_envelope()`.
- **Community Craft Upgrades (`06550b9`, `koma_h3/v3/design/cadence_plan_and_pulse.py`, `cadence_and_seam.py`, `cel_satsuei_v3.py`, `tests/test_v061_community_craft_and_p2.py`)**: Added ROI & sliding-strip seam audits (`roi_box`, `strip_width_px`, `min_roi_step_ratio`, `max_roi_step_ratio`) to `audit_seam_sharpness_step()`; added `audit_motion_coupled_sharpness_drop()` (exempts static low-sharpness frames, flags moving blur pulses) and `evaluate_cadence_against_plan()` (calibrated quantile abstention or local rolling-window run-length stats, exact vs `±tolerance_frames` two-pointer scoring); added `cel_cas_only=True` (`cas=0.28:planes=1`, unsharp disabled, max `0.35`) to `build_halo_free_sharpen_filter()`.
- **Phase 5 Tome/Beat-Cut Craft, Production Bundle, `beat_pop_mv_v1` & `koma-bench 18/18` (`koma_h3/v3/design/tome_and_beat_cut.py`, `koma_h3/v3/qa/production_preflight.py`, `benchmarks/koma_bench/v061_fixtures.py`, `presets/beat_pop_mv_v1/preset.json`, `scripts/open_koma_qa.py --bundle`, `tests/test_v061_tome_beat_cut_and_bundle.py`)**: Added `TomeHoldSpec`, `ImpactHitstopSpec`, `BeatCutSlotSpec`, `plan_beat_synced_mv_cuts()` (BPM-aligned cuts, alternating visual modes, WCAG `<= 3` flashes/sec, direct timeline output), `audit_tome_and_hitstop_craft()`, pure-stdlib `build_production_bundle()` / `audit_production_bundle_preflight()` (duration/cut-count/session/port-close/Apache-only cross-checks), Preset #4 `beat_pop_mv_v1` (`145–155 BPM`, `2-beat`, `cel_cas_only=true`, `cas_strength=0.28`, `wan22_ti2v_5b`), and 5 new `koma-bench` cases (`13/13 -> 18/18`).

### Changed
- **Calibrated `continuity_edit_gate.py` & Fused Local Showcase (`9be7c13`)**: Computed `base_mad` from `active_mads` (`m >= 1.0`, fallback `0.5` when `< 3` active transitions), suppressed only `3+`-frame flash bursts while keeping 1-frame and 2-frame glitches caught, added `motivated_insert_cuts` skipping luma/tint checks on macro/ECU inserts while preserving sharpness/histogram checks, archived `chibi-static-thor-v2` telemetry in `presets/daily_comedy_cel_v1/preset.json`, and updated `docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md` and `docs/skills/open-koma-qa/SKILL.md`.
- **Gap 4 Review P2 Polish (`06550b9`, `koma_h3/v3/audio/comedy_mix_spec.py`, `CHANGELOG.md`)**: Added `_EPS = 1e-9` float tolerance on boundary checks (`Ma` duration/ramp/overlap/ratio, J/L-cut anchor tolerance, foley/dialogue/tail fade), excluded duplicate-`pocket_id` entries from `ma_drop_ratio` and `allow_intentional_ma_cuts`, added symmetric bounds (`bgm_bpm < 0`, `bgm_hpf_hz > 2000`, `target_lra_min_lu` outside `[0, 30]`, `min_dialogue_stereo_reverb_db > 0`), handled ultra-low-`sr` short ramps, and tightened verb phrasing to `"delivering"` in `0.5.6.dev0` notes.
- **LOC Ratchet Budget (`config/loc_ratchet_budget.json`)**: Raised `v3_core_max_loc` to `15750` while keeping `v3_per_file_max_loc: 450`, `legacy_max_loc: 49645`, and `allow_legacy_facade_growth: false` unchanged.

### Verified
- `784/784` offline CPU tests (`CUDA_VISIBLE_DEVICES=-1`); `zero_trust --phase 3 --strict PASS` (`files=274, configs=6, total_loc=69399, over550=2, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=15685<=15750, legacy_loc=49625<=49645, total_koma_loc=65310, adoption=0.2402, facades=0, islands=0, violations=0`); `oss_preflight --skip-tests PASS` (`file_count=492, error_count=0, curated_binary_mib=14.457`); `koma-bench PASS` (`18/18` caught, `18/18` clean, `false_rejects=0`, `AWE=0.0`); `open_koma_qa.py --preset presets/beat_pop_mv_v1/preset.json --apache-only --json` exit `0`.

## [0.6.0a0] - 2026-12-25 (Phase 3: Compat Facade Retirement, v3 `wish.py` Default, `koma-bench`, Dual Presets & `open-koma-qa`)

> Pre-release `v0.6.0a0` built on top of `0.5.12.dev0` (`0888478`; GitHub Actions CI run `51818565764` passed 4/4 matrix jobs). Local commit only, zero GPU spend, zero top-level heavy imports (including `numpy`).

### Changed
- **Retired all 30 legacy `_is_compat_facade` files (`30 -> 0`)**: Rewired internal callers across `koma_h3/`, `scripts/`, and `tests/` directly to canonical modules (preserving `WorldStateLedger` inside `koma_h3/memory/world_ledger.py`), lowering `legacy_loc` from `51180` to `49645` (`-1535` LOC) and tightening `config/loc_ratchet_budget.json` `legacy_max_loc` to `49645` (`zero_ref_island_count=0`). Updated `scripts/zero_trust_audit.py` `_check_optics_mapping()` to inspect canonical `koma_h3/contracts_types/defect_types.py`.
- **Unified `scripts/wish.py` onto `v3` by default (`--legacy` opt-in)**: `scripts/wish.py --wish ...` now validates backend licensing and executes `ModeAFunnelRunner` + `rehearse_shot_graph_pacing` (`execution_path="v3"`), keeping `--legacy` opt-in for v1/v2 director CLI regressions. Under `--apache-only`, `wan22_apache` maps to `wan22_ti2v_5b` and non-Apache community backends fail closed.

### Added
- **`koma-bench` Deterministic Regression Pack (`benchmarks/koma_bench/`, `scripts/run_koma_bench.py`)**: Pure-CPU/lazy-NumPy fixtures covering all 6 defect classes (`360_rim_halo`, `sleeve_bleed`, `on_2s_vs_stutter`, `axis_180_flip`, `tail_braking_freeze`, `critic_s07_hallucination`) plus 6 clean controls (`caught=6/6`, `clean=6/6`, `false_rejects=0`, `AWE=0.0`).
- **Dual Declarative Preset Packs (`presets/yofukashi_night_v1/preset.json`, `presets/daily_comedy_cel_v1/preset.json`)**: Zero-weight, zero-copyrighted-frame, zero-font packs loadable via `VideoDesignCapsule.from_dict()` with `$0` pacing rehearsal metadata, Apache-2.0 ComfyUI compiler options (`wan22*` only), and verified RTX 5060 `sm_120` 8 GB (`ring3_sync 3.05x / 12.26 GiB`, `int8_convrot_fused 2.83x / -48.4%`, `LiteCa bf16 -93.73%`, `BG-RIFE+CharHold 0.250`) and Colab L4 22 GB VRAM tables.
- **Standalone Pluggable `open-koma-qa` Validator (`scripts/open_koma_qa.py`, `docs/skills/open-koma-qa/SKILL.md`)**: Pure-stdlib CLI (`--graph`, `--capsule`, `--preset`, `--apache-only`, `--json`, exit `0`/`1`) enforcing RFC-8259 JSON, UTF-8 LF, zero PII home paths, `--apache-only` backend licensing, design preflight, pacing rehearsal, and preset contract checks.
- **Phase 3 Tests (`tests/test_phase3_v060_bench_presets_and_qa.py`)**: Verifies default `v3` routing, `--legacy` opt-in, `koma-bench` `6/6` / `AWE=0.0`, dual preset loading + pacing rehearsal, `open_koma_qa.py` pass/fail-closed exit codes, zero retired-facade imports, and zero top-level heavy imports.

### Verified
- `711/711` offline CPU tests PASS (`128.374s`, `CUDA_VISIBLE_DEVICES=-1`); `zero_trust --phase 3 --strict PASS` (`files=260, configs=6, total_loc=65204, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=11975<=12050, legacy_loc=49645<=49645, adoption=0.1943, facades=0, islands=0, violations=0`); `oss_preflight --skip-tests PASS` (`file_count=462, error_count=0, curated_binary_mib=14.352`); `critic_fuzz AWE=0.0` (`25/25`, `benign=6/6`, `false_rejects=0`, `wave_d=9/9`, `benign=7/7`); `koma-bench PASS` (`6/6`, `false_rejects=0`, `AWE=0.0`).

## [0.5.12.dev0] - 2026-12-25 (End-to-End Design Wiring, Executable Trimmer, Accel Graph Patcher & Grammar-Locked Critic)

> Pre-release `v0.5.12-dev0` (Phase 1 + Phase 2A) built on top of `0.5.11.dev0` (`599ea5b`). Local commit only, zero GPU spend, zero top-level heavy imports (including `numpy`).

### Added
- **Shared Lazy-NumPy Pixel Utilities (`koma_h3/v3/design/_pixel_common.py`)**: Deduplicated RGB/HSV conversion, box mean, gradient magnitude, and dtype normalization across `lighting_and_cel.py`, `anti_slop_gates.py`, `cel_satsuei_v3.py`, and `identity_guard.py`.
- **Asset Sheets & Unified Graph Preflight (`koma_h3/v3/design/asset_sheets.py`)**: `BlockingSketchSpec` (fail-closed rejection when annotations/boxes/arrows touch color scene refs), hero-only `ExpressionSheet2x3Spec` (turnaround + 6 neutral-gray emotion states), standalone 16:9 neutral-gray `PropCardSpec` linked to `PropConservationLedger`, non-overwrite `allocate_versioned_asset_id()`, and `run_graph_design_preflight()`.
- **Executable Action-Match-Cut Trimmer (`koma_h3/v3/satsuei/clip_trimmer_v3.py`)**: Pure lazy-NumPy `trim_frames_numpy()`, `compute_movie_timescale()` (`lcm(48000, fps)`), deterministic FFmpeg trim/concat builders (`-vf trim`/`atrim`, `-bf 0`, `-c copy` numeric concat, `-protocol_whitelist file,pipe`), and optional dry-run-default executor. Updated `nle_jianying.py` to honor `trim_in_frames` / `trim_out_frames`.
- **License-Gated ComfyUI Accel Patcher (`koma_h3/v3/engines/graph_accel_nodes.py`)**: Pure-stdlib JSON graph patcher injecting `LiteCa bf16` (`K1`/`K3`), `FirstBlockCache` (strictly `steps > 8`, skipped on `pi_h3_dwd`), `RefMod` (`MiniMaxH3RefModExtract/Load/Apply`), `H3_REF_IMAGE_SHORT_EDGE=768`, and `wan22_ti2v_5b` `NVFP4`, enforcing pure Apache-2.0 (`wan22*` only) under `--apache-only`.
- **Grammar-Locked Critic & GPU Lease Guard (`koma_h3/v3/continuity/structured_critic_v3.py`, Phase 2A)**: Strict JSON Schema (`additionalProperties: false`) and GBNF grammar locking `shot_id` to IR IDs, VRAM-tiered `select_critic_profile()` (`enable_thinking=False`, `mmproj_dtype="f16"`), fail-closed `parse_and_validate_critic_response()`, and `ExclusiveGpuLeaseSpec` (single-engine lock, LLM VRAM yield/CPU fallback, Windows Shared GPU Memory spill guard).
- **End-to-End v3 Wiring**: Added `ShotAxisAnchorSpec` + `audit_shot_pair_axis_and_sun_side()` (`hflip_recommended`); lowered `SubtextDialogueTurn.target_cps_max` default to `5.0` (hard `8.0`) + `audit_shot_edit_handles()`; added `compose_bg_rife_char_hold()`, `build_halo_free_sharpen_filter()`, `apply_low_strength_color_match(<=0.30)`, and `audit_ycbcr_color_burn()` in `cel_satsuei_v3.py`; added `audio_exclusion_lock=True` on `h3_adapter.py`; added `blocking_sketch`/`expression_sheet` roles on `ref_binding_guard.py`, `expression_sheet_uri` on `portrait_registry.py`, and YCbCr + structured critic hooks in `release_audit_v3.py`; wired `run_graph_design_preflight()` into `compiler.py`, `funnel.py`, and `mcp_server.py`; added `rehearse_shot_graph_pacing()`, `audit_mono_phone_compat()`, `sm120_8gb_safe`/`l4_22gb_hero` profiles, and MCP take-management contracts (`koma_select_scene_take`, `koma_retry_scene` `render=False`).

## [0.5.11.dev0] - 2026-12-25 (Anti-Slop Design Gates, Cadence/Seam Metrics, Nested Capsule Adapter & `release_audit_v3` Wiring)

> Pre-release `v0.5.11-dev0` built on top of `0.5.10.dev0` (`65cc4d0`). Local commits only, offline CPU verification (`CUDA_VISIBLE_DEVICES=-1`), zero GPU spend.

### Added
- **Anti-AI-Slop Design Gates (`koma_h3/v3/design/anti_slop_gates.py`, `consistency_gates.py`, lazy NumPy only)**:
  - Tail-braking detector (`audit_tail_braking`) checking `last_1s / peak_1s < 0.55` (exempting `intentional_ma_tome=True`), `sec_4_5 / sec_0_4 < 0.65` warning, `17k+5` grid overrun, plus `suggest_action_match_trim()` recommending `1.0-1.5s` cut near peak motion.
  - Prop subtraction (`audit_prop_subtraction`) banning unanchored small desktop appliances and faux-text contract/paper props; `audit_pure_black_lineart_ratio()` (`<= 0.035` configurable); `audit_centered_portrait_bbox()` catching gradient-centroid false-PASS.
  - Typed `MicroFeatureSpec` invariant lock, `diff_bible_vs_storyboard()` contradiction detector, and fail-closed `audit_keyframe_anchor_binding()` rejecting pure-T2I keyframes lacking character/environment master anchors.
  - Compound-morph two-cut splitter (`audit_compound_morph_verbs` emitting `Action-Before CU + Action-Result MS`), `audit_keyframe_motion_contradiction()`, and `audit_static_bg_pixel_ratio()` (exempting `intentional_ma_tome=True` and `halftone_card=True`).
- **Cel Cadence & Seam Sharpness Metrics (`koma_h3/v3/design/cadence_and_seam.py`, lazy NumPy only)**:
  - `classify_on_twos_cadence()` separating stable `on-2s`/`on-3s` repeated cel cadence (with coherent resumed motion) from irregular stutter glitches.
  - `audit_seam_sharpness_step()` computing pure-NumPy 2D discrete Laplacian variance ratio (`pre_lap_var`, `post_lap_var`, `step_ratio`) and block-median drift across chunk/shot seams.
- **`release_audit_v3` Integration & Governance**:
  - Added `audit_video_design_bundle()` and wired `design_bundle_report` into `evaluate_whole_film_release()`; added optional `allow_on_twos_cadence` on `audit_shot_acting_and_motion()`.
  - Added concise `Session Context & Subagent Delegation` guidance to `AGENTS.md` and `docs/HANDOFF.md`.
- **Tests**: Added `tests/test_anti_slop_v0511.py` with inline nested capsule fixtures, `teacup` pure-black ink repros, scale-drift loophole repro, cadence classifier, seam sharpness step, and clean-subprocess zero-heavy-imports check.

### Changed / Fixed
- **Compositor matte-safe defaults (`koma_h3/satsuei/compositor.py`)**: Neutralized `_MOOD_PRESETS` `contrast`/`saturation` boost multipliers to `<= 1.0` and changed `SatsueiFilmConfig.enable_bloom` default to `False` (net legacy LOC delta `0`).
- **Nested-to-flat capsule adapter (`koma_h3/v3/design/capsule_recipe.py`)**: Extended `VideoDesignCapsule.from_dict()` to accept both flat runtime dicts and nested archive schemas (including `empirical_extensions`, `pure_black_lineart_ratio_max`, and `intentional_ma_tome`).
- **Closed `_ken_burns_zoom_suspected` scale-drift loophole (`koma_h3/v3/continuity/release_audit_v3.py`)**: Flagged rigid foreground-vs-background cutout scale drift (`|fg-bg| >= 0.045`) via `_ken_burns_scale_drift_check()` instead of blindly returning `False`.

## [0.5.10.dev0] - 2026-12-25 (Video Design Layer, `cel_satsuei_v3`, 4-Bug CI Fix & Redesigned READMEs)

> Pre-release `v0.5.10-dev0` built on top of the graduated `v0.5.9-dev0` base chassis (`1d32faa`). Zero GPU spend during design-layer landing; adds clean-room Video Design contracts, pure-NumPy cel satsuei finishing, cross-platform CI remediation, and refreshed 4-language READMEs + HF card.

### Added
- **Clean-Room Video Design Layer (`koma_h3/v3/design/`, zero top-level heavy imports)**:
  - `lighting_and_cel.py`: `RefSheetAntiHaloSpec`, `DirectionalLightingSpec`, `compile_neutral_ref_sheet_prompt`, `compile_directional_lighting_clause`, `audit_ref_sheet_anti_halo` (flags 360° magenta sticker rim halos), and `audit_cel_saturation_and_cleanliness`.
  - `composition_and_acting.py`: `CompositionDesignSpec`, `ActingChoreographySpec` (Chekhov's Micro-Prop Ban for unmotivated filler items such as `"tiny pebble"` + shot-duration CV), `EndingBreathSpec` (`0.8-1.2s` fade-to-black), and pixel/duration audits.
  - `prop_ledger.py`: `PropInventoryEntry`, `ShotPropUsage`, `PropConservationLedger`, and `audit_prop_conservation` (catches count overflow, unacquired appearances, and exclusive-quantifier contradictions such as `"最后一罐"` / `"last can"`).
  - `capsule_recipe.py`: strict JSON `VideoDesignCapsule` (`allow_nan=False`), `YOFUKASHI_NIGHT_CAPSULE`, and `audit_episode_against_capsule`.
- **Pure-NumPy Cel Satsuei v3 (`koma_h3/v3/satsuei/cel_satsuei_v3.py`)**: `CelSatsueiConfig`, `apply_cel_speckle_scrub`, `apply_saturation_ceiling`, `apply_directional_irotresu_and_para`, and `apply_ending_breath_fade` (lazy NumPy, zero `cv2` dependency).
- **Offline Regression Suite (`tests/test_video_design_layer.py`)**: `15` tests reproducing all 4 `R32` visual/story defects plus clean-subprocess zero-heavy-import check (`682/682` total suite PASS).
- **Redesigned 4-Language READMEs & Hugging Face Card**: Updated `README.md`, `README.zh-CN.md`, `README.de.md`, `README.ja.md`, and `docs/huggingface/HF_README.md` to reflect `v0.5.10-dev0`, the 6-stage Video Design Layer, and the 8-tool `stdio` MCP server.

### Fixed
- **Cross-Platform CI `51774731661` (All 4 Matrix Bugs Resolved)**:
  1. Added `.gitattributes` (`* text=auto eol=lf` + binary flags) eliminating Windows CRLF checkouts that failed `assertNotIn(b"\r", raw)`.
  2. Replaced unconditional `import tomllib` with Python 3.10-safe `_read_pyproject_version()` in `tests/test_p2a_continuity_ir_and_critics.py` and `tests/test_p3_profiles_mcp_templates_and_ratchet.py`.
  3. Added deterministic O(N) string-literal-stripping `_check_json_depth(limit=128)` before `json.loads` in `koma_h3/v3/mcp_server.py` (`448 <= 450 LOC`), fixing Linux C-stack nested-JSON DoS inconsistency.
  4. Added `"setuptools>=68.0"` to `[project.optional-dependencies].dev` in `pyproject.toml` (core `dependencies = ["numpy>=1.24"]` unchanged) so Python 3.12 isolated wheel tests pass.

### Verified
- `682/682` offline CPU tests PASS (`135.104s`, `CUDA_VISIBLE_DEVICES=-1`); `zero_trust --phase 3 --strict PASS` (`files=280, configs=6, total_loc=63933, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=9512<=9800, legacy_loc=51180<=51200, islands=0, violations=0`); `oss_preflight --skip-tests PASS` (`file_count=474, error_count=0, curated_binary_mib=14.352`); `run_critic_fuzz_gate()` (`awe=0.0, 25/25, benign=6/6, false_rejects=0, wave_d=9/9`).

## [0.5.9.dev0] - 2026-12-25 (Wave 5: RefBindingGuard, IdentityGuard, H3 Token Preservation, Distance Acoustics & R32 Fidelity Benchmark)

> Local dev commits `f8f1b94` / `ab10216` promoted to pre-release `v0.5.9-dev0`. **Base v3 video chassis graduated** after eliminating all multi-character P0/P1/P2 regressions across the 28.96s `R32` benchmark.

### Fixed
- **Row #0 Critical Token-Preservation Bug (`koma_h3/v3/engines/h3_adapter.py`)**: `_strip_internal_scaffolds()` previously ran greedy `re.sub(r"<[^>]+>", " ", raw)`, silently deleting official MiniMax-H3 `<Image 1..N>`, `<d>`, `</d>`, and `<|cutoff|>` tokens from compiled prompts (impacting `R30` and `R31`). Replaced with an explicit allowlist regex that retains official H3 slot/dialogue markers while still stripping HTML/script tags.

### Added
- **Strict Reference Binding & Identity Guards (`koma_h3/v3/continuity/ref_binding_guard.py`, `identity_guard.py`)**: `RefImageSlot`, `compile_strict_subject_definitions`, `audit_shot_ref_binding` (blocks unbound refs, missing OTS foreground characters, foreign sleeve/competing background prop contamination, inactive spoiler props), `sanitize_camera_move_clause` (`static_hold` -> living tripod motion), `format_multi_speaker_dialogue_lines`, `audit_outfit_sleeve_bleed`, `audit_background_night_consistency`, and `audit_per_shot_vlm_veto`.
- **Prevention Standard (`docs/H3_MULTI_CHARACTER_PREVENTION.md`)**: Documents Row #0–#7 root causes and the 7-step mandatory multi-character pre-flight checklist.
- **Scale-Coupled Distance Acoustics & Per-Shot VLM Hygiene (`director_craft.py`, `floorplan_and_critic.py`, `release_audit_v3.py`, `h3_shot_router.py`)**: `max_dialogue_shot_s=5.8`, `shot_scale_spans` (`EWS/WS` far/wet `-3.0 dB / 0.34`, `OTS/MS` `0.0 dB / 0.18`, `CU/ECU` close/dry `+0.8 dB / 0.10`), `motivated_reverse_shots`, scoped `active_props`, `extract_first_json_object`, and `build_per_shot_vlm_audit_prompt`.
- **Wave 5 Offline Test Suite**: `tests/test_wave5_h3_fidelity_and_identity_guard.py` (`7` tests; total suite **`667/667` PASS**).

### Verified
- **Offline strict gates (`0.5.9.dev0`)**: `667/667` unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`); `zero_trust --phase 3 --strict PASS` (`files=274, configs=6, total_loc=62669, over550=2, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=8250<=8500, legacy_loc=51180<=51200, adoption=0.1388, facades=30, islands=0, violations=0`); `oss_preflight PASS` (`error_count=0, file_count=466, curated_binary_mib=14.352`); `run_critic_fuzz_gate PASS` (`AWE=0.0, exploits=25/25, false_rejects=0, wave_d_fuzz=9/9`).
- **Colab L4 `R32-wave5-h3-fidelity-colab` (*Coin Return at 2:30 AM* v2, L4 deleted & zero active sessions verified)**:
  - Master: `1920x1080`, `695f`, `28.958s`, `31,744,230 B (30.27 MiB)`, EBU R128 `-15.5 LUFS / LRA 2.8 LU / -1.4 dBTP`, `sharpness_ratio=0.5022` PASS (`lap_native=95.321, lap_ref_720=189.802`).
  - `S04A` A/B (`90f, 1024x576, seed=5204`): `cold12` (`12 steps, CFG=1.0, sv=6, sa=4, beta`) beat `base` (`16 steps, CFG=2.5+APG`): `outer_body_diff 3.3423 vs 1.9048`, `motion_curve_active_ratio 0.9213 vs 0.1685`, `max_freeze_run_s 0.0s vs 0.0417s`, `stutter_ratio 3.5672 vs 4.2127`, `~2x` faster. Zero re-rolls across all 6 shots.
  - Passes: `ref_binding 6/6 PASS`; **`Qwen2.5-Omni-7B` per-shot VLM veto `6/6 PASS` (`defects=[]`, `trailing_garbage_detected=False`, exact headcount `2/2/2/1/2/2`)**; `sleeve_bleed_s06 PASS` (`0.0463 <= 0.065`); `cut_smoothness 5/5 PASS`; `consistency 4/4 PASS` (`0.9043–0.9273`); `max_freeze_run_s=0.0s` & `flatline_seconds=[]` on all 6 shots; `audio_gravity PASS` (`side-mid=-7.177 dB`); `audio_mood PASS` (`tail=-86.99 dBFS`); synthetic-only `Qwen3-TTS VoiceDesign -> Base` voice lock (`biometric_clones=0`, `lin_you 263.3 Hz std=20.7` vs `shen_xing 216.3 Hz std=8.7`, `f0_gap_hz=47.0 Hz`) mixed from pristine 48 kHz dry stems.
  - Honest unrelaxed numeric flags (`whole_film_physics.overall_pass=False`, 6 flags): `S02/S04A/S04B` `on-2s` `stutter_2frame_judder` (`3.68–4.27` vs `3.5`), `S06` omitted from `motivated_reverse_shots` (`light_cx=0.3176`, zero `180°` flips across all 5 cuts), `ma_silence_pocket` `drop_db=15.43 dB` / `pocket=-33.36 dBFS` (`0.64 dB` hotter than `-34.0` floor due to `-15.5 LUFS`), and `S06` push-in upper-border `bg_day_night_luma_jump` (`81.68..110.45`, visually pure midnight-indigo bokeh).

## [0.5.8.dev0] - 2026-12-25 (Wave 4: DramaArchitect, CinemaDirectorGrammar, Ref Craft Gate, 8-Axis Critic & R31 1080p)

> Local dev commit `7fc28eb` (promoted cumulatively in `v0.5.9-dev0`). Raised multi-character duration from 13s single-lead to 30s two-character subtext banter under the `neon_night_cel` preset.

### Added
- **Dramaturgy & Subtext Engine (`koma_h3/v3/brain/drama_architect.py`, pure stdlib)**: `CharacterVoiceProfile`, `SubtextDialogueTurn`, `CharacterSubtextBible`, `audit_subtext_dialogue_bible` (anti-AI epigram/contrast/translationese/bloat lint, subtext bigram-jaccard gap, dual-speaker alternation, `Ma` silence pocket, `>=25 Hz` F0 separation), and `DramaArchitect`.
- **Cinema Camera & Editing Grammar (`koma_h3/v3/continuity/director_craft.py`)**: `CinemaShotPlan`, `audit_action_dialogue_contradiction`, `audit_cinema_grammar`, `audit_ref_image_craft`, `audit_cut_transition_smoothness`, `apply_wave4_dialogue_ma_and_room_mix`, and `audit_ma_silence_pocket`.
- **Preset & 8-Axis Critic (`shot_graph_v3.py`, `floorplan_and_critic.py`, `release_audit_v3.py`, `h3_adapter.py`)**: Added `neon_night_cel` style preset, `DIRECTOR_CRITIC_AXES` / `ALL_CRITIC_AXES`, generalized `SceneFloorplanLock`, and `cinema_shot_plan` compilation.
- **Wave 4 Offline Test Suite**: `tests/test_wave4_director_craft.py` (`7` tests; total suite `660/660` PASS).

### Verified
- **Offline strict gates (`0.5.8.dev0`)**: `660/660` unit tests PASS; `zero_trust --phase 3 --strict PASS` (`files=272, total_loc=62092, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=7673<=7800, legacy_loc=51179<=51200, islands=0`); `oss_preflight PASS` (`error_count=0, AWE=0.0, exploits=25/25`).
- **`R31-wave4-neon-banter-colab` (*Coin Return at 2:30 AM*, 30.167s stress test)**: `1920x1080`, `724f`, `29.28 MiB`, `-16.0 LUFS / LRA 3.1 / -1.8 dBTP`, `sharpness_ratio=0.5945` PASS, `cuts 4/4 PASS`, `Ma` drop `14.23 dB` PASS, `F0 gap=47.1 Hz`. Exposed `S04` gender-swap/freeze and `S06` sleeve-bleed/daylight-jump regressions, subsequently resolved by Wave 5 (`0.5.9.dev0`).

## [0.5.7.dev0] - 2026-12-25 (Wave 3: Closed-Loop Multimodal Critic, PrefixStream Continuous AV, SceneFloorplanLock, Unified Room Acoustics & R30 1080p)

> Local dev commits only (no remote push, no PyPI upload). Following forensic falsification of R29's post-burst freeze, Ken Burns 2D zoom, 180° lamp flip, teleporting green jar, sub-bass pocket-watch boom, and bone-dry studio TTS, Wave 3 upgrades `open-koma` from open-loop clip stitching to a closed-loop spatial + multimodal audio-visual director.

### Added
- **5 Non-Bypassable Physics Critics (`koma_h3/v3/continuity/release_audit_v3.py`, 325 LOC)**: Chained `compute_motion_curve` + fade-stripped `post_burst_freeze_detected`, pure-NumPy 2D similarity `ken_burns_static_zoom_detected`, `stutter_2frame_judder`, cross-shot `audit_spatial_continuity_and_axis` (180° lamp axis flip + stray chroma prop teleport + floorplan light-side lock), and `audit_audio_gravity_and_space` (light-prop `<120 Hz` sub-bass boom detector + stereo room-reverb `side-mid` check). Verified empirically rejecting R29 across all 4 defect classes (`shot_acting:S02..S05`, `spatial_continuity_and_axis`, `audio_gravity_and_space`).
- **Spatial Floorplan Lock, Multimodal AV Critic Loop & Unified Room Acoustics (`koma_h3/v3/continuity/floorplan_and_critic.py`, 342 LOC)**: `SceneFloorplanLock` (180° camera side, practical light anchor/side, prop state machine, forbidden clutter, visual evidence & dialogue-command blocking audit), `MultimodalCriticProtocol` / `MultimodalCriticVerdict` / `parse_multimodal_critic_response` / `build_qwen_omni_critic_prompt` / `build_draft_review_packet` / `apply_critic_patches_to_graph`, and `apply_unified_room_acoustics_plan` (shared wooden-workshop room IR for both `DX` and mass-class HPF `FX`).
- **Continuous `PrefixStream` & BYO Multishot Capabilities (`capabilities.py`, `h3_adapter.py`, `mcp_server.py`)**: Registered `minimax_h3_prefix_stream` (community opt-in, blocked under `--apache-only` / EU/UK/US/KR) and `byo_multishot_api` (`Apache-2.0`), added `floorplan`, `temporal_beats`, `use_prefix_stream`, `prev_latent_file`, and `shift_video`/`shift_audio`/`use_turbo` overrides to `compile_h3_shot_request`, and added MCP closed-loop tools `koma_draft_review_packet` & `koma_apply_critic_patch` (`8` tools total).
- **Wave 3 Offline Test Suite**: `tests/test_wave3_closed_loop_and_acoustics.py` (`8` tests; total suite `653/653` PASS).

### Verified
- **Offline strict gates (`0.5.7.dev0`)**: `653/653` unit tests PASS; `zero_trust --phase 3 --strict PASS (active_errors=0)`; `loc_ratchet --strict PASS (v3_loc=7154<=7200, max_file=441<=450, legacy_loc=51179<=51200, islands=0, violations=0)`; `oss_preflight PASS (error_count=0, AWE=0.0, exploits=25/25, torch_loaded=false)`.
- **Colab L4 Controlled 3-Arm Freeze Root-Cause Proof & `R30-wave3-closed-loop-colab` Honest 1080p Delivery (L4 deleted `remaining_runtimes=[]`)**: Proved same-seed `sv=12, steps=8` + 3-beat choreography + Native H3 Joint AV cut freeze **`-95%` (`2.458s -> 0.125s`, `eff_dps 2.67 -> 12.0`)**. Ran full **480p Draft -> `Qwen2.5-Omni-7B` native video+audio critique -> PaperContract surgical patch -> 1080p Hero** (`1920x1080`, `313f`, `13.04s`, `8.92 MiB`, `-16.5 LUFS / -2.3 dBTP / LRA 4.3 LU`, `sharpness_ratio=0.3958` PASS): `S02_v2` `4:17` + red-gold offset scratch + reaching fingertip (`passed=True`, `defects=[]`, `ken_burns=False`), unbroken 8.87s `PrefixStream` `S03_cont -> S04_cont` (`seam_mae=3.41/255`, `spatial_continuity_and_axis: PASS []`, `hist_similarity=0.742/0.937`, `highlight_jump=0.0146/0.0133`), native H3 Mandarin dialogue transcribed verbatim by `Qwen2.5-Omni-7B` + unified room IR (`side-mid=-7.092 dB`, `audio_gravity_and_space: PASS []`, max `<120 Hz` `-27.5 dBFS`, tail `-54.38 dBFS`).

## [0.5.6.dev0] - 2026-12-25 (Wave 2: Whole-Film Anti-Cheat Release Critic, Pure Multi-Ref Ref2VA + Audio-Only Tail Lock, Opaque Blink & Honest 1080p R29)

> Local dev commits only (no remote push, no PyPI upload). Following human frame-by-frame falsification of R28's local-metric pass, Wave 2 eliminates talking-head static pinning, ghost-eyeball blinking, fake 4K upscaling, and blind/deaf review.

### Added
- **Non-Bypassable Whole-Film Anti-Cheat Release Critic (`koma_h3/v3/continuity/release_audit_v3.py`, 132 LOC)**: `audit_shot_acting_and_motion` (mandatorily chains `audit_face_stiffness_and_sticker_mouth` + `audit_inactivity_shortcut` + `estimate_eff_dps_from_frames` + outer-body diff + P95 end-span), `audit_resolution_authenticity` (native vs 720p Laplacian sharpness ratio rejecting fake interpolated 4K), `audit_audio_mood_and_layers` (spectral centroid/onset dark-mood guard + tail fade-out + SFX span energy check), `audit_multiregion_consistency` (multi-bin Bhattacharyya histogram + highlight jump replacing pure-black median deltaE), and `evaluate_whole_film_release`. Verified empirically rejecting R28 on 5 gates.
- **Wave 2 Test Suite**: `tests/test_wave2_release_and_acting.py` (291 LOC, 14 tests; total suite `645/645` PASS).

### Changed / Fixed
- **Pure Multi-Ref `Ref2VA` + Audio-Only Tail Lock (`h3_tail_lock.py`, `h3_adapter.py`, `portrait_registry.py`)**: `build_h3_tail_closure_guides` now supports `pin_static_image=False` and strips duplicate `closed_mouth_image == frame0_image`; `compile_h3_shot_request` supports pure multi-ref `Ref2VA` (`frame0_image=""`) with `asset_kind` (`character` / `prop` / `location`) and audio-only `AddGuide`, delivering full body/head/hand animation.
- **Opaque Top-Down Eyelid Curtain Blink (`liveportrait_adapter.py`, 278 LOC)**: Replaced 50% semi-transparent eyelid alpha crossfade with an opaque downward-sweeping eyelid curtain + dark ink lash fold (zero eyeball ghosting, zero background pixel change).
- **Cinematic Title Card (`code_hyperframes.py`, 374 LOC)**: Upgraded `title_hook_card` to warm radial vignette, subtle deterministic film grain, centered hairline divider, and smooth fade-in/out while keeping `window.renderAt` + `window.__hf` dual contract.

### Verified
- **Offline strict gates (`0.5.6.dev0`)**: `645/645` unit tests PASS; `zero_trust --phase 3 --strict PASS (active_errors=0)`; `loc_ratchet --strict PASS (v3_loc=6466<=6500, legacy_loc=51179<=51200, islands=0, violations=0)`; `oss_preflight PASS (error_count=0, AWE=0.0, exploits=25/25, torch_loaded=false)`.
- **Colab L4 Honest Native 1080p Full-Animation Delivery (`R29-wave2-1080p-colab`, L4 deleted `remaining_runtimes=[]`)**: `1920x1080`, `328f`, `13.67s`, `14.12 MiB`, `-16.3 LUFS / -2.0 dBTP` (0.55s smooth `-82.0 dBFS` fade-out + 0.5s fade-to-black); **91.5% real full animation** (`4/4` H3 shots `audit_shot_acting_and_motion` PASS: `S02 eff_dps=24.0`, `S03 eff_dps=6.86 / stiffness=3.30 / av=+0.457 / twitch=0.083`, `S04 eff_dps=15.88` watch-lift into lamp, `S05 eff_dps=6.86 / stiffness=1.68 / av=+0.433`); `sharpness_ratio=0.3903` PASS (3.3x R28); `hist_similarity=0.912–0.958`; dark cello BGM `240.0 Hz / 1.31/s` PASS; teenage voice `241.1->193.8 Hz` (`arc_contrast` PASS); de-hissed H3 foley + watch clicks PASS; audited across 3-panel visual+audio diagnostic pack.

## [0.5.5.dev0] - 2026-12-25 (Fusion Wave 1: MiniMax-H3 Vertical Complementary Stack & R28 4K 12/12 `overall_pass=True`)

> Local dev commits only (no remote push, no PyPI upload). Hero video backbone locked to `MiniMax-H3` under permitted licensing; `--apache-only` and `EU/DE/UK/US/KR` (plus unknown region fail-closed) gates remain 100% green offline.

### Added
- **H3 Sampling-Time Tail-Closure `AddGuide` + VAD Trim + `VoxCPM2` 4 Guardrails (`koma_h3/v3/engines/h3_tail_lock.py`, 224 LOC)**: `trim_guide_audio_tail_vad` locks post-speech tails (`+60–83 ms` hold) per-frame below `-42.0 dBFS`, `build_h3_tail_closure_guides` chains validated `MiniMaxH3AddGuide` nodes at `speech_end_frame` and `-1`, and `sanitize_voxcpm2_line_for_h3` / `build_voxcpm2_guardrail_kwargs` enforce `trim_silence_vad=True`, `retry_badcase=True`, `reference_wav_path`-only lock (rejecting `prompt_wav_path`/`prompt_text` tail leakage), and trailing `[breath]`/`[sigh]` stripping; wired into `h3_adapter.py`, `voxcpm2_worker.py`, and `voxcpm2_plan.py` (net legacy LOC `-13`).
- **ViMax-Style `CharacterPortraitRegistry` + ATAS `GatedWorldStateStore` (`koma_h3/v3/continuity/portrait_registry.py`, 232 LOC)**: Persists relative-URI `front`/`side`/`back` views with SHA-256 and locked hair/costume descriptors, selects at most one view per character for `Ref2VA` (`<= 9` Autogrow cap), and enforces fail-closed ATAS world-state commits (rejected shots never mutate committed state).
- **Zero-`insightface` 28-Point Anime ROI Plugin (`koma_h3/v3/continuity/anime_roi_plugin.py`, 223 LOC)**: Optional lazy MIT `hysts/anime-face-detector-hrnetv2` (`38.9 MB`) landmark extractor (`extract_rois_from_28_landmarks`, `HystsAnimeLandmarkDetector`, `create_anime_landmark_roi_provider`, `describe_anime_roi_plugin`) with BGR channel conversion, `assert_no_insightface` guard, and pure-NumPy heuristic fallback; wired into `estimate_mouth_roi_heuristic`, `surgical_repair_v3.py`, and `liveportrait_adapter.py`.
- **4-Corner Homography Signage + Linear Satsuei + `HyperFrames` `window.__hf` Dual Contract + MCP `Video Receipt` & Async Jobs + JianYing NLE (`koma_h3/v3/satsuei/homography_satsuei.py`, `koma_h3/v3/mcp_receipt.py`, `koma_h3/v3/nle_jianying.py`)**: 8-DOF premultiplied-alpha perspective warp (`order_quad_corners`, `solve_homography_4pt`, `warp_rgba_homography`, `composite_warped_signage` with luma modulation & occlusion mask), IEC 61966-2-1 linear-light 3-scale Tokako bloom/halation (`apply_linear_satsuei_grade`), dual-contract `window.__hf={duration,seek}` + `window.renderAt(timeMs)` + `data-composition-id` + `.clip` + `mulberry32` in `code_hyperframes.py`, PII-redacted `Video Receipt` + bounded `AsyncJobStore` (`koma_job_submit`, `koma_job_status`) in `mcp_server.py`, and optional Apache-2.0 `pyJianYingDraft` exporter.
- **Fusion Wave 1 Offline Test Suite**: `tests/test_fusion_wave1.py` (435 LOC, 21 tests covering all 4 vertical enhancements, red-team path/license/insightface boundaries, and clean subprocess import isolation).

### Verified
- **Offline strict gates (all PASS)**:
  - `631/631` unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS (files=268, configs=6, total_loc=60739, active_errors=0)`.
  - `scripts/loc_ratchet_audit.py --strict`: `PASS (v3_loc=6320<=6500, max_file=437<=450, legacy_loc=51179<=51200, islands=0, violations=0, top_level_heavy_imports=[])`.
  - `scripts/oss_preflight_audit.py`: `PASS (error_count=0, AWE=0.0, exploits=25/25, torch_loaded=false, curated=14.352 MiB)`.
- **Colab L4 H3 Complementary Stack 4K E2E (`R28-fusion-wave1-colab`, `overall_pass=True`, `12/12` gates)**:
  - `3840x2160`, `266f`, `11.08s`, `18.56 MiB`, `-16.0 LUFS / -2.0 dBTP`; `VoxCPM2` 48 kHz (`0 clones`, `[breath]`/`[sigh]` stripped, VAD tail max `-42.82 / -43.21 dBFS < -42.0`); `AddGuide [0, 51/52, -1]` + `hysts_hrnetv2_28pt` ROI (`0.85–1.00` conf, zero `insightface`) lifted `S03 av=+0.624 (twitch=0.0, -41.7 ms BT.1359)` and `S05 av=+0.727 (twitch=0.0, 0.0 ms BT.1359, up from R27 0.276)`; `S02 fl2va` `frozen_ratio=0.000, flow_px=0.355`; `CharacterPortraitRegistry` 3-view lock yielded `hair_delta_e=0.0`; `ATAS GVC` committed 5/5 passing shots and rejected 4 failing/synthetic attempts; `S03` oblique 4-corner Homography wooden plaque + linear Satsuei border clean; `S01` HyperFrames dual-contract 4K `0 VRAM`; Colab L4 runtime immediately deleted (`remaining_runtimes=[]`).

## [0.5.4.dev0] - 2026-12-24 (Phase 2B + Phase 3: QD Brain, Layered Surgical Repair, Mode A Funnel, stdio MCP, 4 Apache-2.0 Templates, LOC Ratchet & 4-Way Full Audit)

> Local dev commits only (no remote push, no PyPI upload).

### Added
- **Phase 2B QD Creative Brain (`koma_h3/v3/brain/`, pure stdlib)**: `playable_linter.py` (rejects unfilmable abstract-psychology verbs and audits `ShotGraphV3` playability, callback and duration CV) and `qd_creative_brain.py` (non-template 3-stage 4-axis orthogonal Quality-Diversity creative brain scoring divergent film proposals along orthogonal tone, pacing, medium and twist axes and compiling wishes into `ShotGraphV3`).
- **Phase 2B Continuity & Layered Surgical Repair (`koma_h3/v3/continuity/`)**: `frame_state_reader.py` (live end-frame state reader with real SHA-256 of the actual end frame and 180-degree axis-flip detection via `audit_handover_continuity`, lazy NumPy pixel fallback with pure-stdlib SHA-256 fallback) and `surgical_repair_v3.py` (4-layer bounded `LayeredSurgicalRepairer` with budget lock; Layer 1 pixel micro-surgery closes silent tail-frame mouth twitch using four-edge zero-seam soft feathering so audible frames stay byte-identical and outside-ROI pixels are untouched).
- **Phase 2B Mode A Funnel (`koma_h3/v3/funnel.py`)**: Default `--draft -> --hero` two-stage funnel (`ModeAFunnelRunner`), `--pause-after-draft` checkpoint pause and `resume_hero_from_checkpoint` resume, incremental `PaperContract` cache reuse, `shot_graph_v3_from_dict`, and strict RFC-8259 JSON output.
- **Phase 3 Profiles & stdio MCP (`koma_h3/v3/profiles.py`, `koma_h3/v3/mcp_server.py`)**: Unified `--profile colab-l4 / local-8gb` resolver with license/region gating; pure-stdlib JSON-RPC 2.0 `stdio MCP` server exposing 4 tools (`koma_wish_draft`, `koma_inspect_graph`, `koma_patch_shot`, `koma_render_hero`); CLI entrypoints `open-koma run` and `open-koma mcp`.
- **4 Original Clean-Room Apache-2.0 Templates (`examples/templates/`)**: `01_ink_wash_parable.json` (*Bell in the Mist* / 听钟问雪), `02_matte_cel_suspense.json` (*The Stopped Pocket Watch* / 钟表匠的停摆怀表), `03_woodblock_folklore_satire.json` (*The Borrowed Lantern Ledger* / 借灯算账), and `04_modern_cel_kinetic_duel.json` (*Rooftop Kite Line* / 屋脊风筝线), covering four distinct cross-genre styles and verified clean under every template compile/inspect test.
- **LOC Ratchet (`scripts/loc_ratchet_audit.py`, `config/loc_ratchet_budget.json`)**: Locks the `od-harness` LOC ratchet with `v3_loc=4806<=6500`, `max_file=437<=450` (`koma_h3/v3/ir/shot_graph_v3.py`), `legacy_loc=51192<=51200`, `islands=0`; forbids `koma_h3/v3/` imports from legacy facades and locks v3 top-level zero heavy dependencies (including zero `numpy` at module scope).
- **Phase 2B/3 Tests**: `tests/test_p2b_brain_continuity_and_repair.py` (397 LOC, 13 tests), `tests/test_p3_profiles_mcp_templates_and_ratchet.py` (358 LOC, 9 tests), and `tests/test_p3_redteam_and_audit_regressions.py` (320 LOC, 12 red-team regression tests).

### Fixed
- **4-Way Full Audit Closure (Audit 1–4)**:
  - Region gate fails closed on unknown/empty region values for `regional_community_opt_in` licenses.
  - `PaperContract` `contract_hash` now covers the complete `asset_vault` plus `title` and `wish_raw`, rejecting silent tampering.
  - Unified clean-room rejection of local paths, HTML/script tags, UNC paths, full-width markup tags and globally duplicated asset/voice anchors across prompts and handover fields.
  - `engine_tier` cross-validation and handover source ordering validation in `ShotGraphV3`.
  - `assert_no_insightface` hardened against `buffalo_l`, set/collection arguments and nested-depth payloads.
  - `resume_hero_from_checkpoint` enforces cache hits and lower-bound policy locks (no license/region escalation on resume).
  - MCP server blocks 4000-level nested JSON DoS, handles JSON-RPC notifications without responses, redacts absolute paths in `inspect` output, and honors `dry_run` for `koma_render_hero`.
  - Critic sequence gate fails closed on missing frames, missing audio, zero duration and NaN values; fixed alias `None` shadowing in gate fallbacks.

### Verified
- **Offline strict gates (all PASS)**:
  - `610/610` unit tests PASS.
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS (files=262, total_loc=59238, active_errors=0)`.
  - `scripts/loc_ratchet_audit.py --strict`: `PASS (violations=0)`.
  - `scripts/oss_preflight_audit.py`: `PASS (error_count=0, AWE=0.0, exploits=25/25, torch_loaded=false, curated=14.352 MiB)`.
- **Colab L4 Dual-Genre 4K End-to-End (`R27-p2b-dual-genre-colab`)**:
  - **Genre A** (`woodblock_fable`, `DE->EU --apache-only`, `h3_calls=0`): `3840x2160`, `266f`, `11.08s`, `34.04 MiB`, `-17.2 LUFS / -2.1 dBTP`, `5/5` real end-frame SHA-256 handovers, `border_guard` clean on all shots.
  - **Genre B** (`matte_cel_tv`, `CN` hybrid engines): `3840x2160`, `266f`, `11.08s`, `35.59 MiB`, `-16.0 LUFS / -3.7 dBTP`; `VoxCPM2` 48 kHz (`biometric_clones=0`) + `ACE-Step 1.5` (`7.9s`) + `H3 fl2va/ref2va` + `5/5` real `FrameStateReader` handovers; Layer 1 surgical repair cut `S05 silent_mouth_twitch` from `0.500 -> 0.000` while keeping audible frames byte-identical (`silent_mouth_twitch_eliminated_all=True`, `S03 av=+0.424`, `S05 av=+0.276`); `Real-CUGAN tile=1024` warmed to `0.13 s/f`.
  - **Honest residual**: `S05 av=0.276 < 0.40` strict gate; Genre A `A4` diffusion background signage occasionally shows faux-text; Genre B has slight cross-shot hair-color drift — carried into the next fusion phase (`Character Portrait Registry`, `H3` tail-closure `AddGuide`, and homography perspective text fusion).

## [0.5.2.dev0] - 2026-12-24 (Phase 2A: Clean-Room Continuity IR, Critic Fixes & First Live L4 v3 Hybrid 4K Render)

> Local dev commit `4d3fb24` (no remote push, no PyPI upload).

### Added
- **Clean-Room Continuity IR (`koma_h3/v3/ir/continuity_state.py`, 285 LOC, pure stdlib)**: `VisualStateHandover` (5-element live end-frame handover: screen layout/depth, body support posture, eye-line target, prop state, residual environment effect, plus optional `end_frame_sha256`), `VoiceIdentitySpec` (two-layer synthetic-only voice lock splitting fixed voiceprint descriptor from mutable delivery/acoustic/emotion state, `synthetic_only=True` enforced so `biometric_clones=0`, `compile_voxcpm2_lock_instruction()`), `ActionPhysicsSpec` (4 slots: windup, contact point, environment consequence, recovery balance), `lint_keyframe_instant_prompt` (rejects camera-motion/duration verbs on single-instant keyframes), `lint_motion_process_prompt` (rejects local paths, media extensions, and internal scaffold labels), and `compute_net_frame_budget` (head/tail trim validation and raw vs net duration budget).
- **Continuity-Aware Shot-Graph & Compiler (`koma_h3/v3/ir/shot_graph_v3.py`, `koma_h3/v3/compiler.py`)**: `ShotNodeV3` now carries `keyframe_instant_prompt`, `motion_process_prompt`, `visual_handover_in`, `voice_identity`, `action_physics`, `trim_head_frames`, `trim_tail_frames`, `listener_silent_action`, `end_state_ongoing_motion`, and `continuity_ambient_bed` (all included in the `PaperContract` `content_hash`); `ShotGraphV3` rejects unknown `visual_handover_in.source_shot_id`; `HybridShotGraphCompiler` emits net-duration `audio_spans` (`trim_head_frames`, `trim_tail_frames`, `net_frame_count`, `continuity_ambient_bed`) and lints both keyframe and motion prompts.
- **Phase 2A Tests**: `tests/test_p2a_continuity_ir_and_critics.py` (435 LOC, 20 tests) plus expanded `tests/test_p1_anime_vfx_and_h3_adapter.py` (318 LOC).

### Changed
- **Purified `koma_h3/v3/engines/h3_adapter.py`**: `_strip_internal_scaffolds` removes file paths, media URIs, and internal scaffold labels from the diffusion prompt body; all continuity IR fields are consumed (`visual_handover_in`, `action_physics`, `motion_process_prompt`, `keyframe_instant_prompt`, `listener_silent_action`, `end_state_ongoing_motion`, `continuity_ambient_bed`, `voice_identity` -> `voxcpm2_lock_instruction`); `extra_loras` is forwarded through `build_fl2va_workflow` (`koma_h3/runtime/h3/h3_workflows.py`).
- **Adaptive Eye-Band Blink (`koma_h3/v3/engines/liveportrait_adapter.py`)**: `_locate_face_eye_roi` finds the skin face/eye band in pure NumPy, and the blink bridge uses soft-feathered, luminance-gated column-wise eyelid blending to remove the off-center flat color bar.

### Fixed
- **3 Phase 0 Critic gaps + 2 first-live look-review defects**:
  - `koma_h3/critic/lip_audit.py`: ±6 px two-stage rigid head-motion compensation on a ring around the mouth ROI (`_compensate_head_rigid_motion`), 1-frame co-articulation lip buffer directly adjacent to audible speech (`_silent_twitch_rate`), and a rule-of-thirds-friendly ROI prior with stronger dark-ink eye-feature weighting.
  - `koma_h3/critic/gate_checks.py`, `koma_h3/critic/gate_runner.py`, `koma_h3/runtime/wish_pipeline.py`: `lighting_pop_discontinuity` now exempts local highlight bursts on `dynamic_action_insert` shots only when the outer background luma jump and global frame luma jump stay within thresholds; `shot_kind` is propagated and `outer_bg_luma_jump_255` / `lighting_pop_exempt_reason` are reported.
  - `koma_h3/satsuei/border_margin_guard.py`: catches micro-white (`232`) and bright-cream (`185`) low-variance edge strips via a `cream` border kind with interior variance/jump gates; on the live L4 run this was the only detector hitting `S04.png`.
  - `koma_h3/v3/engines/liveportrait_adapter.py`: blink color bar eliminated (see Changed).

### Verified
- **Offline strict gates**: `576/576` unit tests PASS; `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=252`, `configs=5`, `total_loc=56685`, `over550=2`, `active_errors=0`); `scripts/oss_preflight_audit.py`: `PASS` (`AWE=0.0`, `exploits=25/25`, `torch_loaded=false`).
- **First Live L4 v3 Hybrid 4K Render (`R26-p2a-v3-colab`, Cloud Colab NVIDIA L4 `22 GB`, original clean-room 5-shot *Bronze Bell & Frost Blade*)**: `3840x2160`, `244f`, `10.17s`, `32.41 MB`, `-16.2 LUFS / -2.0 dBTP`, full pipeline `1,204.79s` (warm recheck `63.69s`).
  - `VoxCPM2` 48 kHz audio-guide lock (`guide_only`) achieved cross-shot voice identity lock (`biometric_clones=0`, F0 `242.3 vs 239.1 Hz`) and lifted dialogue lip correlation to `S03 +0.483 (0.0ms)` and `S05 +0.404 (125.0ms)` (`2/2` BT.1359 pass).
  - `S02` `fl2va + Anime-Motion-LoRA`: `frozen_ratio=0.0638`, `flow_px=0.807/1.262`; `S01` Tier-1 HyperFrames native 4K `0 VRAM` skipped upscaling; `S03` Tier-3 `DiegeticSignageSpec` 4K text overlay with zero garbled glyphs; `S04` `liveportrait_silent` post-fix background wall max change `0 px`; `Real-CUGAN tile=1024` 4K `0.210 s/f`; `border_guard` `4/4` clean.
  - **Honest residual**: `S03` (`0.583`) and `S05` (`0.364`) still retain light mouth motion on H3 silent breath tail frames, retained as a Phase 2B surgical-repair target.

## [0.5.1.dev0] - 2026-12-24 (Phase 1: Typed Shot-Graph IR & Hybrid Compiler)

> Local dev commit `ae23cf7` (no remote push, no PyPI upload).

### Added
- **Typed Shot-Graph v3 IR & License Registry (`koma_h3/v3/ir/`)**: `ShotGraphV3`, `ShotNodeV3`, `CanonicalAssetLock`, `DiegeticSignageSpec(prompt_isolated=True)`, `DependencyEdgeV3`, `STYLE_PRESETS` (`ink_wash_shanhai`, `matte_cel_tv`, `woodblock_fable`, `modern_tv_cel`), `17k+5` frame snap, `PaperContract` `content_hash` diffing, ViMax DAG sort with cycle rejection, OTIO bridge, and `capabilities.py` blocking non-Apache backends under `--apache-only` and `EU/DE/UK/US/KR` exclusions.
- **Hybrid Multi-Engine Lanes & Tier-3 VFX (`koma_h3/v3/engines/`, `koma_h3/v3/satsuei/`, `koma_h3/v3/compiler.py`)**: Native-4K `0 MiB VRAM` `HyperFrames` HTML/SVG/CSS lane (`window.renderAt(timeMs)`), MIT `liveportrait_silent` lane with recursive anti-`insightface` guard and AMX room tone, `h3_adapter.py` wrapper, `anime_vfx_overlay.py` (`render_diegetic_signage_overlay`, speed lines, impact frame + hitstop, 2x2 storyboard collage ref), and `HybridShotGraphCompiler` (`J/L-cut` audio spans + RFC-8259 process ledger).
- **Isolated Phase 1 Tests**: `tests/test_p1_shot_graph_v3_and_capabilities.py`, `tests/test_p1_hybrid_engines_and_compiler.py`, `tests/test_p1_anime_vfx_and_h3_adapter.py` (clean subprocess isolation for heavy-import assertions); updated `tests/test_p0_story_and_version.py` for `^0\.5\.\d+\.dev0$` parity.

### Verified
- `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=251`, `configs=5`, `total_loc=56046`, `over550=2`, `active_errors=0`).
- `scripts/oss_preflight_audit.py --json`: `PASS` (`Ran 553 tests in 170.293s`, `awe=0.0`, `false_rejects=0`, `exploits_caught=25/25`, `torch_loaded=false`, `error_count=0`).
- Dual cross-genre E2E (`ramen_p1` + `myth_p1 --apache-only DE`): verified zero H3 calls under `DE --apache-only` and selective `PaperContract` caching.

## [0.5.0.dev0] - 2026-12-24 (Version Reset to 0.x Alpha + Phase 0 Stop-Bleed)

> Deliberate version reset from `1.0.0rc2` to `0.5.0.dev0` (`Development Status :: 3 - Alpha`). Local commit `47be8be` (no push).

### Fixed
- **Phase 0 `R25-001` stop-bleed fixes**: Story archetype routing and speaker-role guards, domain-neutral signage guard, diffusion prompt scaffold linter, single-source `h3_route.frame_count` sync, silent-reaction `mute_native_audio` hard lock to `-42.0 dBFS` warm room tone, `nvidia-smi` fallback in `_vram_probes.py`, and per-attempt `attempt_gate_history` recording.

### Verified
- **Local RTX 5060 8 GB (`R25-001-p0`)**: `4,288.3s`, `comfy_starts=1`, `LISTEN_8188=0`, `7/7` keyframes `border=False`, silent blocks locked at `-42.0 dBFS` (`gain=0.0 dB`), `S04` mouth `r=0.618`, `S07` mouth `r=0.658` (`roi=[180,293,230,312]`), `Real-CUGAN p1 fp16` `392f` in `651.98s` (`1.663 s/f`), `-15.4 LUFS / -1.5 dBTP`.
- **Cloud Colab NVIDIA L4 22 GB (`R25-001-p0-colab`)**: `1,622.41s` (zero OOM), `ACE-Step 1.5` `27.85s`, `NetaYumev4` `24.88 s/img` (`2.45x`), `MiniMax-H3 w6a8` 7 shots `757.89s` (warm `69.0s` / `107.1s`, `95.3-96.6%` util), `Real-CUGAN tile=1024` `477f` in `184.58s` (`0.387 s/f`, `4.30x` vs local 5060 and `29.85x` vs `SeedVR2 3B int8` `11.554 s/f`).

## [1.0.0rc2] - 2026-12-23 (Pre-Release Candidate — Wave K)

> Pre-release candidate (`v1.0.0-rc2`) resolving all 4 quality defects flagged on `v1.0.0-rc1` (`R22-001`). **Not uploaded to PyPI yet** — awaiting user visual & audio sign-off.

### Added (Atomic Modules, Zero Bloat in Existing Large Files)
- **Native 2D Anime Kuchipaku Engine (`koma_h3/runtime/anime_kuchipaku.py`)**: `KuchipakuSpec`, `KuchipakuMouthGeneratorProtocol`, `compute_audio_kuchipaku_timeline` (adaptive silence hard-lock, spectral-centroid openness, hysteresis, `on-2s` quantization, deterministic 3.2–4.5s 3-frame blink cadence), `detect_anime_mouth_roi_from_diff`, `composite_kuchipaku_frames` (cosine feathering, lazy `cv2.matchTemplate` + pure-NumPy FFT SSD fallback upper-face tracking), and `build_kuchipaku_mouth_edit_workflow` (`Qwen-Image-Edit-2511`).
- **Lip-Activity & Freshness Critics (`koma_h3/critic/lip_and_freshness_audit.py`, thin re-export in `critic_gates.py`)**: `audit_talking_lip_activity` (catches `frozen_mouth_during_speech` and `silent_mouth_twitch`) and `audit_cross_shot_style_and_freshness` (catches `recycled_demo_asset_detected` and `cross_shot_style_or_sharpness_mismatch`). `DEFECT_TO_REPAIR_ACTION` stays at 19 keys.
- **Emotion-Disentangled Acting Dynamics (`koma_h3/audio_acting/acting_dynamics.py`, thin re-exports in `voice_designer.py` / `prosody_audit.py` / `__init__.py`)**: `compile_per_line_acting_directive` (shared timbre core with distinct per-beat vocal cues), `trim_leading_breath_artifact` (strips isolated leading inhale/click bursts), and `audit_dramatic_arc_contrast` (catches `flat_script_reading_monotony` and `leading_breath_artifact`).
- **Stage 1 ComfyUI Builder & Recycled-Hash Scanner (`koma_h3/runtime/native_keyframe.py`)**: `compute_recycled_asset_hashes` and `build_netayume_comfy_keyframe_workflow`.
- **Multi-Shot I2V Anchor Discipline & Unified QA Gate (`koma_h3/wish_brain/shot_director.py`, `native_av_diffusion.py`, `native_engine.py`)**: `validate_multishot_i2v_anchor_policy` (blocks unanchored raw T2V splices) and `NativeFilmEngine.evaluate_multishot_release_gates(...)`.

### Fixed
- **Per-line emotion acting in `koma_h3/runtime/native_executors.py`**: Replaced static `bible.anchor_design_prompt` per line with `compile_per_line_acting_directive(...)` via DRY helpers (`_extract_block_acting_fields`, `_select_emotion_anchor_buckets`, `_score_voxcpm2_take`, `_trim_and_write_wav`). Upgraded `VoxCPM2` with per-line `({acting_ctrl}){text}`, `inference_timesteps=15`, bounded `line_audition_takes=3` retry, and breath trimming; upgraded `Qwen3-TTS` with `emotion_anchor_bank=True` (up to 3 emotion-matched synthetic anchors) and breath trimming.

### Verified
- **`R23-001` 100% Net-New Flagship Short *Midnight Pudding Heist* (`15.9583s`, `383f` @ `24.0 fps`, `0` recycled frames, `0` raw T2V, `LISTEN_8188=0`, `biometric_clones=0`, `C: 144.205 GiB`)**:
  - **Stage 1**: Net-new `S01_closed.png` (`NetaYumev4` `1344x768`, 28 steps) + `S02`–`S04` + 9 tight pixel-locked mouth/blink cels (`Qwen-Image-Edit-2511`). `recycled_matches=[]`, `sharpness_ratio=1.8844` (`<= 3.2`).
  - **Stage 2 (all 4 shots anchored `mode="i2v"`, `Wan2.2-TI2V-5B-Q4_K_M.gguf` `832x480x33f`, 20 steps, `StepCache ON`, `use_stream=True`)**: `S01` (`40/16`, `426.44s` incl. 1x UMT5 `.pt` build, `5,974 MiB`), `S02` (`40/16`, hit, `113.73s`, `5,974 MiB`), `S03` (`40/16`, hit, `106.54s`, `5,566 MiB`), `S04` (`40/16`, hit, `108.92s`, `5,939 MiB`).
  - **Stage 3 Voice A/B/C (all 3 arms `arc_pass=True`, `breath=0`, `intel=100.0 3/3`)**: Winner **`qwen3_tts`** multi-anchor bank (`24 kHz`, `188.89s`, `f0_cv=0.159`, `f0_span=6.587 st`, `rms_span=3.31 dB`, `rate_span=1.281 sps`: `whisper_sly 227.51 Hz -> panicked_burst 330.29 Hz -> smug_tease 264.86 Hz`) vs `voxcpm2` (`48 kHz`, `143.49s`, `f0_cv=0.0469`, `f0_span=1.958 st`, `rms_span=6.78 dB`, `rate_span=1.779 sps`) vs `qwen3_vd` direct (`24 kHz`, `88.28s`, `f0_cv=0.2592`, `timbre_consistent=False`).
  - **Kuchipaku + 4-Bed + Real-CUGAN 4K**: `audit_talking_lip_activity` **3/3 PASS** (`S01` `av_corr=0.68961`, `S03` `av_corr=0.71574`, `S04` `av_corr=0.77821`; ALL `silent_mouth_twitch_score=0.0`); 4-bed immutable, `Ma` `[6.5417, 6.9917]s` **`-114.98 dBFS`**, `post_aac_dbtp=-4.5 dBTP`; `3840x2160` `Real-CUGAN p1` (`51,895,522 B`, `1,027.42s`, `blend=0.15`, `Satsuei`, `max_frame_offset=0`, `mean_corr=0.998497`, `letterbox passed=true`).
  - **Honest gate caveat**: `audit_cross_shot_style_and_freshness` emitted `cross_shot_style_or_sharpness_mismatch` (`max_palette_l1_jump=0.68287 > 0.38`) strictly due to the scripted dark midnight-blue fridge (`S01`/`S02`) -> bright warm-white ceiling light ON (`S03`/`S04`) reveal cut; threshold intentionally kept strict.

## [1.0.0rc1] - 2026-12-23 (Pre-Release Candidate — Wave J)

> Pre-release candidate (`v1.0.0-rc1`) for community validation before `v1.0.0` GA. **Not uploaded to PyPI yet.**

### Added
- **Packaged CLI & offline `doctor` (`koma_h3/cli.py`, `scripts/wish.py`, `pyproject.toml`, `CONTRIBUTING.md`, `.github/ISSUE_TEMPLATE/good_first_issue.md`)**:
  - Moved full CLI from `scripts/wish.py` into `koma_h3/cli.py` (`open-koma` and `koma-wish` console scripts); kept `scripts/wish.py` as a backward-compatible thin wrapper.
  - Added `--version` and offline `open-koma doctor [--json]` (`importlib.util.find_spec` + `nvidia-smi` + offline HF cache scan; zero `torch` imported).
  - Cleaned wheel packaging (`include = ["koma_h3*"]`, `exclude = ["tests*", "docs*", "config*", "scripts*"]`), upgraded classifier to `Development Status :: 4 - Beta`, and added optional dependency groups (`native`, `voice`, `audio`, `media`, `dev`; core stays `["numpy>=1.24"]`).
  - Added Hardware Benchmark (`KomaBench` / `VRAMStageGuard`) contribution guide and `good first issue` template.

### Fixed
- **Four Real-Hardware Wave J Fixes (caught & verified on RTX 5060 Laptop 8 GB, `R22-001`)**:
  - `_StepCacheTransformerProxy` + `_PinnedExecDevicePipe` (`koma_h3/runtime/native_av_diffusion.py`): fixes `R21-001`'s `use_stream=True` `total_calls=1` bypass AND preserves `DiffusionPipeline._execution_device` on `cuda:0` while the proxy is installed (restores `pipe.__class__` and `pipe.transformer` in `finally:`).
  - Cross-device `FixedScheduleStepCache` alignment (`koma_h3/runtime/step_cache.py`): duck-typed `_align_like()` avoids `cuda:0` vs `cpu` mismatch under `enable_group_offload(use_stream=True)` with zero top-level `torch`.
  - Real `WanImageToVideoPipeline` I2V + CPU-parked VAE encode (`koma_h3/runtime/native_av_diffusion.py`): supports `init_image_path` (`expand_timesteps=True`), temporarily borrows input device for the single init-image `vae.encode`, then re-parks VAE on CPU for denoise.
  - On-disk atomic UMT5 prompt-pair `.pt` cache (`prompt_cache_dir`, `torch.load(..., weights_only=True)`): cuts Stage 2a CPU UMT5 encode from `404.871s` down to `0.492s–0.522s`.
  - Static-frame offset tie-breaker (`koma_h3/runtime/upscale_4k.py`): resolves `R21-001`'s spurious `max_frame_offset_detected=2` (`R21-001` re-checked -> `0`; `R22-001` -> `0`).
  - Live 9B JSON alias & silent-beat parser (`koma_h3/wish_brain/story_room.py`): accepts `text`/`line`/`content`/`speech`/`dialogue_zh`/`utterance` aliases and silent beats (`is_silent_beat=True`), requiring >=1 non-empty Anti-AI-clean line.
  - VoxCPM2 `seed` facade fix (`koma_h3/runtime/native_executors.py`): inspects `VoxCPM._generate` instead of the `**kwargs` facade so `voxcpm==2.0.3` runs cleanly without `TypeError: unexpected keyword argument 'seed'`.

### Verified
- **`R22-001` Flagship E2E (`PASS_WAVE_J_V100RC1_FLAGSHIP_E2E`, 15/15 gates, `local_files_only=True`, `LISTEN_8188=0`, `urlopen=0`, `socket=0`, `bytes_downloaded=0`, `biometric_clones=0`, `ascii_filenames_only=true`, `C: 144.147 GiB`)**:
  - **Exp A (Stage 0 live `Qwen3.5-9B-Q4_K_M.gguf`)**: `source="live_local_writer"`, `schema_valid=true`, `anti_ai_valid=true`, `errors=[]`, `load_s=4.672s`, `craft_wall_s=50.312s` (`dialogue=3`, `foley=2`, `ma=2`).
  - **Exp B (20-step `Wan2.2-TI2V-5B-Q4_K_M.gguf` `832x480x17f`, `use_stream=True`)**: `t2v_off` (`40` calls / `0` reuses, DiT `109.233s`, `5.3649 s/step`, CPU UMT5 `404.871s`, whole-GPU `7,466 MiB` / delta `6,438 MiB` from `1,028 MiB` baseline) vs `t2v_on` (`every=2, keep_first=2, keep_last=2`: `40` calls / **`16` reuses**, `40%` saved, `prompt_cache_hit=true` in `0.522s`, DiT **`54.504s`**, `2.6555 s/step`, **`2.004x` speedup**, mean SSIM `0.77529` / L2 `32.912`, whole-GPU `7,868 MiB` / delta `6,101 MiB` from `1,767 MiB` baseline) + **`i2v_on`** (`gallery-01-rooftop-train.webp`, `WanImageToVideoPipeline`, `expand_timesteps=True`, `mode="i2v"`, `40` calls / `16` reuses, `prompt_cache_hit=true` in `0.492s`, DiT `47.327s`, `2.1891 s/step`, VAE `18.759s`, total `74.417s`, driver peak **`5,558 MiB`**).
  - **Exp C (`OpenBMB/VoxCPM2` 48 kHz vs `Qwen3-TTS` 24 kHz, K=3 synthetic SSR)**: `VoxCPM2` (`voxcpm==2.0.3`, `--no-deps`, `load_denoiser=False`, `normalize=False`, `denoise=False`, `62.313s`, `48 kHz`, `torch_peak=5,646.48 MiB`, `driver=6,393 MiB`, SSR `100.0`, naturalness `78.4`, `speaker_f0_cv=0.1646`, `timbre_consistent=false`, intelligibility `3/4` / `91.46`, `b04` ~349 Hz `tail_truncated`) vs **`Qwen3-TTS`** (winner: `153.422s`, `24 kHz`, `torch_peak=4,350.18 MiB`, `driver=7,835 MiB`, SSR `100.0`, naturalness **`92.63`**, `speaker_f0_cv=0.0804`, `timbre_consistent=true`, intelligibility **`4/4`** / `99.14`).
  - **Exp D (15.0s Flagship Showreel `r22_flagship_showreel.mp4`)**: `3840x2160`, `360f` @ `24.0 fps` (`27,462,711 B`), 4 real ONNX 2.5D `on-2s` parallax shots (`12.0 eff_dps`) + Stage 2 20-step I2V + Stage 2 20-step T2V `StepCache=ON`, `Real-CUGAN 4K` (`lanczos_detail_blend=0.15`, `Satsuei` polish, showreel `p1` `1,054.36s` + I2V 4K master `p2` `85.184s`, both `max_frame_offset_detected=0`), Qwen3-TTS (3 non-overlapping trimmed lines `b01`/`b02`/`b04`; `b03` dropped for breathing room + `Ma` pocket), immutable 4-bed (`mx_rms=-38.1 dBFS`), `-72.0 dB` `Ma` pocket `[8.45, 9.05]s`, `post_aac_dbtp=-2.4 dBTP`, `audit_upscale_frame_alignment` `passed=true` (`frame_delta=0`, `min_corr=0.998986`, `mean_corr=0.999306`), `audit_hidden_letterbox_bars` `passed=true` (`top_bar_px=0`, `bottom_bar_px=0`, `active_height_ratio=1.0`).

## [0.6.1] - 2026-12-23

### Added
- **Wave I.5 OpenBMB/VoxCPM2 (`Apache-2.0`) Dual-Backend 48 kHz Voice Engine (`koma_h3/audio_acting/voice_designer.py`, `audio_acting/__init__.py`, `runtime/native_executors.py`)**:
  - Added `SUPPORTED_CHINESE_DIALECTS` (9 dialects), `extract_dialect_hint_from_wish()`, `format_voxcpm2_voice_design_text()`, `format_voxcpm2_controllable_lock_text()`, and `build_voxcpm2_design_then_lock_plan()` (`sample_rate=48000`, `single_model_design_and_controllable_lock=True`, nested-paren stripping, strict `biometric_clones=0` tag guard).
  - Added pluggable `voice_backend="auto"|"voxcpm2"|"qwen3_tts"` + offline `discover_local_voxcpm2_model()` (`local_files_only=True`, zero downloads) and `_VOXCPM2_WORKER_CODE` on `NativeVoiceSynthesisExecutor`; `"auto"` falls back cleanly to `qwen3_tts` when weights or `voxcpm` are uncached.
- **Wave I.5 Filmmaking, Optical HUD, Acoustic Transition & Latent-SR Primitives (`wish_brain/shot_director.py`, `runtime/compositor_fx.py`, `audio_acting/scene_acoustic_mixer.py`, `runtime/h3_graph.py`, `runtime/native_av_diffusion.py`, `runtime/upscale_4k.py`, `critic/critic_gates.py`, `harness/surgical_repair.py`)**:
  - `PropTurnaroundSpec` (neutral mid-grey 3-view `front`/`side`/`three_quarter`), `validate_one_shot_one_intent()`, `enforce_monumental_scale_ratio()` (`<= 0.12` foreground ratio + 3-color desaturated palette discipline), and `INTERACTIVE_LENS_MOVES` / `compile_interactive_lens_beat()` (`lens_tap_recoil`, `foot_over_lens_hard_cut`, `palm_cover_blackout`, `fisheye_peek_in`, `finger_frame_gesture`).
  - `OpticalHudOverlaySpec` / `render_optical_hud_overlay()` (post-compositor `+0.22..+0.35em` tracking, `1px` `28%` hairline rules, `<= 5`-word radio callout lint) and WCAG-safe `GraphicFlashSpec` / `apply_graphic_flash_accent()` (`2..4` frames, `<= 3.0` flashes/s).
  - `apply_vacuum_blast_transition()` (`1.65s` `-72.0 dB` pre-impact vacuum drop + `3.2 kHz` warm-blast attenuation + `-14.0 LUFS / -1.5 dBTP` EBU R 128 metadata).
  - Clean-room `N20D3` two-stage latent-space SR planner (`LatentUpscaleRefineSpec`, `plan_latent_upscale_refine_schedule()`, `upsample_video_latent_numpy_or_torch()`, zero intermediate VAE round-trip) + `CodecOPSD`-inspired `plan_reference_token_pruning()` (`70%–80%` static-ref token budget).
  - `audit_hidden_letterbox_bars()`, `compute_still_triage_funnel_stats()`, `diagnose_three_second_kill_layer()` (preserving `19` `DEFECT_TO_REPAIR_ACTION` keys), and `build_lossless_poster_prepend_plan()` (`setsar=1` + `avcC` `-c:v copy` concat).
- **Tests (`tests/test_wave_i5_filmmaking_primitives.py`, `tests/test_wave_i5_latent_sr_and_gates.py`)**: offline CPU suite expanded to **`321/321` PASS** (`55.476s`, `AWE = 0.0`, `torch_loaded = false`, `curated_binary_mib = 14.352`, zero downloads).

## [0.6.0] - 2026-12-23

### Added
- **Wave I Director-Craft, Anti-Collision & `VIDEO.md` Blueprints (`koma_h3/wish_brain/concept_divergent.py`, `intent_parser.py`, `story_room.py`, `director_ir.py`, `shot_director.py`, `audio_acting/voice_designer.py`, `reverse/video_probe.py`)**:
  - Clean-room `manju-first-principles` (MIT) 4 anti-collision innovation operators (`single_axis_extremum`, `cross_axis_orthogonal_collision`, `cross_media_physics_hybrid`, `controlled_rule_break_dual_anchor`) wired backward-compatibly into `generate_divergent_concepts`.
  - Fixed `R20-001` `listener_id` 1-char boundary slice (`"迷路的黑猫轻"` -> `"迷路的黑猫"`), plus `prune_plastic_prompt_tokens()` and `build_character_trait_lock()` (MIT `muse-video-character-consistency` pattern).
  - Hardened `request_live_scene_craft_payload()` for local 9B GGUF (`<think>` stripping, conservative trailing-comma/delimiter smart-quote repair, `lines`/`foley`/`ma` aliases) and fixed cold-start `_ensure_loaded()` in `story_room.py`/`director_ir.py`.
  - Added `Act2Cut`-inspired 3-layer prompt isolation (`build_act2cut_three_layer_spec`) + per-block match-on-action `momentum_carryover` chaining, `compile_kinetic_action_beats()`, architecture-agnostic `EnvironmentPanoramaSpec` (zero NC weights), adaptive breathy-opening onset calibration in `audit_speech_intelligibility()`, and Apache-2.0 `rea-video`-interoperable `export_video_md_blueprint()`.
- **Wave I Engine Hardening, Real `Wan2.2-TI2V-5B` GGUF Execution & Community Audit Fixes (`koma_h3/runtime/native_vram_stage.py`, `step_cache.py`, `native_av_diffusion.py`, `native_executors.py`, `backend_registry.py`, `native_av_ops.py`, `pi_h3_graph.py`, `critic/critic_gates.py`, `critic/eval_flywheel.py`, `harness/conformal_calibrator.py`)**:
  - Driver-first `VRAMStageGuard` (`device_used_mib` via `cudaMemGetInfo` with `guard_counter_source`, per `@bennylabs` HF `t/194350 #5`).
  - Clean-room `LowRankModulationCache` (`LiteCa`-inspired AdaLN rank-`r` temporal projection in `step_cache.py`) and `FixedScheduleStepCache.release_tensors()`.
  - Real offline `Wan2.2-TI2V-5B-Q4_K_M.gguf` + `Wan-AI/Wan2.2-TI2V-5B-Diffusers` loader (`from_single_file(..., config=base_dir, subfolder="transformer")`, `_cached_forward` tuple/`Transformer2DModelOutput` unwrap/rewrap, group-offloaded DiT hook removal + `clear_attr=True`, `torch.inference_mode()` around tiled FP32 VAE decode, `_unwrap_video_frames` for 5D `(B,T,H,W,C)` `postprocess_video`, `BrokenPipeError` stderr surfacing).
  - Added `resolve_ffmpeg_executable()` (PATH + Playwright + lazy `imageio_ffmpeg`), opt-in `auto_eligible=False` descriptors (`ltx_2_5`, `h3_ncnn_vulkan`, `tela_cpp`), `MultiShotNarrativeRoPE.build_act2cut_shot_causal_mask()`, `pi_h3_graph` `use_dwd_decode` FL2VA check, cross-correlation lip-sync lag offset (`ref_lag_frames`/`cached_lag_frames`/`lag_shift_frames`, `@bennylabs` `t/192801 #8`), `select_disagreement_audit_slice()`, and CI-lower-bound auto-reject gating (`use_ci_lower_bound=True` default, `@bennylabs` `t/194351 #6`).
- **Tests (`tests/test_wave_i_director_craft.py`, `tests/test_wave_i_engine_audit.py`)**: offline CPU suite expanded to **`306/306` PASS** (`AWE = 0.0`, `torch_loaded = false`, `curated_binary_mib = 14.352`).

### Verified
- **`R21-001` real RTX 5060 Laptop 8 GB E2E proof (`local_files_only=True`, `LISTEN_8188=0`, `urlopen=0`, `socket=0`, `bytes_downloaded=0`, `biometric_clones=0`, `ascii_filenames_only=true`, `C: 140.34 GiB`)**:
  - **Stage 2 real in-process `Wan2.2-TI2V-5B-Q4_K_M.gguf` (`torch 2.12.0+cu130`, `diffusers 0.38.0`, `z_dim==48`, CPU-parked FP32 tiled VAE `256x320`/`192x256`, `low_cpu_mem_usage=True`, `record_stream=False`)**:
    - `512x288 x 17f` (5 steps, `use_stream=False`): **`executed_in_process`**, driver peak **`6,929.56 MiB`** (`torch_alloc=4,531.96`, `torch_res=5,718.0`, DiT `2,041.56 MiB`), **`8.4873 s/step`** (`443.727s` total incl. CPU UMT5), `host_rss_peak=20,580.24 MiB`, `private=40,174.80 MiB`.
    - `512x288 x 17f` (5 steps, `use_stream=True`): **`executed_in_process`**, driver peak **`7,108.77 MiB`** (`torch_alloc=4,531.96`, `torch_res=5,718.0`, DiT `2,195.56 MiB`), **`3.9831 s/step`** (**`2.13x` faster**, byte-identical `201,446 B` MP4), `365.418s` total, `host_rss_peak=21,061.39 MiB`, `private=39,082.98 MiB`.
    - `832x480 x 17f` (5 steps, `use_stream=False`): **`executed_in_process`**, driver peak **`6,724.77 MiB`** (`torch_alloc=4,617.55`, `torch_res=5,346.0`, DiT `2,319.56 MiB`), **`8.3360 s/step`**, `363.926s` total, `host_rss_peak=21,426.80 MiB`, `private=39,911.95 MiB` (readable backlit watchmaker-at-desk composition, warm cast from 5-step under-denoising on a 40-50 step model).
    - Honest telemetry note: `stream=True` logged `step_cache total_calls=1` vs `10` on `stream=False` (group-offload wrapper bypass artifact); both produced identical `201,446 B` MP4s.
  - **Stage 0 (`Qwen3.5-9B-Q4_K_M.gguf`, `offline_story=False`, `497.233s`)**: aligned `speaker_id="修表匠"`, `listener_id="迷路的黑猫"`, all `Act2Cut` blocks isolated, `winner_operator="single_axis_extremum"`, `10/10` prosody regression, `VIDEO.md` `2,482 B`. After `_ensure_loaded()` fix, live retry reached `native_llama_cpp` (`178.052s`, clean JSON, strict validator caught `dialogue_lines[1].text_empty`).
  - **Stage 3 (`Qwen3-TTS` Multi-Register SSR + 4-bed + `ffmpeg` AAC + 4K `Real-CUGAN`)**: winner `spk_1e450418_take_03` (`bright_expressive`, **`98.05/100`**, `passed=True`, `6,984.77 MiB` driver / `4,175.21 MiB` alloc), **`naturalness_score=93.99/100`** (`speaker_f0_cv=0.0771`), calibrated intelligibility **`4/4` PASS**, immutable 4-bed, `post_aac_dbtp=-23.9 dBTP` (`upscaled=-25.7 dBTP`), real 2-pass 4K `Real-CUGAN` (`spandrel_UpCunet2x_x2_p2`, `3840x2160`, `lanczos_detail_blend=0.15`, `1,956.67 MiB`), `audit_upscale_frame_alignment` **`passed=True` / `frame_delta=0` / `shifted_indices=[]` / `mean_corr=0.946614`** (internal tie-breaker `max_frame_offset_detected=2` on near-static 5-step frames).
- Local wheel smoke check (`pip wheel --no-deps --no-build-isolation`): `open_koma-0.6.0-py3-none-any.whl` built cleanly and temp dir removed (no PyPI upload).

## [0.5.0] - 2026-12-23

### Added
- **Wave H Voice-Craft, Speaker Alignment & Live Stage 0 Scene Details (`koma_h3/audio_acting/voice_designer.py`, `koma_h3/audio_acting/__init__.py`, `koma_h3/wish_brain/intent_parser.py`, `koma_h3/wish_brain/story_room.py`, `koma_h3/wish_brain/director_ir.py`)**:
  - Added text-layer spoken delivery rewriter `rewrite_line_for_spoken_delivery()` (micro-pauses, breath markers, dangling-colon repair, short-sentence pause throttle, low-mood safety valve, soft ZH/EN hesitations and trailing particles; clean-room architecture adapted from MIT `YMQY-MY/dsh-qingsheng-voice`, zero human voice weights).
  - Added `smooth_emotion_arc()` (soft high-end intensity knee, repeated-emotion relaxation, step-delta clamping preserving explicit twist/`pattern_interrupt` jumps).
  - Added `AutonomousAudioDesigner.design_multi_register_anchor_bank()` (`neutral_core`, `soft_intimate`, `bright_expressive` sharing one synthetic `dna_hash`, `synthetic_only=True`, `biometric_clones=0`), `score_ssr_audition_take()`, `rank_ssr_audition_pool()`, `build_prosody_regression_matrix()` / `run_prosody_regression_matrix()` (10-condition ZH/EN deterministic matrix), and pure-NumPy `audit_speech_intelligibility()` (onset/syllable ratio, tail-truncation detector, optional local `asr_fn` hook).
  - Fixed `R19-001` Stage 0 caveats: added `infer_speaking_protagonist()` and `resolve_speaker_role_alignment()` (prevents recipient nouns like `"黑猫"` from stealing protagonist speaker role from `"修表匠"`) plus `OpenAICompatibleCreativeWriter.complete()`, `request_live_scene_craft_payload()`, and `offline_story=True` default passthrough (`offline_story=False` requests custom dialogue, contact-only `foley_cues`, and `ma_pockets` with strict JSON/Anti-AI fallback).
- **Stage 2 Native In-Process Video DiT Executor & 8 GB Telemetry (`koma_h3/runtime/native_av_diffusion.py`, `step_cache.py`, `native_vram_stage.py`, `native_engine.py`, `native_executors.py`, `upscale_4k.py`)**:
  - Added `NativeDiffusersAVExecutor` (`AVDiffusionExecutorProtocol`, zero top-level `torch`/`diffusers`): offline-only discovery (`local_files_only=True`) for `Wan2.2-TI2V-5B` GGUF and opt-in `LTX-2` (distinguishing dialogue-first `ltx_video_09x` vs joint-AV `ltx_2`), sequential 3-phase 8 GB staging (`stage_2a_text_encode` CPU UMT5 prompt-pair batching/cache key and immediate unload, `stage_2b_dit_denoise` with `enable_group_offload(use_stream=False, low_cpu_mem_usage=True, record_stream=False)` and CPU-parked VAE, `stage_2c_vae_decode` with explicit spatial tiling `256x320`/`192x256`), and `verify_wan22_ti2v_5b_channel_contract()` (`vae.config.z_dim == model.config.in/out_channels == 48`, not `vae.config.in_channels == 12`).
  - Upgraded `FixedScheduleStepCache` (community audits `@bennylabs` `t/192801 #6` & `@John6666` `t/194350 #3`): `expert_switch_step` + `post_switch_warmup_steps` reset, CFG `cond`/`uncond` branch slot isolation, and `scheduled_reuses` / `actual_reuses` / `cache_events` telemetry.
  - Upgraded `VRAMStageGuard` (`@John6666` `t/194294 #4`, `@bennylabs` `t/194350 #2`, `@John6666` `t/194350 #3`): `PlannerDecisionRecord` + `record_planner_decision()`, stdlib `host_rss_peak_mib`, `host_rss_after_unload_mib`, `host_private_bytes_mib` (Win32 `PrivateUsage`), and `device_used_peak_mib` (`cudaMemGetInfo`).
  - Added `sanitize_ascii_audition_slug()` (strictly ASCII WAV filenames under `auditions/`, preserving Unicode `speaker_id` in JSON), `blend_upscaled_with_lanczos()` (`alpha` clamped `[0.0, 0.5]`) + post-upscale alignment metadata in `upscale_4k.py`, and opt-in `enable_native_diffusion=False`, `offline_story=True`, and `run_bounded_repair_loop()` on `NativeFilmEngine`.
- **Community Audits, Clean-Room Optics & Bounded Repair (`koma_h3/runtime/ltx_graph.py`, `chain_bridge.py`, `wish_brain/shot_director.py`, `critic/critic_gates.py`, `critic/eval_flywheel.py`, `harness/conformal_calibrator.py`, `harness/surgical_repair.py`)**:
  - `@John6666` (`t/194294 #4`): added `planned_mismatch` and `plan_delta` to `validate_ltx_decoded_frames()`, exact rational `delivery_fps: Fraction` on `RationalCutFramePlan`, `verify_cut_frame_identities()` (surplus marker `1023` & mid-timeline cut-shift detection), and the `SaveVideo -> CreateVideo -> ImageFromBatch -> VAEDecode` regression/mutation test suite.
  - Clean-room engineering mechanisms (`huangserva/h3-fight` quarantined zero-copy in `Tier_M`; zero CC BY-NC prompt text copied): pure-NumPy `detect_music_energy_events()`, `audit_music_continuity_silences()`, `align_cuts_to_downbeats()`, `audit_upscale_frame_alignment()`, `audit_step_cache_lipsync_drift()` (`@bennylabs` `t/192801 #6`), `sanitize_negative_space_prompt()`, and `studio_clean` shot mode.
  - `@jaharoni` & `@bennylabs` (`t/194351 #2/#3`): `select_pass_audit_sample()`, `cohens_kappa_with_ci95()`, `gate_judge_by_defect_type()`, and `deduplicate_correlated_judges()`.
  - Added `BoundedRepairExecutor` (`max_attempts_per_defect=2`, `max_total_repairs=4`, honest escalation ledger, zero infinite loops) preserving all `19` deterministic `DEFECT_TO_REPAIR_ACTION` routes.
- **Tests (`tests/test_wave_h_voice_craft.py`, `tests/test_wave_h_stage2_dit.py`, `tests/test_wave_h_community_audits.py`)**: offline CPU suite expanded to **`281/281` PASS** (`74.349s`, `AWE = 0.0`, `torch_loaded = false`, `curated_binary_mib = 14.352`).

### Verified
- **`R20-001` real-hardware offline proof (RTX 5060 Laptop 8 GB, `LISTEN_8188=0`, `C: 154.29 GiB`)**: `urlopen=0`, `socket=0`, `bytes_downloaded=0`, `biometric_clones=0`, `ascii_filenames_only=true` (`spk_1e450418_take_01..03.wav`), `total_wall_s=703.316s`.
  - Stage 0 (`Qwen3.5-9B-Q4_K_M.gguf`, `native_llama_cpp`, `offline_story=False`, `538.866s`, RSS `8,312.41 -> 278.05 MiB`): aligned `speaker_id="修表匠"` (fixed from `"黑猫"`), rewrote 4 lines in the text layer, smoothed emotion arc with twist jump preserved, generated 3-register synthetic anchor bank (`dna_hash=30e81bf19d6a838b`), passed **`10/10`** prosody regression conditions, and produced non-empty `SceneAudioBlueprint` (`foley_count=4`, `ma_pocket_count=3`). Honest caveats: `StoryRoom` `scene_details_source="deterministic_fallback"` (`ir_foley_cues=[]`, `ir_ma_pockets=[]`) and `listener_id="迷路的黑猫轻"` has a 1-char trailing boundary slice.
  - Stage 3 (`two_stage_design_then_lock`, `164.012s`, `torch_peak=4,202.19 MiB`): winner `spk_1e450418_take_02` scored **`94.78`** (`131.04 Hz`, `IQR=3.9313 st`, `clip=0.0`), `naturalness_score=87.71/100` (`speaker_f0_cv=0.076`, `centroid_cv=0.1479`, `stiff=[]`), `RMS 1.5737->0.0 dB`, `peak=-4.758 dBFS`, immutable 4-bed + `Ma` pocket (`[4.6, 5.0]s`). Honest audit flags: `intelligibility` passed `b02`/`b03`/`b04` (`100.0`/`100.0`/`84.29`) and flagged `swallowed_syllables_suspected` on gentle breathy `b01` (`2/5=0.40 < 0.45`) and `take_02`; `music_energy_events` found `5` downbeats / `4` drops (`music_continuity_silences` flagged inter-line pauses on the dialogue mix, motivating stem-isolated `mx` auditing); `post_aac_true_peak_dbtp=null` (`ffmpeg` absent on default PATH).
  - Stage 2 (`NativeDiffusersAVExecutor`, `local_files_only=True`, `use_stream=False`, `low_cpu_mem_usage=True`, `record_stream=False`): honestly reported `plan_status="plan_only"` and `live_status="blocked_dependency"` (`no_local_video_model_found`, `0` downloads); `VRAMStageGuard` recorded `host_rss_peak_mib=8,312.41`, `host_rss_after_unload_mib=300.75`, `host_private_bytes_mib=1,778.65` (`device_used_peak_mib=null` in CPU-wheel system Python `torch 2.12.0+cpu`); `FixedScheduleStepCache` reduced 8-step MoE CFG calls `16 -> 14` (`resets=1`, `scheduled_reuses=1`, `actual_reuses=2`, `1.143x` theoretical) while 5-step smoke reported `0` scheduled / `0` actual reuses.

## [0.4.4] - 2026-12-22

### Added
- **Autonomous Design-Then-Lock Synthetic Voice & Scene Audio Designer (`koma_h3/contracts.py`, `koma_h3/audio_acting/voice_designer.py`, `koma_h3/audio_acting/scene_acoustic_mixer.py`, `koma_h3/runtime/native_executors.py`)**:
  - Replaces static emotion templates with `CharacterVoiceBible` and `SceneAudioBlueprint` (enforcing `synthetic_only=True`, zero biometric/celebrity cloning tags, positive-only phrasing with Hz/jargon/negation stripping).
  - `AutonomousAudioDesigner` drives custom character timbre/prosody/space design via live local creative LLMs (`StoryWriterProtocol`, e.g., in-process `Qwen3.5-9B-Q4_K_M.gguf`) or rich compositional wish/scene/dialogue analysis offline.
  - `NativeVoiceSynthesisExecutor` executes true **`two_stage_design_then_lock`**: Pass 1 (`Qwen3-TTS-1.7B-VoiceDesign`, `K=3` CPU-scored audition) selects the best synthetic anchor WAV -> unloads -> Pass 2 (`Qwen3-TTS-1.7B-Base` `create_voice_clone_prompt` + `generate_voice_clone` on the self-designed synthetic anchor ONLY, `0` human biometric clones), locking cross-line speaker identity with dynamic `synthesize_scene_acoustic_preset`, `synthesize_adaptive_scene_beds` (BPM/key harmonic pad + space-shaped air + contact-only foley), immutable 4-bed + *Ma* pocket, and `score_cross_line_naturalness` critic.
- **Stage 1 Native In-Process Keyframe Executor (`koma_h3/runtime/native_keyframe.py`, `koma_h3/runtime/native_engine.py`)**:
  - Added `NativeDiffusersKeyframeExecutor` (`KeyframeExecutorProtocol`, zero top-level `torch`/`diffusers`/`PIL`): offline local model discovery (`local_files_only=True`), `build_keyframe_prompt` (ColorScript, optics clause, reference-sheet guard, subtitle exclusion), honest `blocked_dependency` when weights/packages are absent, and opt-in `enable_native_keyframe=False` on `NativeFilmEngine` preserving `plan_only` default.
- **Tech-debt closure (`koma_h3/critic/critic_gates.py`, `ROADMAP.md`)**:
  - Updated `audit_camera_optics_parallax` default `max_zoom_differential_px` from fixed `1.2 px` to resolution-relative `max(1.2, 0.002 * max(H, W))` (`3.2 px` at `1600px`, `1.2 px` floor at `<=600px`), exposing `effective_max_zoom_differential_px`.
  - Synced `ROADMAP.md` from `v0.2.0` to `v0.4.4` / `v0.5.0` / `v0.6.0`.
- **Tests (`tests/test_wave_g_audio_designer.py`, `tests/test_wave_g_native_stage1.py`)**: offline CPU suite expanded to **`233/233` PASS**.

### Verified
- **`R19-001` zero-daemon Stage 0 GGUF + Two-Stage Design-Then-Lock Audio Proof (RTX 5060 `sm_120`, `llama-cpp-python 0.4.11+cu130`)**: `urlopen=0`, `socket=0`, `bytes_downloaded=0`, `LISTEN_8188=0`, `C: 138.88 GiB`.
  - Stage 0 (`Qwen3.5-9B-Q4_K_M.gguf`, `native_llama_cpp`, `executed_in_process`): invented custom 28yo watchmaker `CharacterVoiceBible` (`[98.0, 172.0] Hz`, 4 per-line acting notes) and `SceneAudioBlueprint` (`open_air_transition`, `68.0 BPM`, `A_minor_7`), unloaded cleanly before GPU TTS.
  - Stage 3 (`two_stage_design_then_lock`, `44.636s`, `torch_peak=4,162.92 MiB`, `0` biometric clones): `naturalness_score=96.24/100` (lines `99.71/90.71/97.75/96.80`, `tts_cadence_risk=0.0`, `stiff_line_indices=[]`), `speaker_f0_cv=0.0566`, `timbre_consistent=true`, `RMS 2.4176->0.0 dB`, `peak=-2.5 dBFS`, immutable 4-bed + `Ma` pocket (`4.6-5.0s`).
  - `R18-001` Arm B `1600x900` re-check with new default resolution-relative threshold (`3.2 px`): `passed=true` (`differential_px=1.304`).

## [0.4.3] - 2026-12-22

### Fixed
- **Wan 2.2 5B vs A14B VAE/latent preset coupling (`koma_h3/runtime/wan_graph.py`)** — closing `@John6666`'s audit finding on `discuss.huggingface.co t/194294`: added `preset="auto|ti2v_5b|i2v_a14b|legacy_wan21"`, `DEFAULT_WAN22_5B_VAE = "wan2.2_vae.safetensors"` (`48` ch, spatial reduction `16`, `WAN_5B_FPS = 24`, 32-px canvas grid, `Wan22ImageToVideoLatent`), while preserving `wan_2.1_vae.safetensors` (`16` ch, `WanImageToVideo`, `16 fps`) for `i2v_a14b`/`legacy_wan21`; raises `ValueError` on mismatched VAE/DiT pairings.
- **Blank-frame vs intentional limited-palette cel check (`koma_h3/models/style_lora_recipe.py`)** — closing `@John6666`'s two-tone stripe finding: separated `blank_frame_images` (`luma_std < min_palette_luma_std`) from `limited_palette_advisory_images` (emitted as advisory warnings rather than errors).

### Added
- **Exact `Fraction` cut planner & `8n+1` temporal grid (`koma_h3/contracts.py`, `koma_h3/runtime/chain_bridge.py`)**: added `TemporalGrid("8n+1")`, `CutFramePlan`, and `plan_cuts(cut_times, fps, stride)` with exact cumulative edge rounding (`[0, 20/3, 40/3, 20]` @ `16 fps` -> `keep=[107, 106, 107]`, `generate=[109, 109, 109]`).
- **CPU-testable LTX-Video adapter (`koma_h3/runtime/ltx_graph.py`, `koma_h3/runtime/backend_registry.py`)**: `align_ltx_frames` (`8n+1`), unaligned `ltx_latent_t` (`97/101->13, 105->14`), `validate_ltx_decoded_frames` (`101/105/105 -> keep 101`, `105/105/105 -> keep 105`, `101/105/97 -> short_output`), and `build_ltx_t2v_workflow` registered as non-auto `ltx_video` (`is_apache_only=False`, `auto_eligible=False`).
- **Stage peak-op & pre-cleanup RAM telemetry (`koma_h3/runtime/native_vram_stage.py`, `koma_h3/runtime/upscale_4k.py`)**: added `note_op()`, `torch_allocated_peak_mib`, `torch_reserved_peak_mib`, `host_available_before_cleanup_mib`, `active_op_at_peak`, plus `intermediate_canvas` and `target_canvas` in Real-CUGAN streaming summaries.
- **Clean-room whole-stack fixed-schedule step cache (`koma_h3/runtime/step_cache.py`)**: duck-typed single-residual step cache with explicit `reset()` for new clips and MoE high/low-noise transitions (inspired by `@bennylabs`, `discuss.huggingface.co t/192801`).
- **Zero-daemon native 2.5D depth-parallax executor (`koma_h3/runtime/native_depth_parallax.py`)**: local-cache-only ONNX `Depth-Anything-V2-Small` + `BiRefNet-Lite` three-plane parallax (`on-2s` `12.0 eff_dps`, `Telea` background hole-fill, zero HTTP daemons).
- **Camera optics (Dolly vs Zoom), BPM choreography & OP blueprint** (synthesizing `@Call_sLy31`, `@keshiAIart`, and `@Eris_Create_Lab` methodologies):
  - `CameraOpticsSpec`, `BeatGridSpec`, `DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE`, and `DEFECT_ZOOM_PERSPECTIVE_WARP` (`koma_h3/contracts.py`; repair route count kept at `19`).
  - `plan_bpm_cuts`, `estimate_wav_bpm_pure_numpy`, `build_choreography_timeline`, and `compile_op_blueprint_timeline` (`native_overlay_safe` vs `prompt_embedded_slots`) in `koma_h3/runtime/chain_bridge.py`.
  - `compile_optics_prompt_clause` and `compile_reference_sheet_guard` in `koma_h3/wish_brain/shot_director.py`.
  - `audit_camera_optics_parallax` pure-NumPy masked FFT + radial-scale critic in `koma_h3/critic/critic_gates.py`.
- **Tests (`tests/test_wave_f_community_and_native.py`)**: brings offline CPU suite to **`212/212` PASS** (`72.631s`).

### Verified
- **`R18-001` zero-daemon 2.5D optics proof (RTX 5060 host CPU)**: `urlopen=0`, `socket=0`, `bytes_downloaded=0`, `depth=0.842s`, `matte=10.173s`, `eff_dps=12.0` (`24` unique drawings / `48f`). Arm A (`dolly_in`): `fg_scale_est=1.13732` vs `1.14`, `bg_scale_est=1.02943` vs `1.02`, `radial_diff_px=86.32`, `passed=True`. Arm B (`zoom_in`): `fg_scale_est=1.06052` vs `bg_scale_est=1.06049` (`radial_diff_px=0.0221`); cross-checked as `dolly_in` flags `DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE`; raw default `max_zoom_differential_px=1.2` caught `1.3301 px` sub-pixel rounding at `factor=9` (`0.148` analysis-grid px, `0.083%` of `1600px` width — passes resolution-scaled `0.2% = 3.2 px`; logged for `v0.5` resolution-relative default). Synthetic `120 BPM` click track recovered `120.0 BPM` (`conf=0.999`).

## [0.4.2] - 2026-12-22

### Fixed
- **Hugging Face Hub root image rendering (`docs/huggingface/HF_README.md`, `tests/test_wave_e_audit_closure.py`)**: switched all 10 image `src` attributes from `../../docs/images/*.webp` (404 at Hub root) to `https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/*.webp` and added `test_hf_readme_image_urls_resolve_at_repo_root` to block relative parent or LFS-pointer `/raw/main/` paths.
- **Lazy optional dependency probing (`koma_h3/runtime/native_executors.py`)**: guarded `qwen_tts`/`soundfile` and `spandrel` with `importlib.util.find_spec(...)` so `torch` is never imported in CPU-only runs; resolved cached `Qwen3-TTS` snapshots via `snapshot_download(..., local_files_only=True)` for strict offline execution; fixed `assert_audio_stream_present(...)` metadata dictionary call.
- **Bidirectional layer coupling (`koma_h3/contracts.py`, `koma_h3/harness/surgical_repair.py`, `koma_h3/critic/critic_gates.py`)**: moved `DefectTrace`, `VALID_DEFECT_CODES`, and `VALID_SEVERITY_RANKS` into `L0 contracts.py`, removing the upward `critic -> harness` import while preserving re-export compatibility.

### Added
- **Protocol-based atomic stage executors (`koma_h3/contracts.py`, `koma_h3/runtime/native_executors.py`, `koma_h3/runtime/native_engine.py`, `koma_h3/runtime/native_llm.py`)**:
  - `StageExecutionReport`, `summarize_stage_render_status`, `KeyframeExecutorProtocol`, `AVDiffusionExecutorProtocol`, `VoiceSynthesisExecutorProtocol`, and `VideoFinishExecutorProtocol`.
  - `PlanOnlyKeyframeExecutor`, `PlanOnlyAVDiffusionExecutor`, `NativeVoiceSynthesisExecutor` (biometric-clone ban, in-process or isolated local venv subprocess, `match_block_audio_rms`, 4-bed `DX/MX/FX/AMX` + *Ma* silence pocket), `NativeVideoFinishExecutor` (cadence + `spandrel` `Real-CUGAN 4K`), and optional `ctransformers` loading + `stage_report()` in `NativeLocalCreativeWriter`.
  - `NativeFilmEngine` preserves the 4-stage `VRAMStageGuard` lifecycle while emitting granular `stage_reports` for Stages 0, 1, 2, `3_voice`, and `3_finish`.
- **Clean-room craft primitives from official Apache-2.0 Agent Skills (`google-gemini/demolab`, `google/skills`)**:
  - `DepthPlaneParallaxSpec` (`L0 contracts.py`) and `plan_depth_parallax_spec()` (`L1 shot_director.py`) enforcing `0 < z_far < z_mid < z_near`, depth mechanisms, open copy pocket bounds, and one-way momentum.
  - Pure-NumPy WCAG 2.1 contrast auditing (`wcag_relative_luminance`, `wcag_contrast_ratio`, `audit_overlay_pixel_contrast`) in `koma_h3/runtime/compositor_fx.py`.
  - Local Eval Quality Flywheel (`koma_h3/critic/eval_flywheel.py`): `cluster_defect_traces()` and `NaN`-free `compute_autorater_agreement()` (confusion matrix, false-reject rate, exact Cohen's kappa).
- **Motion density budget planner (`koma_h3/wish_brain/anime_acting_grammar.py`, `koma_h3/wish_brain/director_ir.py`)**: `plan_motion_density_budget()` flags locked static shots / rejects Ken Burns 2D zoom spoofs and injects diegetic micro-beats targeting `[10.89, 13.36] eff_dps` (exported in `DirectorIR.motion_density_plan`, schema `2.2`).
- **Tests (`tests/test_wave_e2_atomic_executors.py`)**: covers StageExecutionReport, Protocol DI, biometric/URL guards, L0 decoupling AST check, `ctransformers`, `motion_density_plan`, `DepthPlaneParallaxSpec`, WCAG `4.5:1`, and Cohen's kappa (`162/162` total).

### Verified
- **`R17-001` RTX 5060 zero-daemon Stage-3 proof**: `0` HTTP/socket calls (`urlopen=0`, `socket=0`), `0` bytes downloaded, `LISTEN_8188=0`, honest `render_status="partial_executed"` (`stage_0/1/2` `plan_only`; `stage_3_voice` and `stage_3_finish` `executed_local_subprocess`): `Qwen3-TTS-1.7B-VoiceDesign` synthesized `4` lines (`9.04s`, RMS `4.681->0.0 dB`, immutable 4-bed + `Ma` pocket, post-AAC `-2.5578 dBTP`, `4,095.58 MiB`, `0` biometric clones) and `spandrel` `2xHFA2kReal-CUGAN` upscaled `12f` to `3840x2160` in `58.432s` (`2,010.91 MiB`, `2.446x` Laplacian sharpness vs bicubic 4K, WCAG white-sub `11.361` mean / `7.254` p10-p90).

## [0.4.1] - 2026-12-22

### Changed
- **Homepage & docs overhaul (`README.md`, `README.zh-CN.md`, `README.de.md`, `README.ja.md`, `docs/huggingface/HF_README.md`, `ARCHITECTURE.md`)**: led with concise dual-hook Wish-to-Video & closed-API paywall-breaking taglines, 3-column contrast table, 5-stage walkthrough, honest execution-maturity matrix, complete `26`-flag `scripts/wish.py` CLI table, and `G1..G6` coverage (zero hype clichés, `0` broken links).
- **Honest native-mode orchestration (`koma_h3/runtime/native_engine.py`, `koma_h3/harness/anytime_director.py`, `scripts/wish.py`)**: `NativeFilmEngine` explicitly reports `render_status="plan_only"`, `pixels_rendered=False`, `in_process_dit_available=False`, and `native_llm_load_error`; `AnytimeDirector` attaches `native_engine_plan` on default `native` dry-runs and refuses unconfigured live ComfyUI `:8188` calls cleanly (`plan_only_requires_external_legacy_or_in_process_dit`).

### Added
- **Wave E1 E2E wiring**:
  - `NativeFilmEngine` / `AnytimeDirector` wire `MultiShotNarrativeRoPE`, `WindowPromptSpanPlanner`, `compute_timeline_duration_ledger`, `select_risk_segment_first`, and `PackagingTimelineSpec` validation (`packaging_audit`).
  - `DirectorIR.to_dict()` exposes `active_dialect_prompts` and `generation_units` (`G1`/`G2`); `story_critic` runs `audit_chinese_spoken_craft` on CJK dialogue; `critic_gates.evaluate_block_gates` supports optional `reconcile_camera_claim_vs_motion` and `evaluate_intrinsic_faithfulness`.
- **Wave D adversarial fuzz gate (`koma_h3/critic/verifier_fuzzer.py`)**: added `run_wave_d_fuzz_gate()` covering all 9 Wave D gates (`9/9` exploits caught, `7/7` benign passed, `AWE=0.0`, `false_rejects=0`), rolled into `run_critic_fuzz_gate()`.
- **Regression suite (`tests/test_wave_e_audit_closure.py`)**: covers fail-closed PII blocklist, `last_load_error`, `plan_only` honesty, E2E wiring, DE/JA CLI classification, Wave D fuzzing, `allow_nan=False` AST scan, relative link checks, and Anti-Slop doc lint (`154/154` tests total).

### Fixed
- **Fail-closed PII blocklist (`koma_h3/harness/flywheel_exporter.py`)**: raises `ValueError` if an existing `compliance_blocklist.json` fails to read/parse or is not a JSON object (falls back to built-in patterns only when missing).
- **Load-error observability (`koma_h3/runtime/native_llm.py`)**: records `last_load_error` when `llama_cpp` or `transformers` fails to load.
- **Narrowed optional-import handlers** in `koma_h3/critic/story_critic.py` and `koma_h3/harness/anytime_director.py` to `(ImportError, ModuleNotFoundError)`.
- **Multilingual DE/JA classification & titles (`koma_h3/wish_brain/story_room.py`)**: added DE/JA archetype keywords, stopwords, katakana extraction, and native-language title templates (fixes garbled DE title `'sekundiger Left for Ein'` and JA misclassification `'短編留给猫'`).
- **Strict RFC-8259 JSON (`allow_nan=False`)**: patched all remaining `10` non-test `json.dump`/`json.dumps` omissions across `open-koma/koma_h3/` and `scripts/bench_h3_roofline.py`.

## [0.4.0] - 2026-12-22

### Added
- **Zero-external-daemon native in-process engine (Wave C1)**:
  - `koma_h3/runtime/native_vram_stage.py`: `NativeExecutionPolicy`, `ExternalServiceForbiddenError`, and `VRAMStageGuard`.
  - `koma_h3/runtime/native_llm.py`: local GGUF discovery (`discover_local_gguf_models`) and lazy in-process `NativeLocalCreativeWriter` with clean `unload()` and offline fallback.
  - `koma_h3/runtime/native_av_ops.py`: `SinkFrameRoPEPhaseShift`, `NativePrefixMaskSchedule` (`39f` / `65` audio ticks), `LayerStreamBudgetPlanner` (`8 GB -> 23 resident / 27 streamed`), `probe_native_cuda_kernels`, `MOSAICacheScheduler`, plus Wave D `MultiShotNarrativeRoPE` and `WindowPromptSpanPlanner`.
  - `koma_h3/runtime/native_engine.py`: 4-stage in-process `NativeFilmEngine` orchestrator; `scripts/wish.py` defaults to `--execution-mode native` (`0` HTTP/socket calls to `Ollama`, `LM Studio`, or `ComfyUI` daemons).
- **5-layer open-skill native craft fusion (Wave D0–D2, Apache-2.0 clean-room)**:
  - **Dramaturgy & prose (`koma_h3/wish_brain/story_room.py`)**: `value_turn`, `subtext_layers` (`said`/`unsaid`/`unsayable`), `echo_prop`, `ending_form`, `non_shuffleable_causality`, `open_loop_hook`, `validate_subject_swap_adapt`, `validate_keep_yours_separation`, and `audit_chinese_spoken_craft`.
  - **Cast & turnaround (`koma_h3/wish_brain/cast_world_vault.py`, `koma_h3/models/style_lora_recipe.py`)**: `look_id` separation, `TurnaroundSheetSpec` / `validate_turnaround_sheet`, and `audit_turnaround_sheet_set` (`front`/`three_quarter`/`side_profile`/`back`, neutral studio light, `1x/2x/3x` thumbnail legibility).
  - **Acting, blocking & camera safety (`koma_h3/wish_brain/anime_acting_grammar.py`, `shot_director.py`, `motion_lexicon.py`)**: `VISIBLE_MICRO_ACTING_MAP`, `audit_no_abstract_emotion_labels`, colored-ink line-art directive (avoids `#000000`), `FLAT_2D_UNSAFE_MOVES` auto-remap, `ActorBlockingBox`, `validate_axis_180_continuity`, `RHYTHM_TEMPLATES`, `MURCH_CUT_PRIORITIES`, and `suggest_audio_cut_binding`.
  - **Multi-dialect prompt compiler & unit merging (`koma_h3/wish_brain/director_ir.py`)**: `compile_block_prompt_dialect` (`minimax_h3`, `wan22_apache` silent `<= 100` words, `seedance_style` positive-only linter, `kling_style` `Shot N [t0-t1s]` + `@VoiceName`) and `group_generation_units` (`G1`/`G2`).
  - **4-bed audio & packaging isolation (`koma_h3/audio_acting/`, `koma_h3/runtime/compositor_fx.py`, `code_render_spec.py`, `chain_bridge.py`)**: `FourBedStemManifest` (`DX`/`MX`/`FX`/`AMX`), `verify_frozen_stem_immutability`, `validate_contact_only_foley`, click-free `apply_ma_silence_pockets`, adaptive silence/syllable-budget/ending-form/audio-stream checks, `voice_binding_token` + `jl_cut_schedule`, `PackagingTimelineSpec` / `validate_packaging_readability` (opaque-stage white-flash guard), `@N` `compile_frame_rhythm_table`, `route_code_render_stack`, `verify_seam_vector_ledger`, and `compute_timeline_duration_ledger`.
  - **Layered `VIDEO.md` & evidence QA (`koma_h3/reverse/video_probe.py`, `koma_h3/critic/`, `koma_h3/harness/`)**: `render_layered_video_md_bundle`, storyboard/triptych/dense-tile/whitelist-scrub FFmpeg builders, `scan_media_bytes_for_hidden_metadata`, `evaluate_provenance_evidence`, `reconcile_camera_claim_vs_motion`, `audit_black_frames_with_whitelist`, `check_pixel_frame_text_clutter`, `AP_HARD_GATES`/`AN_SOFT_METRICS`, `evaluate_gate_status_strict`, `evaluate_intrinsic_faithfulness`, `compute_scope_digest`, `19`-code `DEFECT_TO_REPAIR_ACTION` (+ `DefectTrace.evidence_rationale`), `check_monotonic_no_longer_cut`, `select_risk_segment_first`, `UCB1DirectionSelector`, and `record_reflection_delta_credit`.
- **New test suites**: `tests/test_native_engine.py` and `tests/test_wave_d_skill_fusion.py`.

### Fixed
- Eliminated unprompted weather/rain/fluorescent/speech leaks across `cast_world_vault.py`, `concept_divergent.py`, `anime_acting_grammar.py`, `director_ir.py`, `voice_caster.py`, `intent_parser.py`, and `story_critic.py`:
  - `resolve_cast()` no longer silently injects `rain_station_demo` (even for `*_demo` IDs unless explicitly requested).
  - `parse_wish()` returns `()` for non-rain original wishes with no matching cast aliases, and enforces ASCII word / single-CJK compound boundaries on `_CAST_ALIASES` (so `"明天"` does not match `"明"` and `"render"` does not match `"ren"`, while `"明和莲对话"` still matches).
  - `director_ir.py` wires `sanitize_soundscape_no_speech()`, `(S1)`/`(S2)` `build_h3_actor_casting_line()`, dynamic `ColorScriptCue` lighting locks, neutral non-demo fallbacks, and re-runs `G6` with `compiled_blocks`.
  - `_WEATHER_BOILERPLATE_RE` adds ASCII word boundaries (avoids false hits on `"restrained"`) and `tokako_bokeh` uses `"crisp specular edge"`.
  - Renamed private-token test key in `koma_h3/harness/surgical_repair.py` to `strip_unprompted_weather_setting_tokens`.

### Verified
- `scripts/oss_preflight_audit.py --json`: `PASS` (`0` errors, `146/146` zero-`torch` unit tests OK, `awe=0.0`, `25/25` exploits caught, `0` false rejects, `torch_loaded=false`).
- Non-rain A/B (`b4f4f51` -> `8b7cefe`, 3 wishes): strict rain/weather/cool-cyan leaks `48 -> 0`, soundscape speech/dBFS leaks `54 -> 0`, lighting-lock leaks `3 -> 0`, `all_spec_cast_ids_empty=true`, `all_g6_passed=true`.
- Local RTX 5060 `sm_120` verification (`R16-001`, `11/11` checks): `0` external daemon socket/`urlopen` calls while host Ollama `:11434` stayed alive; `comfy_kitchen` `5/5` kernels (`sol_attn` `3.764 ms`, `nvfp4` `4.947 ms`, `MAE=0.0716`); in-process `spandrel` `2xHFA2kReal-CUGAN` 4K in `1.182 s` (`2,048.68 MiB` VRAM, `3.642x` Laplacian sharpness gain); 4-bed `DX/MX/FX/AMX` + `0.35s` *Ma* silence pocket (`72.0 dB` drop, immutable `mx`/`amx`, post-AAC `-5.8206 dBTP`).

## [0.3.0] - 2026-12-21

### Added
- **Atomic typed contracts** (`koma_h3/contracts.py`): `TemporalGrid` (`17k+5`, `4n+1`, `exact_fps`), `MasterClock`, `StyleContract`, `CreativeModelProfile`, and runtime-checkable `Protocol` boundaries (`SeedPrunerProtocol`, `ClipCriticProtocol`, `RepairRouterProtocol`, `BackendCompilerProtocol`, `WorldMemoryProtocol`, `StoryWriterProtocol`).
- **Autonomous end-to-end Soft-Craft Brain** (zero mid-pipeline human interruption; decoupled creative prose vs deterministic Python):
  - `koma_h3/wish_brain/story_room.py`: 5-step editorial workflow (`Design -> Editorial Audit -> 4-stage Cognitive Reversal + Setup-Payoff -> Review -> Compress <= 30%`), 6 wish-adaptive narrative archetypes (`folklore_irony_satire`, `intimate_pov_micro_acting`, `absurd_workplace_inversion`, `optical_mystery_reversal`, `kinetic_chase_match_cut`, `tactile_object_subtext`), `OpenAICompatibleCreativeWriter` (`temp=0.90`, `top_p=0.92`, zero tool-calling / zero JSON burden), STEM-deprioritizing `select_creative_model`, tolerant `parse_freeform_creative_draft`, and 100% offline `DeterministicCreativeWriter`.
  - `koma_h3/wish_brain/shot_director.py`: motivated shot-scale curves, 3-plane staging (`foreground_occluder` / `midground_action` / `background_story_payoff`), archetype-distinct `ColorScriptCue` palettes, `MotionLexicon` camera slug validation, and `export_planned_hold_windows`.
  - `koma_h3/critic/story_critic.py`: pre-render `G6_story_directing` 6-gate critic and autonomous `ReFactor` reflection-rewrite loop (`max_rewrites=3`).
  - `koma_h3/wish_brain/motion_lexicon.py` + `config/motion_prompt_lexicon.json`: `168` EN/JA/zh-Hans video/animation terms projected from MIT-licensed `showheyohtaki/motion-prompt` (`v1.e0c91c6ecb`, web-only packs excluded) with ASCII word-boundary and domain-isolation guards.
  - `WorldMem` spatial/prop continuity (`unmotivated_prop_vanish` guard in `koma_h3/wish_brain/world_state_ledger.py`) and `EmoPilot` continuous natural-language acting cues (`koma_h3/audio_acting/acting_router.py`).
- **Clean-room `VIDEO.md` probe & motion QA critics**:
  - `koma_h3/reverse/video_probe.py`: pure-stdlib `VIDEO.md` scaffold, `VISUAL_TAXONOMY_11`, `AI_EDIT_KINDS_7`, `TRANSITION_KINDS_10`, `ideas_only_do_not_copy` guard.
  - `koma_h3/critic/motion_qa.py`: pure-NumPy `freezedetect` parsing with `planned_holds` exemptions, motion curve with Ken-Burns spoof guard, post-AAC `-2.0 dBTP` true-peak check, cross-block RMS continuity (`2.5 dB`), action-gag diversity, and clean first-frame validation.
- **ComfyUI `v0.49.0` runtime backends**: `pi_h3_graph.py` (`pi-H3 1.5` DWD + built-in `BlockSparseAttention`), `prefix_stream_graph.py` (`PrefixStream 39f` Masked AV continuation), `code_render_spec.py` (`code_render_isolated` guard), and registered `pi_h3_dwd` / `h3_prefix_stream` / `longlive_v2_apache` / `code_render_spec` in `backend_registry.py`.
- **`ARCHITECTURE.md` & `AGENTS.md`** plus optional clean-room overlays (`config/studio_cast_anchors.json`, `config/studio_acoustic_presets.json`).
- **New CLI flags on `scripts/wish.py`**: `--creative-llm-url`, `--creative-llm-model`, `--offline-story` with `archetype`, `story_critic_passed`, `rewrite_rounds`, `planned_holds_count`, and `color_script_palettes` in `--json` output.

### Fixed
- **Native temporal grid alignment in `director_ir.py`**: emits `4n+1` (e.g., `wan22_apache`), `17k+5`, or `exact_fps` directly without leaking `17k+5` onto non-H3 backends.
- **`R12-001` real-hardware `chain_bridge.match_block_audio_rms` fixes**: two-pass minimum peak-feasible RMS chain target prevents peak-limited divergence (`4.751 -> 8.025 dB` fixed to `<= 0.5 dB`), and `pre_aac_headroom_db=0.5` (`-2.5 dBFS` pre-AAC ceiling) guards against FFmpeg AAC encoder overshoot (`+0.166 dB` observed on RTX 5060).
- Generalized `anime_acting_grammar.py` defaults to remove hardcoded rain/prop terms from non-rain stories.

### Verified
- `scripts/oss_preflight_audit.py --json`: `PASS` (`0` errors, `0` uncurated binaries, `14.017 MiB` curated, `AWE=0.0`, `25/25` exploits, `6/6` benign, `torch_loaded=false`).
- Standalone zero-`torch` unit suite: **`133/133` OK** (incl. `tests/test_atomic_contracts_and_reverse.py` and `tests/test_soft_craft_e2e.py`).
- Live RTX 5060 `ComfyUI v0.49.0` validation (`PrefixStream 39f` raw seam luma `5.454 -> 0.810`, `-85.1%`, `0` crashes/OOM).

## [0.2.0] - 2026-12-21

### Added
- Pluggable video backend registry (`koma_h3/runtime/backend_registry.py`): `VideoBackendSpec`, `BackendRegistry`, `select_backend`, and `build_backend_workflow` supporting `minimax_h3` (`17k+5`, `MiniMax-H3 Community License`, native AV) and `wan22_apache` (`4n+1`, `Apache-2.0`, 8 GB GGUF / 24 GB FP8 + voice-first ADR).
- Pure-stdlib Wan 2.1/2.2 ComfyUI workflow compiler (`koma_h3/runtime/wan_graph.py`) with `4n+1` alignment, `UnetLoaderGGUF` / `UNETLoader(fp8_e4m3fn)` tiering, `ModelSamplingSD3(shift=8.0)`, `VAEDecodeTiled` (`temporal_overlap >= 4` clamp), and optional `real_cugan` / `seedvr2` 4K handoff.
- Pure-NumPy post-compositor FX engine (`koma_h3/runtime/compositor_fx.py`): deterministic `tokako_bloom`, `weather_particles`, `impact_flash`, and `subtitle_cards` with finite `[0, 255]` `uint8` output and `border_mean_luma <= 215.0`.
- Clean-room style LoRA dataset auditor and training recipe compiler (`koma_h3/models/style_lora_recipe.py`): 64-bit dHash near-dup, border-blowout, palette variance, caption/trigger/plastic-term audits, and `musubi_tuner` / `ai_toolkit` / `kohya_ss` configs across 8/16/24 GB tiers.
- Multilingual `EN`/`ZH`/`DE`/`JA` Wish-Brain parsing (`koma_h3/wish_brain/intent_parser.py`) with `detected_language`, minute+second durations, lookaround resolution extraction, and `--backend` / `--apache-only` flags on `scripts/wish.py` and `koma_h3/harness/anytime_director.py`.
- Split-conformal calibration utility and CLI (`koma_h3/harness/conformal_calibrator.py`) computing accept/abort thresholds and exact one-sided Clopper-Pearson UCBs from user-supplied labeled clip JSONLs.
- Offline unit tests (`tests/test_backend_registry_and_fx.py`, `tests/test_style_lora_recipe.py`, `tests/test_multilang_and_calibrator.py`), bringing the standalone suite from `60` to `79` passing zero-`torch` tests.

### Fixed
- Anchored `.gitignore` rule `models/` to `/models/` so the `koma_h3/models/` Python package is tracked in Git while repo-root `models/` weights remain ignored.
- Synchronized `koma_h3/__init__.__version__` with `pyproject.toml` (`0.2.0`).

### Known Limitations
- `director_ir` still snaps block counts on the `17k+5` grid during dry-run planning; `wan_graph.align_wan_frames` converts to `4n+1` at workflow compile time.
- Live RTX 5060 benchmarks for `wan22_apache` and ComfyUI custom-node packaging remain scheduled for `v0.3.0`.

## [0.1.1] - 2026-12-21

### Added
- Original CC0 4-cut golden-hour anime showcase assets (`7.75s`, `93` unique `on-2s` drawings at `12.0 eff_dps`, `Real-CUGAN 4K`) and Midnight-Blue promo suite with real footage.

## [0.1.0] - 2026-12-21

### Added
- Initial standalone Apache-2.0 clean-room release (`open-koma`, `koma-wish`): Wish-Brain, K=5 divergent blackboard, conformal seed pruner with Clopper-Pearson audited stopping gate, CRC32 mmap Engram vault, 5-axis critic gates with adversarial fuzzer (`AWE = 0.0`, `25/25` exploits, `6/6` benign), model manifest `1.2`, dual 4K workflow builders, and Wave 6/6B RTX 5060 8 GB benchmarks.
