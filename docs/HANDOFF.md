# open-koma Session Handoff (`0.5.11.dev0` Anti-Slop Design Gates, Cadence/Seam Metrics & `release_audit_v3` Wiring)

> **Updated**: `2026-12-25` | **Version**: `0.5.11.dev0` (`Development Status :: 3 - Alpha`; prior base `65cc4d0` / `0.5.10.dev0`)
> **Remote Policy**: **Local commits only** — NO `git push`, NO PyPI/HF release until reviewed.
> **Session Hygiene**: Main session stays thin (plan/dispatch/aggregate only); delegate heavy research, browsing, coding, benchmarks, and archiving to subagents saving full receipts to scratch JSON; single browser owner per wave; no unsolicited AI-identity disclaimers in public developer threads unless platform-mandated.

## 0.00 `0.5.11.dev0` Anti-Slop Gates & Community-Hardened Metrics (Offline, Zero Push)

- **Compositor matte-safe defaults**: neutralized `contrast`/`saturation` boost multipliers in `koma_h3/satsuei/compositor.py` `_MOOD_PRESETS` and set `SatsueiFilmConfig.enable_bloom=False` (net legacy LOC delta `0`).
- **Nested-to-flat capsule adapter**: `VideoDesignCapsule.from_dict()` now accepts both flat runtime dicts and nested archive capsule schemas (including `empirical_extensions`, `pure_black_lineart_ratio_max`, and `intentional_ma_tome`).
- **New v3 Design Gates (`koma_h3/v3/design/anti_slop_gates.py`, `consistency_gates.py`, `cadence_and_seam.py`)**: tail-braking detector + `17k+5` grid overrun + `suggest_action_match_trim()`, prop subtraction (`desktop_appliance` / `faux_text_paper`), pure-black outline ratio (`<= 0.035`), centered-portrait bbox guard, typed `MicroFeatureSpec` + `diff_bible_vs_storyboard()`, fail-closed `audit_keyframe_anchor_binding()`, compound-morph two-cut splitter, keyframe-vs-motion contradiction linter, Live2D static-BG ratio (exempting `intentional_ma_tome` & `halftone_card`), `classify_on_twos_cadence()`, and `audit_seam_sharpness_step()`.
- **Release Audit Wiring (`koma_h3/v3/continuity/release_audit_v3.py`)**: closed the `_ken_burns_zoom_suspected` (`|fg-bg| >= 0.045`) scale-drift loophole, added optional `allow_on_twos_cadence`, added `audit_video_design_bundle()`, and wired `design_bundle_report` into `evaluate_whole_film_release()`.
- **Protected Homepage Files**: strictly untouched (`README*.md`, `docs/images/*`, `promo_video/*`).

## 0.0 Prior `0.5.10.dev0` Cross-Platform CI `51774731661` Remediation & Full-Repo File Audit (Offline, Zero Push)

- **4 Cross-Platform CI Bugs Fixed**:
  1. **Windows CRLF checkout**: added `.gitattributes` enforcing `* text=auto eol=lf` and binary rules for media/weights/archives.
  2. **Python 3.10 `tomllib`**: replaced unconditional `import tomllib` with Python 3.10-safe `_read_pyproject_version()` in `tests/test_p2a_continuity_ir_and_critics.py` and `tests/test_p3_profiles_mcp_templates_and_ratchet.py`.
  3. **Linux nested-JSON DoS**: added O(N) string-literal-stripping `_check_json_depth(limit=128)` in `koma_h3/v3/mcp_server.py` (`448<=450 LOC`) before `json.loads`; extended `tests/test_p3_redteam_and_audit_regressions.py` with `depth=150` reject + benign bracket-string pass checks.
  4. **Python 3.12 Linux wheel test**: added `"setuptools>=68.0"` to `[project.optional-dependencies].dev` in `pyproject.toml` (core `dependencies = ["numpy>=1.24"]` untouched).
- **Full-Repo Audit & Strict Gate Receipts**:
  - `BOM=0`, `CRLF=0`, `NONUTF8=0`, `PY311_TOPLEVEL_HITS=0`, `CLEANROOM_LEAKS=0`, `PROTECTED_HOMEPAGE_DIFF_BYTES=0` (`vs 1d32faa`), all 9 `insightface` mentions in `koma_h3/` verified guardrails/comments only.
  - `682/682` offline unit tests PASS (`135.104s`, `CUDA_VISIBLE_DEVICES=-1`); `zero_trust --phase 3 --strict PASS` (`files=280, active_errors=0`); `loc_ratchet --strict PASS` (`v3_loc=9512<=9800, legacy_loc=51180<=51200, islands=0, violations=0`); `oss_preflight --skip-tests PASS` (`file_count=474, error_count=0`); `run_critic_fuzz_gate()` (`awe=0.0, 25/25, wave_d=9/9, false_rejects=0`).

## 0. `0.5.10.dev0` Video Design Layer (Offline Only, Zero GPU / Zero L4 Spend)

- **All Strict Gates PASS**:
  - `682/682` offline unit tests PASS (`243.769s`, `CUDA_VISIBLE_DEVICES=-1`, incl. `15` new tests in `tests/test_video_design_layer.py` reproducing all 4 R32 defects + clean-subprocess zero heavy imports on `import koma_h3.v3.design`).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=280`, `configs=6`, `total_loc=63925`, `over550=2`, `active_errors=0`).
  - `scripts/loc_ratchet_audit.py --strict`: `PASS` (`v3_loc=9505<=9800`, `legacy_loc=51180<=51200`, `adoption=0.1566`, `facades=30`, `islands=0`, `violations=0`).
  - `scripts/oss_preflight_audit.py --skip-tests --json`: `PASS` (`file_count=473`, `error_count=0`, `pending_marker_count=0`, `curated_binary_mib=14.352`).
  - `run_critic_fuzz_gate()`: `all_passed=true`, `awe=0.0`, `exploits=25/25`, `benign=6/6`, `false_rejects=0`, `wave_d_fuzz=9/9` (`torch_loaded=false`).
- **New Clean-Room Modules (zero top-level heavy imports, lazy NumPy only)**:
  - `koma_h3/v3/design/lighting_and_cel.py`: `RefSheetAntiHaloSpec`, `DirectionalLightingSpec`, `compile_neutral_ref_sheet_prompt`, `compile_directional_lighting_clause`, `audit_ref_sheet_anti_halo`, `audit_cel_saturation_and_cleanliness`.
  - `koma_h3/v3/satsuei/cel_satsuei_v3.py`: `CelSatsueiConfig`, `apply_cel_speckle_scrub`, `apply_saturation_ceiling`, `apply_directional_irotresu_and_para`, `apply_ending_breath_fade`.
  - `koma_h3/v3/design/composition_and_acting.py`: `CompositionDesignSpec`, `ActingChoreographySpec`, `EndingBreathSpec`, `CHEKHOV_MICRO_PROP_PATTERNS`, `audit_composition_and_staging`, `audit_acting_choreography_and_rhythm`, `audit_ending_breath`.
  - `koma_h3/v3/design/prop_ledger.py`: `PropInventoryEntry`, `ShotPropUsage`, `PropConservationLedger`, `audit_prop_conservation`.
  - `koma_h3/v3/design/capsule_recipe.py`: `VideoDesignCapsule` (`allow_nan=False` JSON round-trip), `YOFUKASHI_NIGHT_CAPSULE`, `audit_episode_against_capsule`.
  - `koma_h3/v3/design/__init__.py` + re-exports in `koma_h3/v3/satsuei/__init__.py` & `koma_h3/v3/__init__.py`.
- **Protected Homepage Files**: strictly untouched (`README*.md`, `docs/images/*`, `promo_video/*`).

## 1. Current Verified State (Prior Wave 5 `0.5.9.dev0` Baseline)

- **Strict Audits (`0.5.9.dev0`, Wave 5 Multi-Character Fidelity, Token Preservation & Prevention Standard)**:
  - `667/667` offline unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`, incl. `7` new tests in `tests/test_wave5_h3_fidelity_and_identity_guard.py` reproducing R31 `S04`/`S06` regressions and verifying `<Image 1..3>` + `<d>...</d>` token preservation + clean-subprocess zero heavy imports).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=274`, `configs=6`, `total_loc=62669`, `over550=2`, `active_errors=0`).
  - `scripts/loc_ratchet_audit.py --strict`: `PASS` (`v3_loc=8250<=8500`, `legacy_loc=51180<=51200`, `adoption=0.1388`, `facades=30`, `islands=0`, `violations=0`, zero v3 top-level heavy deps).
  - `scripts/oss_preflight_audit.py --skip-tests --json` + `run_critic_fuzz_gate()`: `PASS` (`error_count=0`, `AWE=0.0`, `false_rejects=0`, `exploits=25/25`, `wave_d_fuzz=9/9`, `curated_binary_mib=14.352`, `file_count=466`).
  - **New Wave 5 Modules & Critical Root-Cause Fix**:
    - **Row #0 Critical Fix (`koma_h3/v3/engines/h3_adapter.py`)**: `_strip_internal_scaffolds()` previously ran greedy `re.sub(r"<[^>]+>", " ", raw)`, silently stripping ALL `<Image 1..N>`, `<d>`, `</d>`, and `<|cutoff|>` tokens from compiled H3 prompts (affecting R30 and R31). Replaced with an explicit allowlist regex preserving official MiniMax-H3 markers while stripping HTML/script tags. Added `ref_slots`, `active_props_in_shot`, `dialogue_turns`, `cfg`, `apg_config`, `allow_turbo_at_12`, `scheduler`, `sampler_name`, and `affirmative_only` kwargs.
    - `koma_h3/v3/continuity/ref_binding_guard.py` (pure stdlib): `VALID_REF_ROLES`, `RefImageSlot`, `compile_strict_subject_definitions`, `audit_shot_ref_binding`, `sanitize_camera_move_clause`, `format_multi_speaker_dialogue_lines`.
    - `koma_h3/v3/continuity/identity_guard.py` (lazy NumPy): `audit_outfit_sleeve_bleed`, `audit_background_night_consistency`, `audit_per_shot_vlm_veto`.
    - `docs/H3_MULTI_CHARACTER_PREVENTION.md`: permanent 8-row root-cause map (Row #0–#7) and 7-step pre-flight checklist.
    - Extended `floorplan_and_critic.py` (`active_props` scoping, `extract_first_json_object`, `build_per_shot_vlm_audit_prompt`), `director_craft.py` (`max_dialogue_shot_s=5.8`, `shot_scale_spans` scale-coupled distance acoustics), `release_audit_v3.py` (`motivated_reverse_shots`, `identity_guard_reports`, `ref_binding_reports`), and `h3_shot_router.py` (`affirmative_only`).
- **`R32-wave5-h3-fidelity-colab` (*Coin Return at 2:30 AM* v2, R31-vs-R32 Before/After Benchmark, Colab L4 deleted & zero active sessions verified)**:
  - **Output Master**: `r32_wave5_neon_banter_1080p.mp4` (`1920x1080`, `695f`, `28.958s`, `31,744,230 B / 30.27 MiB`, `S01` native `1920x1080` + `S02..S06` H3 `w6a8` `cold12` -> `2xHFA2kReal-CUGAN UpCunet2x` -> `INTER_AREA 1920x1080`, `sharpness_audit: PASS`, `lap_native=95.321`, `lap_ref_720=189.802`, `sharpness_ratio=0.5022`).
  - **1-Shot `S04A` Hero A/B (`90f`, `1024x576`, `seed=5204`)**: `cold12` (`12 steps, CFG=1.0, sv=6, sa=4, beta`, `357.7s` cold) decisively beat `base` (`16 steps, CFG=2.5+APG, sv=8, sa=3, simple`, `597.6s`): `outer_body_diff 3.3423 vs 1.9048`, `motion_curve_active_ratio 0.9213 vs 0.1685`, `max_freeze_run_s 0.0s vs 0.0417s`, `stutter_ratio 3.5672 vs 4.2127`, `p95_end_diff 165.0 vs 101.0`, crisp finger-tap acting, `~2x` faster. Selected `cold12` for all remaining shots (`S02` `443.9s`, `S03` `318.2s`, `S04B` `213.1s`, `S05` `405.2s`, `S06` `408.4s`; zero re-rolls needed).
  - **All R31 P0/P1/P2 Defects Eliminated Visually & Verified by Per-Shot VLM Veto**:
    - `ref_binding`: **`6/6 PASS`**; `drama_audit: PASS []`; `cinema_audit: PASS []` (`ECU/INSERT/MCU/OTS_A/OTS_B/WS`); `evidence_audit: PASS []`.
    - **`Qwen2.5-Omni-7B` Per-Shot VLM Veto (`StoppingCriteria` + balanced JSON extraction)**: **`6/6 PASS` (`defects=[]`, `trailing_garbage_detected=False`, exact headcount `2/2/2/1/2/2`, zero refusal loop, zero `S07` hallucination)**.
    - **`S02`**: explicit light cream slip-on slippers (zero loafers), full-length dark-violet track pants (zero shorts), zero pink polka-dot noise, `frz=0.0s`. **`S03`**: empty hand poking button (zero spoiler can), `acting: PASS []`. **`S04A/S04B`**: zero gender-swap, zero briefcase male student, zero 3rd person, `frz=0.0s`. **`S05`**: dark-violet cuff draws sealed cocoa can (`f41` dry, zero steam) pressed to cheek, `acting: PASS []`. **`S06`**: **zero purple sleeve bleed** (cream knit cardigan sleeves on both of Lin You's arms; assembled 1080p **`sleeve_bleed_s06: PASS []`, `bleed_frac=0.0463 <= 0.065`**; 576p preflight `0.0667` ROI edge note), pure midnight-indigo neon bokeh (zero daylight alley jump), `acting: PASS []`.
    - **Smoothness, Consistency & Motion**: **`cut_smoothness 5/5 PASS []`** (`luma_jump 4.79–19.65`); **`consistency 4/4 PASS []`** (`hist_similarity 0.9043–0.9273`, `highlight_jump 0.0004–0.0548`); **`max_freeze_run_s=0.0s`** and `flatline_seconds=[]` across all 6 shots (`eff_dps 23.81–24.0`).
    - **Pristine 48 kHz Stem Mastering & Locked Synthetic Voices**: `Qwen3-TTS-12Hz-1.7B-VoiceDesign -> Base` synthetic-only lock (`biometric_clones=0`): `lin_you 263.3 Hz (std=20.7)` vs `shen_xing 216.3 Hz (std=8.7)`, **`f0_gap_hz=47.0 Hz`**. Final mix bypassed H3 Audio-VAE round-trip using pristine 48 kHz dry stems + `distance_acoustics_applied=True` (`audio_gravity: PASS []`, `side-mid=-7.177 dB`; `audio_mood: PASS []`, `centroid=1905.0 Hz`, `tail_end_dbfs=-86.99 dBFS`; EBU R128 **`-15.5 LUFS / LRA 2.8 LU / -1.4 dBTP`**).
  - **Honest Unrelaxed Numeric Residuals (`whole_film_physics.overall_pass=False`, 6 flags)**:
    - `shot_acting:S02` (`stutter=4.2686`), `S04A` (`3.6791`), `S04B` (`3.807`): `stutter_2frame_judder` vs `3.5` (2D cel `on-2s` cadence; `S03/S05/S06` passed; all 6 shots `frz=0.0s`).
    - `spatial_continuity_and_axis`: zero `180°` axis flips across all 5 cuts; single flag `S06` `floorplan_light_side_violation` (`light_cx=0.3176`, bright cream cardigan/faces on `screen-left` in tight closing ECU; `S06` omitted from `motivated_reverse_shots`).
    - `ma_silence_pocket`: `drop_db=15.43 dB` (`18.775–19.055s`, deeper dip than R31 `14.23 dB`), `pocket_dbfs=-33.36` vs `-34.0` floor (`0.64 dB` hotter due to `-15.5 LUFS` loudnorm target).
    - `identity_guard:5`: `S06` `bg_day_night_luma_jump` (`81.68..110.45`, `span=28.77`) caused by slow push-in moving bright silver-lavender hair/faces into the upper-border ROI (background visually pure midnight-indigo bokeh).
    - Visual micro-note: `S05 f41` sealed lid is dry/zero-steam; `f82/f123` shows faint haze near Lin You's cheek/can rim (consistent with breath vapor).
- **Prior Baseline (`0.5.8.dev0`, Wave 4 / `R31-wave4-neon-banter-colab`)**:
  - `660/660` offline unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`, incl. `7` new tests in `tests/test_wave4_director_craft.py` + clean-subprocess zero heavy imports check).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=272`, `configs=6`, `total_loc=62092`, `over550=2`, `active_errors=0`).
  - `scripts/loc_ratchet_audit.py --strict`: `PASS` (`v3_loc=7673<=7800`, `legacy_loc=51179<=51200`, `adoption=0.1304`, `facades=30`, `islands=0`, `violations=0`, zero v3 top-level heavy deps).
  - `scripts/oss_preflight_audit.py --skip-tests --json` + `run_critic_fuzz_gate()`: `PASS` (`error_count=0`, `AWE=0.0`, `false_rejects=0`, `exploits=25/25`, `curated_binary_mib=14.352`, `file_count=462`).
  - **New Wave 4 Modules**:
    - `koma_h3/v3/brain/drama_architect.py` (pure stdlib): `CharacterVoiceProfile`, `SubtextDialogueTurn`, `CharacterSubtextBible`, `audit_subtext_dialogue_bible` (anti-AI epigram/contrast/lecturing/translationese/bloat lint, subtext bigram-jaccard gap, dual-speaker alternation, `Ma` silence pocket before climax, `>=25 Hz` F0 separation), `DramaArchitect`.
    - `koma_h3/v3/continuity/director_craft.py` (lazy NumPy/DSP): `CinemaShotPlan`, `audit_action_dialogue_contradiction`, `audit_cinema_grammar`, `audit_ref_image_craft` (double fixture peaks, light-side mismatch, crushed dead-black shadows / `shadow_chroma_mean`, border blowout), `audit_cut_transition_smoothness`, `apply_wave4_dialogue_ma_and_room_mix`, `audit_ma_silence_pocket`.
    - Extended `shot_graph_v3.py` (`neon_night_cel` preset), `floorplan_and_critic.py` (`DIRECTOR_CRITIC_AXES`, `ALL_CRITIC_AXES`, generalized `SceneFloorplanLock`, 8-axis `parse_multimodal_critic_response`), `release_audit_v3.py`, and `h3_adapter.py` (`cinema_shot_plan`).
- **`R31-wave4-neon-banter-colab` (*Coin Return at 2:30 AM* / 凌晨两点半的退币口, Clean-Room Original 30.17s Neon Romcom Short, Colab L4 `r31-l4` deleted & zero active sessions verified)**:
  - **Output Master**: `r31_wave4_neon_banter_1080p.mp4` (`1920x1080`, `724f`, `30.167s`, `30,699,277 B / 29.28 MiB`, `S01` native `1920x1080` `NotoSerifCJK-Bold.ttc` + `S02..S06` `1024x576` MiniMax-H3 `w6a8` Ref2VA -> `2xHFA2kReal-CUGAN UpCunet2x` -> `INTER_AREA 1920x1080`, `sharpness_audit: PASS`, `lap_native=78.834`, `sharpness_ratio=0.5945`).
  - **Voice, `Ma` Silence Pocket & Mastering**: `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (zero biometric cloning) achieved **`47.1 Hz` median F0 contrast** (`lin_you=298.7 Hz` vs `shen_xing=251.5 Hz`). Unified night-alley mix + `-0.16/+0.16` pan (`dialogue_side_minus_mid_db=-6.455 dB`) + **`0.28s` dramatic `Ma` silence pocket (`19.275–19.555s`, `pocket=-34.52 dBFS`, `context=-20.29 dBFS`, `drop_db=14.23 dB`, `PASS []`)** + EBU R128 **`-16.0 LUFS / LRA 3.1 LU / -1.8 dBTP`** + `audio_gravity: PASS []` + `audio_mood: PASS []` (`tail_end_dbfs=-79.48 dBFS`).
  - **Cut Smoothness & Local Pre-Flight Audits**: **ALL 4 cuts `PASS []`** (`luma_jump` `16.03 / 33.59 / 12.87 / 2.79`); `drama_audit: PASS []`, `cinema_audit: PASS []` (`ECU/INSERT/OTS_A/OTS_B/WS`, `has_jl_or_match_bridge=True`), `evidence_audit: PASS []`.
  - **Closed-Loop Draft-480p -> Surgical Patch -> Hero 1080p Gains**: Visual inspection of Draft-480p caught ① `ref_vending_alley.png` `s=3301` floating balcony vending machine (re-rolled grounded street-level `s=3311`, `shadow_chroma_mean=0.775`), ② `S02` stiff post-`f47` statue freeze, and ③ `S03` premature red cocoa can before `S05` reveal + too-wide framing. Patched `S02` (`seed=4202` tracking medium two-shot) -> **`acting_audits.S02: PASS []`** (`eff_dps=21.45`, `max_freeze_run_s=0.0417s`, `active_ratio=0.8286`, `flatline_seconds=[]`); patched `S03` (`seed=4203` tight MCU OTS, empty hands) -> **completely eliminated premature cocoa can**, crisp blush + breath vapor + bare finger poking vending button (`max_freeze_run_s=0.0833s`, zero freeze/statue).
  - **Honest Hero Residuals (`overall_pass=False`, reported transparently without relaxing gates)**:
    - `S03`/`S06` trigger `stutter_2frame_judder` (`10.40`/`7.86`, typical 2D cel `on-2s` cadence; `S05` `post_burst_freeze_detected` + `stutter_2frame_judder`).
    - `S04` (`seed=4104`, unpatched from Draft) regressed at `1024x576` into a distant wide shot with dark cardigan color drift (`consistency_audits[1]` `highlight_jump=0.102`) and `dead_freeze_motion` (`eff_dps=2.19`, `max_freeze_run_s=1.75s`, `flatline_seconds=[5,6,7]`).
    - `S05` (`seed=4105`, gorgeous pocket-draw -> 5-finger steaming cocoa-can insert -> blushing cheek reveal) shifted the vending machine glow behind `screen-left` (`light_cx=0.1951`) from the reverse camera angle, triggering `spatial_continuity_and_axis: FAIL` (`S04->S05`, `S05->S06` `180°` light-side flip).
    - `S06` (`seed=4106`) starts as a warm romcom two-shot (`f0`), then inserts a disembodied foreground violet arm copying `ref_cocoa_can.png` across `f47..f140` — key lesson: do NOT pass un-anchored single-object close-up refs into a closing two-shot ECU.
    - `Qwen2.5-Omni-7B` Thinker-only (`max_memory={0:"19GiB","cpu":"36GiB"}`, `attn_implementation="sdpa"`, zero Talker, zero OOM on L4!) emitted valid 8-axis JSON then looped `"Human: I'm sorry, but I can't provide a JSON response."` (`qwen25_omni_8axis_parsed=None`, extracted separately as `qwen25_omni_8axis_extracted_json`), gave generic `timestamps_s: [0.0]` on every axis, and hallucinated `S07`. Needs explicit EOS stop strings + prompt tightening in Wave 5.
- **Prior Baseline (`0.5.7.dev0`, Wave 3 / `R30-wave3-closed-loop-colab`)**:
  - `653/653` offline unit tests PASS (`CUDA_VISIBLE_DEVICES=-1`, incl. `8` new tests in `tests/test_wave3_closed_loop_and_acoustics.py`).
  - `scripts/zero_trust_audit.py --phase 3 --strict`: `PASS` (`files=270`, `configs=6`, `total_loc=61573`, `over550=2`, `active_errors=0`).
  - `scripts/loc_ratchet_audit.py --strict`: `PASS` (`v3_loc=7154<=7200`, `legacy_loc=51179<=51200`, `adoption=0.1226`, `facades=30`, `islands=0`, `violations=0`, `max_file=441<=450`, zero v3 top-level heavy deps).
  - `scripts/oss_preflight_audit.py --skip-tests --json` + `run_critic_fuzz_gate()`: `PASS` (`error_count=0`, `AWE=0.0`, `false_rejects=0`, `exploits=25/25`, `torch_loaded=false`, `curated=14.352 MiB`, `file_count=459`).
  - **R29 Forensic Falsification & Empirical Gate Coverage**: Verified all 4 user-reported R29 defects empirically on `r29_wave2_watchmaker_1080p.mp4` (`S02` 97.9% rigid 2D Ken Burns zoom `1.0096x/f`, `S03/S04/S05` 0.5–1.0s burst then `64–74%` `<1.0/255` plaster freeze + 2-frame stutter, `S04(0.29)->S05(0.71)` 180° lamp flip + green jar teleport, `t=7.46s` `+29.8 dB` `<120 Hz` sub-bass boom on a pocket watch + `-20.2 dB` bone-dry mono studio TTS) and proved Wave 3 `release_audit_v3.py` catches ALL 4 classes (`overall_pass=False` on `shot_acting:S02..S05`, `spatial_continuity_and_axis`, `audio_gravity_and_space`).
  - **Controlled L4 3-Arm Freeze Root-Cause Experiment**: On identical seed `301`, Arm A (R29 baseline `sv=6, steps=10`, single-beat, `AddGuide` tail pin) froze **`2.458s`** (`eff_dps=2.67 FAIL`), while Arm B (`sv=12, steps=8`, 3-beat choreography + `SceneFloorplanLock`) slashed freeze `-88%` to `0.292s` (`eff_dps=6.40 PASS`), and Arm C/D (pure **Native MiniMax-H3 Joint AV Dialogue** + `sv=12, steps=8`, zero `AddGuide`) slashed freeze **`-95%` to `0.125s`** (`eff_dps=9.6–12.0`, `tail70=1.61–1.63`, `flatline_seconds=[]`) with verbatim Mandarin speech and natural pauses.
  - **`R30-wave3-closed-loop-colab` (Closed-Loop Draft-480p -> Qwen2.5-Omni-7B Native AV Critique -> Patch -> Honest Native 1080p Hero, L4 `runtimes/koma-wave3-r30-l4` deleted `remaining_runtimes=[]`)**:
    - Output: `1920x1080`, `313f`, `13.04s`, `8.92 MiB`, EBU R128 **`-16.5 LUFS / -2.3 dBTP / LRA 4.3 LU`**, `1024x576` -> `2x Real-CUGAN (2048x1152)` -> `INTER_AREA 1920x1080` (`sharpness_ratio=0.3958` PASS).
    - **Closed-Loop Catches Applied Before Hero**: Draft-480p visual+`Qwen2.5-Omni-7B` audit caught `S01` Latin-font tofu (fixed via `NotoSerifCJK-Bold.ttc`), `S04` hand overlapping chin (patched to lower-right desk entry beneath unobstructed face), and `S02` premature palm-reveal spoiler from `ref_suspect_hand.png` (PaperContract surgical re-render of `S02_v2` ONLY with `("watch", "shop")` refs!).
    - **Unbroken 8.87s `PrefixStream` 39f Masked AV Latent Relay (`S03_cont` 122f -> `S04_cont` 85f, `seam_mae=3.41/255`) + Visual Evidence**: `S02_v2` (`passed=True`, `defects=[]`, `eff_dps=7.2`, `max_freeze=0.167s`, `ken_burns=False`) shows razor-sharp `4:17` dial + red-gold offset scratch past 4 o'clock + reaching dark fingertip; `S03_cont -> S04_cont` keeps warm brass lamp strictly **`screen-left`** (`spatial_continuity_and_axis: PASS []`, zero 180° flip, zero green bottle, `hist_similarity=0.742/0.937`, `highlight_jump=0.0146/0.0133`) with continuous full-body acting (`S03 frz=0.125s last70%=1.80`, `S04 tail=3.60`) culminating in the suspect's smudged open palm under the `screen-left` brass lamp.
    - **Unified Wooden-Workshop Acoustic Space (`audio_gravity_and_space: PASS []`, `audio_mood_and_layers: PASS []`)**: Native H3 joint AV Mandarin dialogue (transcribed 100% verbatim by `Qwen2.5-Omni-7B`!) + 250 Hz `light_prop` HPF foley convolved through ONE shared wooden-workshop room IR (`t60=0.38s, wet=0.22`, `dialogue_side_minus_mid_db=-7.092 dB`) + flat-dynamic `75 Hz` HPF dark cello drone (`centroid=179.1 Hz`, max `20-120 Hz` across entire film `-27.5 dBFS`, zero sub-bass booms) + smooth `-54.38 dBFS` fade-out.
    - **Honest Micro-Note**: Base MiniMax-H3 naturally draws 2D cel anime on classic Japanese `on-2s` cadence (`13.0–14.1 eff_dps`), which still triggers strict `stutter_2frame_judder` (`3.5x` threshold) on `S03_cont`/`S04_cont` even though `max_freeze_run_s=0.125s`, `last70%=1.80–3.60`, and `Qwen2.5-Omni-7B` rated `freeze_and_stutter: passed=True`. Reported transparently without relaxing the gate.
  - *(Prior R29 Wave 2 and R28 Wave 1 runs remain archived in local research runs as empirical falsification baselines.)*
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

## 4. R30 Review Diagnosis & Next-Session Launch Brief (`Wave 4 / 0.5.8.dev0` + `R31`)

### R30 Sign-Off Verdict (L1 Engineering Passed -> L2 Director's Craft Pivot)
- **External review (~83/100, up from R28 35 / R29 60)**: Confirmed R30 crossed the threshold into coherent cinema syntax (two-party blocking, 6.4s continuous acting, locked 180° left-lamp axis, visual evidence loop). Flagged 5 craft polish items for 83->95: ① `S03` double lampshade & forked lamp stem; ② `S02` watch chain fused to lamp base, rubbery fingertip, hands reading `~3:18` instead of exact `4:17`; ③ `S03` self-contradicting hand touching watch after saying "don't touch"; ④ `10.42–10.50s` abrupt `23.4->53.8` slam-cut into palm + `11.58–12.42s` (`0.29–0.65`) static final 1s lacking slow push-in / micro-tremor; ⑤ voice slightly older than 14yo, needs richer room reflections + subtle sleeve rustle + `0.2s` clock-stop `Ma` silence drop before closing line.
- **Owner's decisive L2 mandate (primary focus for Next Session)**: Visuals now meet the baseline ("画面还行 / 基本生成视频已达标"), **but Action Choreography (动作), Cinematography & Montage (镜头), Character Language & Subtext (人物语言设计), and Storytelling / Dramaturgy (故事性) are still far below the higher creative bar**.

### Next-Session Brief: `Wave 4 (0.5.8.dev0)` + `R31` Brand-New Original Short
- **New Theme & Aesthetic (Clean-Room Original — Zero Copyrighted IP Copying)**:
  - **Target Vibe**: ***Call of the Night* (`《彻夜之歌》`) × *There's No Freaking Way I'll Be Your Lover! Unless...* (`《恋人不行》`)**.
  - **Visual Style**: Midnight-indigo / neon-magenta / violet-amber urban night street or convenience-store/vending-machine glow (`yofukashi_night` quantitative anchors in the studio style bible: flat matte cel color planes, rich colored night shadows, wide breathing negative space, crisp colored lineart `色トレス`, selective neon halation) paired with expressive, high-energy romcom micro-acting (`on-2s`/`on-3s` comedic timing + sudden deadpan `tome` holds + luminous tender close-ups).
  - **Story & Format (`26–32s`, 5–6 varied shots, 2 distinct fully-faced characters, 4–6 banter turns)**:
    - Two-character push-pull romantic-comedy / psychological banter under midnight neon (嘴硬心软 / 表面拒绝拉扯 vs 突然破防反转), grounded in KB `WritingRef` (`潜台词设计.yaml`, `对话功能分类与应用.yaml`, `描写密度控制.yaml`).
    - Zero stiff AI exposition/epigrams; natural spoken Mandarin with sharp subtext (`嘴上说的 - 心里想的`), contrasting character voices & cadences, `缓和试探 -> 抢话反击 -> 0.25s 静默 Ma -> 轻声破防反转`.
- **Wave 4 (`0.5.8.dev0`) Code Upgrades (before L4 `R31` render; budget `v3_core_max_loc: 7200 -> 7800`, keep `v3_per_file <= 450`, `legacy <= 51200`, zero top-level heavy deps, `--apache-only` / `EU/DE/UK/US/KR` green, zero `insightface`)**:
  1. **Dramaturgy & Subtext Engine (`DramaArchitect` + `CharacterSubtextBible` + `SubtextDialogueCritic`)**: Retire hardcoded 3-line offline templates; enforce `{surface_line, hidden_subtext, dramatic_tactic}` per turn, dual-character voice/age contrast, anti-AI epigram lint, and genuine polarity/power turn.
  2. **Cinema Camera & Editing Grammar (`CinemaDirectorGrammar`)**: Multi-scale shots inside locked 180° axis (`WS/MS -> OTS-A <-> OTS-B -> Insert hand/prop business -> ECU eyes/blush -> Slow Push-in closing beat`), explicit `J-Cut / L-Cut` audio bridges (`0.25–0.35s`), Match-on-Action cut buffers (no `53.8` slam-cuts), and mandatory micro-motion on closing beats.
  3. **Acting Business & Pre-Render Craft Gate**: Every shot requires concrete physical business + listener (`Uke`) micro-reaction + action-dialogue non-contradiction check; add ref-image structural sanity checks (zero fused props/double fixtures/rubbery hands).
  4. **8-Axis Director + Technical Multimodal Critic (`Qwen2.5-Omni-7B` + MCP Host)**: Extend 4 technical axes with 4 Director's Craft axes (`story_turn_and_stakes`, `dialogue_subtext_and_voice`, `cinematography_and_pacing`, `acting_business_and_reaction`), plus dual-voice age-separated acoustics + unified night-street reverb IR + `0.25s` `Ma` silence pocket before climax line.
### Wave 6 Candidate Follow-Ups (Post-`R32` Sign-Off)
- **Metric Calibration (do not relax blindly; mask subject pixels instead)**:
  1. `audit_background_night_consistency`: mask character hair/skin/high-chroma foreground pixels before upper-border luma span so ECU slow push-ins (`S06`) do not trigger false `bg_day_night_luma_jump`.
  2. `audit_outfit_sleeve_bleed`: mask inner dark torso shirt gap in `S06` ROI (`576p` preflight `0.0667` -> `1080p` `0.0463` PASS).
  3. Mark closing two-shot ECUs with explicit `motivated_reverse_shots` / ambient bokeh mode in `audit_spatial_continuity_and_axis`, and target `-16.0 LUFS` (or deeper `-38 dBFS` Ma bed ducking) so `ma_pocket_dbfs` stays safely below `-34.0 dBFS`.
  4. Calibrate `stutter_2frame_judder` separately for authentic Japanese 2D cel `on-2s` cadence (`frz=0.0s`, `eff_dps=24.0`).

### Wave 5 Completed Follow-Ups (Archived From `R31`)
- Tighter Hero ref isolation (`ref_cocoa_can_sealed_isolated.png` / `open_isolated.png`), Row #0 `<Image N>`/`<d>` token preservation, `RefBindingGuard`, `IdentityGuard`, `motivated_reverse_shots`, `Qwen2.5-Omni-7B` `StoppingCriteria` + balanced JSON extraction, and pristine 48 kHz dry-stem mastering — all shipped in `0.5.9.dev0` (`f8f1b94`) and verified on `R32`.
- **Hard Operational Redlines (Carry Over)**:
  - **Colab L4**: currently shut down (`remaining_runtimes: []`); never leave L4 idle; always `--reserve-vram 1.5 --fast fp16_accumulation` (never `--highvram`/`--normalvram`); split cells `<= 3 min` / 1 H3 shot per cell.
  - **Hero Video Backbone**: Keep `MiniMax-H3` (`w6a8` + `PrefixStream` + `Ref2VA`) as sole Hero video engine under permitted licensing; never waste GPU benchmarking weaker video DiTs.
  - **Zero Remote Push / Protected Files**: NO `git push`, NO PyPI/HF release until human sign-off; NEVER touch `README*.md`, `docs/images/*`, `promo_video/*`, `browse` tab `179738184`, or desktop non-commercial directory.
  - **Triple-Repo Sync**: `open-koma` (kernel) <-> local studio mirror (`264/264` `.py` SHA-256 parity, `REMOTES=0`) <-> local KB AgentBus.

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
