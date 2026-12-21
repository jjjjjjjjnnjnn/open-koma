# Changelog

All notable changes to `open-koma` are documented in this file. Dates follow ISO-8601 (`YYYY-MM-DD`).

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
