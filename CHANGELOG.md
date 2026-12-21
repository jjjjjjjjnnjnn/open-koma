# Changelog

All notable changes to `open-koma` are documented in this file. Dates follow ISO-8601 (`YYYY-MM-DD`).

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
