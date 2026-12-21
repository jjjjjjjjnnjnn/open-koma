# Roadmap

Status labels follow Claim-Evidence discipline: every completed benchmark cites verified local artifacts and test outputs.

## v0.1.0 / v0.1.1 (Completed Clean-Room Releases)
- [x] Standalone Apache-2.0 codebase (`open-koma`, CLI entrypoints `open-koma` and `koma-wish`) decoupled from private studio assets.
- [x] Zero-`torch` offline CPU suite: Wish-Brain, K=5 divergent blackboard, Director IR, conformal seed pruner with Clopper-Pearson audited stopping gate, CRC32 mmap Engram vault, 5-axis critic gates + adversarial fuzzer (`AWE == 0.0`).
- [x] Manifest schema `1.2` (`scripts/download_h3_models.py`): SHA-256 verified header specs for MiniMax-H3 Ref2VA 1A + SeedVR2-3B INT8 ConvRot + Real-CUGAN 2x + TAEH3 (weights fetched by users from upstream, zero bundled weights).
- [x] Dual-tier 4K upscaling workflow builders (`SeedVR2` 4K-Ultra Apache-2.0 & streaming tiled `Real-CUGAN` 4K-Fast MIT) + Satsuei post-polish & `-1.0 dBFS` audio limiter.
- [x] Real-anime acting grammar (`atomic 1.3-2.2s <|cutoff|> sub-shots`, listener reaction relay, KyoAni micro-acting beats, multi-view collage anchor spec, B&W impact frame budget).
- [x] Live RTX 5060 8 GB Wave 6/6B roofline & dual-4K A/B benchmarks verified (`arm_e_male_adr`: `463.78s` / `VRAM 7,570 MiB` / `RAM 31,738.68 MiB` / `peak=-4.602 dBFS`; `Real-CUGAN 4K`: `618.89s` / `VRAM 3,502 MiB`; `SeedVR2-3B INT8` scoped honestly to `16–24 GB+`; `on-2s`: `16.26 -> 12.0 eff_dps`).

## v0.2.0 (Current Release)
- [x] Pluggable backend registry supporting an Apache-2.0 video generation family (`wan22_apache`, `4n+1`, 8 GB GGUF / 24 GB FP8 + voice-first ADR) alongside `minimax_h3` (`17k+5`, `MiniMax-H3 Community License`) via `koma_h3/runtime/backend_registry.py` and `koma_h3/runtime/wan_graph.py`.
- [x] Automated few-shot style LoRA dataset auditor and training recipe compiler (`koma_h3/models/style_lora_recipe.py`: `musubi_tuner`, `ai_toolkit`, `kohya_ss` across 8/16/24 GB tiers; `tests/test_style_lora_recipe.py`).
- [x] Pure-NumPy post-compositor FX layering engine (`koma_h3/runtime/compositor_fx.py`: `tokako_bloom`, `weather_particles`, `impact_flash`, `subtitle_cards`, border-luma `<= 215.0`).
- [x] Cross-language Wish-Brain regex, duration, and anti-cliche coverage across EN, DE, JA, and ZH (`koma_h3/wish_brain/intent_parser.py`, `tests/test_multilang_and_calibrator.py`).
- [x] Conformal calibration utility accepting user-supplied labeled clip JSONLs (`koma_h3/harness/conformal_calibrator.py`: split-conformal accept/abort quantiles + Clopper-Pearson UCBs).
- [ ] Optional Gradio / ComfyUI custom-node wrapper for interactive Hugging Face Space demos (local CPU Gradio app and free static Space built separately; ComfyUI custom-node wrapper planned).

## v0.3.0 (Planned)
- [ ] Snap `director_ir` block frame counts directly to `4n+1` when `wan22_apache` is selected (currently snapped to `4n+1` at workflow compilation in `wan_graph.py`).
- [ ] End-to-end ComfyUI custom-node wrapper and live RTX 5060 benchmark matrix for `wan22_apache` (`4n+1` GGUF + ADR).
