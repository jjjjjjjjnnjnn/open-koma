# Roadmap

Status labels follow Claim-Evidence discipline: every completed benchmark cites verified local artifacts and test outputs.

## v0.1.0 (Current Clean-Room Release)
- [x] Standalone Apache-2.0 codebase (`open-koma`, CLI entrypoints `open-koma` and `koma-wish`) decoupled from private studio assets.
- [x] Zero-`torch` offline CPU suite: Wish-Brain, K=5 divergent blackboard, Director IR, conformal seed pruner with Clopper-Pearson audited stopping gate, CRC32 mmap Engram vault, 5-axis critic gates + adversarial fuzzer (`AWE == 0.0`).
- [x] Manifest schema `1.2` (`scripts/download_h3_models.py`): SHA-256 verified header specs for MiniMax-H3 Ref2VA 1A + SeedVR2-3B INT8 ConvRot + Real-CUGAN 2x + TAEH3 (weights fetched by users from upstream, zero bundled weights).
- [x] Dual-tier 4K upscaling workflow builders (`SeedVR2` 4K-Ultra Apache-2.0 & streaming tiled `Real-CUGAN` 4K-Fast MIT) + Satsuei post-polish & `-1.0 dBFS` audio limiter.
- [x] Real-anime acting grammar (`atomic 1.3-2.2s <|cutoff|> sub-shots`, listener reaction relay, KyoAni micro-acting beats, multi-view collage anchor spec, B&W impact frame budget).
- [x] Live RTX 5060 8 GB Wave 6/6B roofline & dual-4K A/B benchmarks verified (`arm_e_male_adr`: `463.78s` / `VRAM 7,570 MiB` / `RAM 31,738.68 MiB` / `peak=-4.602 dBFS`; `Real-CUGAN 4K`: `618.89s` / `VRAM 3,502 MiB`; `SeedVR2-3B INT8` scoped honestly to `16–24 GB+`; `on-2s`: `16.26 -> 12.0 eff_dps`).

## v0.2.0 (Planned)
- [ ] Pluggable backend registry supporting a second Apache-2.0 video generation family alongside MiniMax-H3 ComfyUI graphs.
- [ ] Automated few-shot style LoRA recipe helper for unseen art styles (addressing the unseen-style LoRA gap noted in `BV1TsUHzjE4g` forensics).
- [ ] Post-compositor FX layering spec (`blood_splatter`, `weather_particles`, `tokako_bloom`, `subtitle_cards`) separating clean cel renders from heavy VFX overlays.
- [ ] Optional Gradio / ComfyUI custom-node wrapper for interactive Hugging Face Space demos (CPU dry-run Space first, ZeroGPU opt-in later).

## v0.3.0 (Planned)
- [ ] Cross-language Wish-Brain regex coverage (EN, DE, JA, ZH).
- [ ] Conformal calibration utility accepting user-supplied labeled clip JSONLs so pruner thresholds adapt to local hardware and aesthetics.
