# Draft: DEV.to Article

> **Platform policy**: Set the explicit AI-disclosure selector accurately (`Hand Written` / `AI-Assisted` / `Fully Autonomous`). Max 4 tags: `opensource`, `python`, `comfyui`, `ai`. Keep useful engineering takeaways even if the reader ignores the repo link.

**Title**: Stopping Blind Rerolls in Local AI Video: Inside an 8 GB Critic & Repair Harness

**Tags**: `opensource`, `python`, `comfyui`, `ai`

## Opening: What Broke First
When generating anime shots locally on an 8 GB RTX 5060 laptop, the frustrating part wasn't raw render time. It was getting 80% of a clip right while one small detail broke: a lighting jump halfway through the shot, three hairpins flipping sides, a background character freezing stiff, or an audio track clipping at `0.0 dBFS`.

Changing the seed blindly fixes nothing deterministically. So I split directing, auditing, and repair out of the GPU sampler into a standalone Apache-2.0 Python package called `open-koma`.

## 1. Demote PSNR/SSIM Before Ranking Anything
Under classic perception-distortion tradeoffs, a slightly misaligned crisp cel frame loses to a blurry reference-aligned frame on PSNR. In `koma_h3/_compat/metric_verifier.py`, `psnr_db`, `ssim`, and `flat_cel_ratio` are stored strictly under `guardrails` (`primary_rank_excluded=True`). Ranking uses radial FFT / Haar high-frequency energy, Sobel ink-contour sharpness, dilated contour-band optical flow, and cadence scoring.

The critic ships with an adversarial fuzzer (`run_critic_fuzz_gate()`) generating 25 corrupted clips (grey haze blur, static freeze, 2D Ken Burns zoom spoof, white border blowout, silent mouth twitch, `0.0 dBFS` micro-clip) alongside 6 benign controls. Current offline result under `CUDA_VISIBLE_DEVICES=-1`: `25/25` exploits caught, `6/6` benign passed, `AWE = 0.0`, `false_rejects = 0`.

## 2. Don't Trust an Early-Stopper Until It Audits Itself
Early seed pruning cuts wasted sampling, unless the pruner silently kills good clips. `koma_h3/harness/conformal_seed_pruner.py` uses split-conformal calibration for accept/abort cutoffs, then wraps execution in a three-state `AuditedStoppingGate`:
- Starts in `SHADOW` (recommends abort, actually continues).
- Transitions to `ARMED` only after `>= 20` deterministic SHA-256 audits keep the Clopper-Pearson upper confidence bound `<= 0.15` (at `0/20`, `delta = 0.05`, `UCB = 0.1391`).
- Demotes back to `DEMOTED_TO_SHADOW` immediately if a later false abort pushes the UCB over budget.

## 3. Two Practical ComfyUI 8 GB Findings
- `cmeka/SeedVR2-GGUF` fails to load in `ComfyUI-GGUF` because `IMG_ARCH_LIST` lacks `seedvr`/NaDiT. Native `Comfy-Org/SeedVR2` `seedvr2_3b_int8_convrot.safetensors` (`3.2208 GiB`, `Apache-2.0`) works directly through `UNETLoader` + `comfy_extras/nodes_seedvr.py` (`SeedVR2TemporalChunk` `4n+1`).
- For anime pacing, `1.3-2.2s` `<|cutoff|>` sub-shots paired with explicit listener reaction cues beat unbroken 6-second single prompts.

## Live Numbers & Honest Limits (RTX 5060 Laptop 8 GB / 32 GB RAM, `fast_disk=False`)
- Offline CPU suite: `60/60` standalone tests passing (zero top-level `torch`); upstream studio suite: `349/349` passing.
- Flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + Voice-First ADR): `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0`.
- Joint-AV baseline `arm_b_native_youth_voice`: `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB`, `peak=-1.411 dBFS`.
- Voice-First casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0): `63s` for 5 positive-phrased takes; winner `85.03 / 129.3 Hz` (`air 2.78%`, `tts_risk=0.0`).
- `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`, 8 GB winner): `618.89s`, `VRAM 3,502 MiB`, `14.63 MiB` output, `peak=-1.461 dBFS`, `clip=0.0`.
- `SeedVR2-3B INT8` (`17f` chunk on 8 GB): `VRAM 7,837 MiB`, `>420s`, so `SeedVR2` is reserved for `16-24 GB+` GPUs.
- Cadence (`on-2s` resample): `16.26 -> 12.0 eff_dps`, `unique_drawings: 84 -> 62`, `on_2s_pct: 100.0%`.
- Failed experiments kept visible: `--fast-disk` (`148.2s/it`, `3.7x` slower, `RAM 32,227.1 MiB`); `12-step` base `CFG=1.0` (`rms=-39.772 dBFS` near-silence); `93.5 Hz` narrator TTS ref poisoning; pitch-up flips (`210.6-403.0 Hz`) from negation/Hz/jargon literals.
- Unseen art styles still drift without a small few-shot style LoRA (`BV1TsUHzjE4g` forensics).
- License split: `open-koma` code is `Apache-2.0` (zero weights bundled); external `MiniMax-H3` weights stay under the `MiniMax-H3 Community License`.

Repo, visual walkthrough (`docs/images/hero-live-demo.webp`, `docs/images/method.webp`, `docs/images/step04-4k-loupe.webp`), Release `v0.1.1` videos, & 5-minute offline CPU setup: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1
