# Fact Sheet & Outline: Show HN (`ai_text_policy: forbidden`)

> **WARNING**: Hacker News explicitly forbids AI-generated or AI-polished submissions. Do NOT copy-paste this verbatim. Write the final Show HN post yourself from these verified facts.

## Suggested Title Direction (Write Yourself)
`Show HN: open-koma – Apache-2.0 local video director harness for 8 GB GPUs`

## URL
`https://github.com/jjjjjjjjnnjnn/open-koma` (Release `v0.1.1`: `https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1`; architecture: `docs/images/method.webp`, live demo: `docs/images/hero-live-demo.webp`, 4K loupe: `docs/images/step04-4k-loupe.webp`)

## Verified Facts to Include (Human-Written)
- **What it is**: Clean-room Python package (`Apache-2.0`, code only, zero weights) that sits above ComfyUI to plan, prune, critique, and repair anime short-video generation locally.
- **Why built**: Closed video APIs bill per roll and return uneditable clips. One flipped hairpin or frozen listener forces another blind reroll.
- **Concrete engineering bits**:
  - `K=5` divergent treatment planner with anti-cliché scoring and `17k+5` frame alignment.
  - `1.3-2.2s` `<|cutoff|>` atomic sub-shots + explicit listener reaction beats (stops frozen secondary actors).
  - Split-conformal early-abort pruner guarded by a Clopper-Pearson audited state machine (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`).
  - Pure-NumPy 5-axis critic + adversarial fuzzer (`25/25` exploits caught, `6/6` benign passed, `AWE = 0.0`, zero `torch`).
  - ComfyUI graph builders using `UnetLoaderGGUFDynamicVRAM`, 3-stage offload, and `SeedVR2-3B INT8` (`Apache-2.0`) / streaming tiled `Real-CUGAN 2x` (`MIT`).
  - Standalone CPU tests: `60/60` passing with `CUDA_VISIBLE_DEVICES=-1` (`349/349` upstream studio suite).
- **Verified RTX 5060 Laptop 8 GB / 32 GB RAM numbers (`fast_disk=False`)**:
  - `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + Voice-First ADR): `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0`.
  - Joint-AV baseline `arm_b_native_youth_voice`: `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB`, `peak=-1.411 dBFS`.
  - Voice-First casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0): `63s` batch of 5 positive-phrased takes; winner `85.03 / 129.3 Hz` (`air 2.78%`, `tts_risk=0.0`).
  - `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`, 8 GB winner): `618.89s`, `VRAM 3,502 MiB`, `14.63 MiB` output, `peak=-1.461 dBFS`, `clip=0.0`.
  - `SeedVR2-3B INT8` (`17f` chunk on 8 GB): `VRAM 7,837 MiB`, `>420s` (so target `16-24 GB+` GPUs).
  - Cadence (`on-2s` resample): `16.26 -> 12.0 eff_dps` (`unique_drawings: 84 -> 62`, `on_2s_pct: 100.0%`).
  - Falsified dead ends: `--fast-disk` (`148.2s/it`, `3.7x` slower, `RAM 32,227.1 MiB`); `12-step` base `CFG=1.0` (`rms=-39.772 dBFS`); `93.5 Hz` narrator TTS ref poisoning; pitch-up flips (`210.6-403.0 Hz`) from negation/Hz/jargon literals.
- **Honest limitations**:
  - External `MiniMax-H3` weights are NOT Apache-2.0 (MiniMax-H3 Community License; user fetches upstream).
  - Zero-shot prompts drift on unfamiliar art styles without a few-shot style LoRA (`BV1TsUHzjE4g`).
  - Targets `on-2s`/`on-3s` anime cadence (`eff_dps` `10.9-13.4`), not 60 fps live-action video.
- **Zero-GPU try command**:
  `open-koma --wish "Create a 40s cel-shaded rain station mystery short" --resolution 4k --upscaler auto --blocks 1 --steps 8 --dry-run --json`
