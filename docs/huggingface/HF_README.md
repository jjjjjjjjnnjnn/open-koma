---
license: apache-2.0
tags:
  - video-generation
  - anime
  - comfyui
  - 8gb-vram
  - zero-gacha
  - director-harness
  - open-weight
language:
  - en
  - zh
  - de
  - ja
pipeline_tag: text-to-video
---

# open-koma

**Your GPU, your director.**
An Apache-2.0, zero-gacha local video director harness: turn one sentence into structured anime shots on 8 GB GPUs without closed-API paywalls.

![open-koma 12s keynote preview](../../promo_video/dist/open_koma_readme_teaser_12s.gif)

[![open-koma keynote cover](../../promo_video/dist/cover_16x9.png)](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)

- **Code repository**: https://github.com/jjjjjjjjnnjnn/open-koma
- **Hugging Face repo**: https://huggingface.co/JiajunRong/open-koma
- **Optional Space URL**: https://huggingface.co/spaces/JiajunRong/open-koma (planned CPU dry-run Space)
- **Weights bundled here**: **None (`0` bytes).** This repository distributes source code, configs, schemas, and offline verification tests only.

## Upstream Weight Non-Redistribution Notice

All external model weights referenced in `config/h3_model_manifest.json` must be downloaded directly from their upstream repositories under each upstream license:

| Component | Upstream Repository | License | Notes |
| :--- | :--- | :--- | :--- |
| `open-koma` code & schemas | `jjjjjjjjnnjnn/open-koma` | `Apache-2.0` | Clean-room harness, zero weights |
| `SeedVR2-3B INT8 ConvRot` + EMA VAE | `Comfy-Org/SeedVR2` | `Apache-2.0` | Optional 4K-Ultra upscaler (`16–24 GB+` GPUs) |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign` / `CosyVoice3` | upstream repos | `Apache-2.0` | Optional Voice-First casting & expressive TTS |
| `TAEH3` preview VAE | `madebyollin/taehv` | `MIT` | Optional 21.66 MiB latent preview |
| `Real-CUGAN 2x` | upstream Real-CUGAN | `MIT` | Verified 8 GB 4K-Fast streaming tiled upscaler |
| `MiniMax-H3` DiT / Qwen3-VL / VAEs / Turbo LoRAs | `MiniMaxAI/MiniMax-H3`, `Comfy-Org/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`, `lightx2v/Minimax-h3-Turbo` | **`MiniMax-H3 Community License`** | **NOT Apache-2.0.** Review upstream regional and commercial terms before fetching |

## Verified Benchmarks (RTX 5060 Laptop 8 GB / 32 GB Windows RAM)

| Check | Verified Result |
| :--- | :--- |
| Standalone `open-koma` CPU tests (`CUDA_VISIBLE_DEVICES=-1`) | **60/60 PASS** (upstream studio suite: `349/349` PASS) |
| Critic adversarial fuzzer | **`AWE = 0.0`**, `0` false rejects (`25/25` exploits, `6/6` benign) |
| `arm_e_male_adr` (`1024x576x124f @ 24fps`, `8-step`, `fast_disk=False`) | **`463.78s` prompt / `491.64s` total**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0` |
| `arm_b_native_youth_voice` (joint-AV baseline) | `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB` |
| Voice-First Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`) | `63s` batch of 5 takes; winner **`85.03 / 129.3 Hz`** (`air 2.78%`, `tts_risk=0.0`) |
| `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`, 8 GB winner) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB`, `peak=-1.461 dBFS`, `clip=0.0` |
| `SeedVR2-3B INT8` 4K (`17f` chunk on 8 GB) | `VRAM 7,837 MiB`, `>420s / 17f` (recommended for **`16–24 GB+` GPUs**) |
| Real-anime cadence (`on-2s`) | **`16.26 -> 12.0 eff_dps`** (`unique_drawings: 84 -> 62`) |
| `LISTEN_8188` after runs | `0` |

## Honest Limitations

- `--fast-disk` regressed Windows NVMe throughput (`148.2s/it`, `3.7x` slower); keep `fast_disk=False`.
- `12-step` base model at `CFG=1.0` produced unintelligible near-silent audio (`rms=-39.772 dBFS`).
- Host RAM peaks at `31.7–32.3 GiB` on 32 GB laptops during Ref2VA sequences.
- Unfamiliar art styles still require a small few-shot style LoRA (`BV1TsUHzjE4g` forensics; `unseen_style_requires_few_shot_lora: true`).
