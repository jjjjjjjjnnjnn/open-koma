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

<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Your GPU, your director.</strong><br/>
  An Apache-2.0, zero-gacha local video director harness: turn one sentence into structured anime shots on 8 GB GPUs without closed-API paywalls.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">
    <img src="../../docs/images/hero-live-demo.webp" alt="open-koma 4-cut golden-hour anime showcase (1280x720 @ 12fps on-2s, supersampled from Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-a65d37?style=flat-square" alt="Release v0.1.1"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb--32-gb-windows-ram"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb--32-gb-windows-ram"><img src="https://img.shields.io/badge/CPU%20tests-60%2F60%20PASS-567846?style=flat-square" alt="CPU tests: 60/60 PASS"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb--32-gb-windows-ram"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

- **Code repository**: https://github.com/jjjjjjjjnnjnn/open-koma
- **Hugging Face repo**: https://huggingface.co/JiajunRong/open-koma
- **Release assets (`v0.1.1` `4K`/`1080p` 4-cut anime showcase + `v3.1` Obsidian & Antique-Gold 60 fps MP4s, `113 BPM`)**: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1
- **Weights bundled here**: **None (`0` bytes).** This repository distributes source code, configs, schemas, original CC0 showcase plates, and offline verification tests only.

**One wish. One graph. Your hardware.**
Closed video APIs charge per blind reroll and return uneditable clips. `open-koma` separates directing, voice casting, auditing, and surgical repair from pixel sampling so an 8 GB laptop builds structured cel-shaded anime shots locally.

<p align="center">
  <img src="../../docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/>
  <img src="../../docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/>
  <img src="../../docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/>
  <img src="../../docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/>
</p>

## Pipeline

<p align="center">
  <img src="../../docs/images/method.webp" alt="open-koma end-to-end architecture diagram" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Plan 6 shots</strong><br/>
      <code>17k+5</code> blocks, <code>K=5</code> treatments, anti-cliché scoring, and <code>1.3-2.2s</code> <code>&lt;|cutoff|&gt;</code> sub-shots.<br/><br/>
      <img src="../../docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Spot &amp; repair</strong><br/>
      Pure-NumPy 5-axis critics (<code>25/25</code> exploits, <code>AWE = 0.0</code>) route defect codes to surgical repair.<br/><br/>
      <img src="../../docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First ADR</strong><br/>
      <code>110-185 Hz</code> register lock (winner <code>129.3 Hz</code>, <code>85.03</code>), <code>25ms</code> RMS rain bed, <code>-4.5 dB</code> ducking, <code>-1.0 dBFS</code> ceiling.<br/><br/>
      <img src="../../docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K &amp; on-2s</strong><br/>
      <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>618.89s</code>, <code>3,502 MiB</code> VRAM on 8 GB); <code>SeedVR2-3B INT8</code> targets <code>16-24 GB+</code>; <code>on-2s</code> at <code>12.0 eff_dps</code>.<br/><br/>
      <img src="../../docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/>
    </td>
  </tr>
</table>

## Upstream Weight Non-Redistribution Notice

All external model weights referenced in `config/h3_model_manifest.json` must be downloaded directly from their upstream repositories under each upstream license:

| Component | Upstream Repository | License | Notes |
| :--- | :--- | :--- | :--- |
| `open-koma` code & schemas | `jjjjjjjjnnjnn/open-koma` | `Apache-2.0` | Clean-room harness, zero weights |
| `SeedVR2-3B INT8 ConvRot` + EMA VAE | `Comfy-Org/SeedVR2` | `Apache-2.0` | Optional 4K-Ultra upscaler (`16-24 GB+` GPUs) |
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
| `SeedVR2-3B INT8` 4K (`17f` chunk on 8 GB) | `VRAM 7,837 MiB`, `>420s / 17f` (recommended for **`16-24 GB+` GPUs**) |
| Real-anime cadence (`on-2s`) | **`16.26 -> 12.0 eff_dps`** (`unique_drawings: 84 -> 62`) |
| `LISTEN_8188` after runs | `0` |

## Honest Limitations

- `--fast-disk` regressed Windows NVMe throughput (`148.2s/it`, `3.7x` slower); keep `fast_disk=False`.
- `12-step` base model at `CFG=1.0` collapsed audio (`rms=-39.772 dBFS`).
- Host RAM peaks at `31.7-32.3 GiB` on 32 GB laptops during Ref2VA sequences.
- Unfamiliar art styles still require a small few-shot style LoRA (`BV1TsUHzjE4g` forensics; `unseen_style_requires_few_shot_lora: true`).
- Showcase stills are original CC0 twilight-station plates; zero `MiniMax-H3` weights or non-redistributed upstream showcase clips are bundled.
