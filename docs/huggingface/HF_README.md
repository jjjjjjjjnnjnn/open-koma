---
license: apache-2.0
tags:
  - video-generation
  - anime
  - wish-to-video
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
  <strong>Wish-to-Video, locally. Break closed-model paywalls.</strong><br/>
  One sentence in, directed shots out on your own 8 GB GPU — Apache-2.0 open source, zero per-reroll API rent.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.5.9-dev0">
    <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/hero-live-demo.webp" alt="open-koma 4-cut golden-hour anime showcase (1280x720 @ 12fps on-2s, supersampled from Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.5.9-dev0"><img src="https://img.shields.io/badge/release-v0.5.9--dev0-a65d37?style=flat-square" alt="Release v0.5.9-dev0"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/CPU%20tests-667%2F667%20PASS-567846?style=flat-square" alt="CPU tests: 667/667 PASS"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

- **Code repository**: https://github.com/jjjjjjjjnnjnn/open-koma
- **Hugging Face repo**: https://huggingface.co/JiajunRong/open-koma
- **Weights bundled here**: **None (`0` bytes).** Source code, schemas, original CC0 plates, and offline tests only.

## Why Wish-to-Video?

| Dimension | Closed Video APIs (Pay-per-gacha Monopoly) | Manual 40-Node Local Workflows | `open-koma` (Local Wish-to-Video) |
| :--- | :--- | :--- | :--- |
| **Cost per 10 takes** | Pay per clip generation and retry | Electricity only, hours of manual wiring | Electricity only; `Apache-2.0`, zero API rent, zero bundled weights |
| **Fixing 1 flawed frame or line** | Pay again and pray the rest holds | Manual masks and node rewiring | `19` defect-to-repair routes (`surgical_repair.py`); zero blind reroll |
| **Directing & story craft** | Single-prompt lottery | External sheets disconnected from render | 5-step `StoryRoom`, 3-plane `ShotDirector`, `ColorScript`, `Axis180`, `G6` |
| **Lock-in & portability** | Black-box rent and closed weights | Fragile version-locked node graphs | `Apache-2.0` harness, 4 prompt dialects, `--apache-only` backend guard |

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/>
</p>

## How One Wish Becomes a Directed Film

The 4-cut, `7.75s` showcase above comes from one non-rain wish: `"Golden-hour rooftop, commuter train passing, serene turn and smile."`

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/method.webp" alt="open-koma end-to-end 5-stage pipeline diagram" width="100%"/>
</p>

1. **`StoryRoom` + `G6`**: selects archetype, extracts actual wish anchors, drafts freeform prose (`temp=0.90`, `top_p=0.92`, zero rigid JSON), enforces single climax and setup-payoff (`value_turn`, `subtext_layers`, `echo_prop`), checks `script_anti_ai`, compresses constraints to `<= 30%`, and retries up to `3` times.
2. **`ShotDirector` + 4-dialect `DirectorIR`**: plans 3-plane staging, `ColorScript`, `FLAT_2D_UNSAFE_MOVES` remaps, `Axis180`, `17k+5`/`4n+1` alignment, `generation_units` (`G1`/`G2`), and 4 prompt dialects (`minimax_h3`, silent `<=100`w `wan22_apache`, `seedance_style`, `kling_style`).
3. **`audio_acting` + 4-bed `DX/MX/FX/AMX` + *Ma* silence**: synthetic/CC0 anchors only (`0` biometric clones), persistent `(S1)`/`(S2)` lines, speech-free `overall_soundscape`, immutable `mx`/`amx`, contact-only foley, cosine-faded *Ma* pockets (`-72.0 dB` in `R16-001`), and `-2.5 dBFS` pre-AAC headroom.
4. **`PrefixStream 39f` + `Real-CUGAN 4K` + `on-2s`**: cosine-feathered seam continuity (`5.454 -> 0.810`, `-85.1%` in `R12-001`), in-process `spandrel` `2xHFA2kReal-CUGAN` 4K (`MIT`), and `10.9-13.4 eff_dps` cadence control.
5. **`G1–G6` Critics + 19-route repair + layered `VIDEO.md`**: catches exposure blowout, `dead_freeze_motion`, text clutter, intrinsic failures, and `axis_180_flip`; routes `19` deterministic fixes with `AWE = 0.0` and writes compact `VIDEO.md` + `video/*.md`.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Plan &amp; staging</strong><br/>
      <code>StoryRoom</code>, <code>K=5</code> treatments, <code>17k+5</code>/<code>4n+1</code> blocks, four rooftop cuts (<code>1.25s</code> / <code>1.75s</code> / <code>1.67s</code> / <code>3.08s</code>) split by <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Spot &amp; repair</strong><br/>
      Pure-NumPy critics (<code>34/34</code> exploits: <code>25</code> G1-G5 + <code>9</code> Wave D, <code>AWE = 0.0</code>) route <code>19</code> deterministic fixes.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-bed stems</strong><br/>
      <code>110-185 Hz</code> synthetic audition, <code>129.3 Hz</code> winner (<code>85.03</code>), immutable <code>mx</code>/<code>amx</code> stems, contact-only foley, <code>-72.0 dB</code> <em>Ma</em> pocket.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K &amp; on-2s</strong><br/>
      In-process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>2.45x</code>-<code>3.64x</code> sharpness) on 8 GB GPUs (<code>SeedVR2-3B INT8</code> for <code>16-24 GB+</code>).<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/>
    </td>
  </tr>
</table>

## What Works Out-of-the-Box Today

| Capability | Status (`v0.5.9-dev0`, v3 Chassis Graduated) | Without ComfyUI Server? | Notes |
| :--- | :--- | :--- | :--- |
| Wish -> `StoryRoom` -> `ShotDirector` -> `DirectorIR` -> `G6` | Real local GGUF (`R19-001`–`R21-001`) + template default | Yes (`0` HTTP/socket calls) | `Qwen3.5-9B-Q4_K_M.gguf` aligns `修表匠`/`迷路的黑猫`, `manju` 4 operators, `Act2Cut` isolation, `VIDEO.md` export, `10/10` prosody matrix |
| `G1-G6`, Wave D/H/I audits, `BoundedRepairExecutor`, `19` routes | Real CPU (NumPy/stdlib) | Yes | Zero top-level `torch`, `AWE = 0.0`, CI-lower-bound kappa gate, disagreement slice, lip-sync lag offset |
| Multi-register SSR Voice (`Qwen3-TTS`) + 4-bed + *Ma* | Real local Protocol executor (`R17-001`–`R21-001`) | Yes (`0` daemons) | Winner **`98.05/100`**, naturalness **`93.99/100`**, intelligibility **`4/4`**, `ffmpeg` AAC **`-23.9 dBTP`**, `0` clones |
| `Real-CUGAN 4K` (`spandrel` + Lanczos blend) & `comfy_kitchen` | Real RTX 5060 GPU | Yes | 2-pass 4K (`lanczos_detail_blend=0.15`, `1,956.67 MiB`, `frame_delta=0`, `mean_corr=0.9466`) |
| `NativeDiffusersAVExecutor` (`Wan2.2-TI2V-5B` / opt-in `LTX-2`) | **Real RTX 5060 8 GB (`R21-001`)** | Yes (`local_files_only=True`) | `512x288 x 17f` `stream=False` (`6,929.56 MiB`, `8.49 s/step`) vs `stream=True` (`7,108.77 MiB`, `3.98 s/step`, `2.13x`), `832x480 x 17f` (`6,724.77 MiB`, `8.34 s/step`) |
| `CosyVoice3` TTS | Blocked dep | Yes (separate script) | Pinned to `torch==2.3.1+cu121` (`BLOCKED_RUNTIME_DEP`) |
| `OpenBMB/VoxCPM2` (`Apache-2.0`) 48 kHz + Wave I.5 primitives | Dual-backend & CPU planners (`v0.6.1`) | Yes (`0` downloads) | 9 dialects, `biometric_clones=0`, auto-fallback to `qwen3_tts`; `N20D3` latent-SR + `CodecOPSD`, `PropTurnaroundSpec`, Interactive-Lens, optical HUD, WCAG `2..4f` flash, vacuum-blast, letterbox, 3s kill router, `avcC` poster |

## Verified Benchmarks (RTX 5060 Laptop 8 GB)

| Check | Verified Result |
| :--- | :--- |
| Standalone `open-koma` CPU tests (`CUDA_VISIBLE_DEVICES=-1`) | **`667/667` PASS** (`v0.5.9-dev0`, `v3_loc=8,250<=8,500`, `legacy_loc=51,180<=51,200`, `islands=0`, curated binaries `14.352 MiB < 18.0 MiB`, PyPI upload pending) |
| **`R32` Wave 5 `v0.5.9-dev0` multi-character H3 fidelity benchmark** | Row #0 fix preserves `<Image 1..N>`/`<d>`/`</d>`/`<|cutoff|>` tokens; `RefBindingGuard` + `IdentityGuard` + pristine 48 kHz dry-stem mastering (`Qwen3-TTS VoiceDesign -> Base`, `0` clones, `47.0 Hz` F0 gap, `distance_acoustics=True`). `1920x1080`, `695f`, `28.958s`, `30.27 MiB`, `-15.5 LUFS / LRA 2.8 / -1.4 dBTP`, `sharpness=0.5022`: `S04A` A/B winner `cold12` (`active_ratio 0.921 vs 0.169`, `~2x` faster), **`ref_binding 6/6 PASS`**, **`Qwen2.5-Omni-7B` per-shot veto `6/6 PASS` (`trailing=False`, headcount `2/2/2/1/2/2`)**, **`sleeve_bleed_s06=0.0463 PASS`**, `cuts 5/5 PASS`, `consistency 4/4 PASS (0.904–0.927)`, `frz=0.0s` on all 6 shots. Honest unrelaxed numeric flags: `on-2s` `stutter` on `S02/S04A/S04B`, `S06` ambient light-side flag, `Ma=-33.36 dBFS` (`drop 15.43 dB`), `S06` push-in border luma span `28.77`. **Base v3 video chassis graduated -> next phase: Video Design Layer.** |
| `R23-001` Wave K `v1.0.0-rc2` *Midnight Pudding Heist* (100% net-new) | `0` recycled frames, `0` raw T2V, `4/4` anchored `Wan2.2 I2V` (`33f`, `<= 5,974 MiB`), `3/3` Kuchipaku lip-sync (`av_corr=0.690–0.778`, `sil_twitch=0.0`), `3/3` voice arms `arc_pass=True` (`qwen3_tts` winner `f0_span=6.587 st`, `breath=0`, `intel=100%`), `3840x2160` 4K `Real-CUGAN` (`383f`, `15.96s`, `mean_corr=0.9985`, `Ma -114.98 dBFS`, `-4.5 dBTP`; intentional fridge-dark->ceiling-light reveal trips `palette_l1_jump=0.6829`) |
| `R22-001` Wave J `v1.0.0-rc2` flagship E2E (15/15 gates) | `0` HTTP/socket calls, `0` downloads, `0` clones, `C: 144.147 GiB`: Stage 0 `Qwen3.5-9B` `live_local_writer` (`50.312s`); 20-step `Wan2.2-TI2V-5B` `t2v_off` (`109.233s`, `40/0`) vs `t2v_on` (**`54.504s`**, **`2.004x`**, `40/16` reuses, SSIM `0.77529`, `.pt` cache `0.522s`) + `i2v_on` (`47.327s`, **`5,558 MiB`**); `VoxCPM2` 48 kHz (`62.313s`, `78.4`, `3/4`) vs **`Qwen3-TTS`** 24 kHz (`153.422s`, **`92.63`**, **`4/4`**); `15.0s` 4K `Real-CUGAN` showreel (`3840x2160`, `360f`, `-2.4 dBTP`, `mean_corr=0.999306`, `letterbox passed=true`) |
| Critic adversarial fuzzer | **`AWE = 0.0`**, `0` false rejects (`25/25` G1-G5 + `9/9` Wave D) |
| `R21-001` real RTX 5060 8 GB `Wan2.2-TI2V-5B` E2E | `0` HTTP/socket calls, `0` downloads, `0` biometric clones, `C: 140.34 GiB`: `512x288 x 17f` `stream=False` **`6,929.56 MiB`** driver (`4,531.96` alloc, `8.49 s/step`) vs `stream=True` **`7,108.77 MiB`** (**`3.98 s/step`**, **`2.13x` faster**, byte-identical `201,446 B` MP4); `832x480 x 17f` **`6,724.77 MiB`** (`8.34 s/step`); Stage 3 SSR **`98.05/100`**, naturalness **`93.99/100`**, intelligibility **`4/4`**, `ffmpeg` AAC **`-23.9 dBTP`**, 4K `Real-CUGAN` (`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`); Stage 0 `修表匠`/`迷路的黑猫`, `VIDEO.md` `2,482 B` |
| `R20-001` Wave H offline proof | `0` HTTP/socket calls, `0` downloads, `0` biometric clones, ASCII slugs (`spk_1e450418_take_01..03.wav`), `C: 154.29 GiB`: Stage 0 `Qwen3.5-9B` (`offline_story=False`, `538.866s`, `10/10` prosody, `4` foley / `3` *Ma*), Stage 3 winner **`94.78`**, naturalness **`87.71/100`** (`4,202.19 MiB`), Stage 2 `blocked_dependency` (`no_local_video_model_found`, RSS `8,312.41 -> 300.75 MiB`; `b01` breathy onset flagged `2/5=0.40`, `post_aac=null`, `device_used_peak_mib=null`) |
| `R19-001` Stage 0 GGUF + Design-Then-Lock synthetic audio | `0` HTTP/socket calls, `0` downloads, `0` biometric clones: `Qwen3.5-9B-Q4_K_M.gguf` (`native_llama_cpp`) + `Qwen3-TTS` `VoiceDesign K=3` -> `Base` (`44.636s`, `4,162.92 MiB`), **`naturalness=96.24/100`**, `speaker_f0_cv=0.0566`, `stiff=[]`, `RMS 2.4176->0.0 dB`, `peak=-2.5 dBFS`, immutable 4-bed + `Ma` |
| `R18-001` zero-daemon 2.5D ONNX optics proof | `0` HTTP/socket calls, `0` downloads, `depth=0.842s`, `matte=10.173s`, `12.0 eff_dps`; `dolly_in` `1.137/1.029` (`86.32px`, PASS) vs `zoom_in` `1.0605/1.0605` (`0.0221px`, flags `DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE` when checked as dolly); `120.0 BPM` (`0.999`) |
| `R17-001` zero-daemon Stage-3 executors | `0` HTTP/socket calls, `0` downloads, `partial_executed`: `Qwen3-TTS` `4` lines (`4,095.58 MiB`, `-2.5578 dBTP`, RMS `4.681->0.0 dB`, immutable 4-bed + `Ma`) + `spandrel` 4K `12f` (`58.432s`, `2,010.91 MiB`, `2.446x` vs bicubic 4K, WCAG `11.361`/`7.254`) |
| `R16-001` zero-daemon + `spandrel` 4K | `0` socket/`urlopen` calls (`:11434` alive); `2xHFA2kReal-CUGAN` 4K in `1.182s` (`2,048.68 MiB`, `3.642x` sharpness); `5/5` `comfy_kitchen` kernels |
| `R16-001` 4-bed audio + *Ma* pocket | `72.0 dB` drop, immutable `mx`/`amx`, post-AAC `-5.8206 dBTP` (`0` biometric clones) |
| `R16-001` D3.1 non-rain leak ablation | Weather/cool-cyan `48 -> 0`, soundscape `54 -> 0`, lighting lock `3 -> 0` |
| `R15-001` non-rain folklore 2-block E2E | B1 `84.53`, B2 `92.98`, RMS `5.941 -> 0.000 dB`, `472-528s`/block, `eff_dps=5.51` |
| `R14-001` `Qwen3-TTS-1.7B-VoiceDesign` | `4` lines in `47s` (`VRAM 4,276 MiB`), `-2.8436 dBTP` |
| `R12-001` `PrefixStream 39f` seam | Raw seam `5.454 -> 0.810` (`-85.1%`), 6f `5.925 -> 1.021` |
| `Real-CUGAN 4K` full 124f clip (`v0.1.1`) | `618.89s`, `VRAM 3,502 MiB`, `14.63 MiB`, `peak=-1.461 dBFS` |

## Upstream Weight Non-Redistribution Notice

| Component | License | Notes |
| :--- | :--- | :--- |
| `open-koma` code & schemas | `Apache-2.0` | Clean-room harness, zero weights |
| `SeedVR2-3B INT8`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3` | `Apache-2.0` | Optional user-fetched weights |
| `Real-CUGAN 2x`, `TAEH3` | `MIT` | Optional 4K upscaler & preview VAE |
| `MiniMax-H3` DiT / Qwen3-VL / VAEs / Turbo LoRAs | **`MiniMax-H3 Community License`** | **NOT Apache-2.0.** Review regional & commercial terms upstream |

## Honest Limitations

- `--fast-disk` regressed Windows NVMe throughput (`148.2s/it`, `3.7x` slower); keep `fast_disk=False`.
- `12-step` base model at `CFG=1.0` collapsed audio (`rms=-39.772 dBFS`).
- `pi-H3 1.5` requires `fl2va` (not `ref2va Q4_K`); `Spark-Attn` is PCIe-bound on 8 GB (`0.947x`).
- `NativeDiffusersAVExecutor` in `v0.6.0` ran `Wan2.2-TI2V-5B-Q4_K_M.gguf` `executed_in_process` on RTX 5060 8 GB (`6,724.77–7,108.77 MiB` driver peak, CPU UMT5 `~286–372s`, `host_rss=20.6–21.4 GiB`, `PrivateUsage=39.1–40.2 GiB`; 5-step smoke shows warm under-denoising).
- `R20-001` system Python ships `torch 2.12.0+cpu` and no `ffmpeg` on PATH (`device_used_peak_mib=null`, `post_aac_true_peak_dbtp=null`); `.venv_tts` runs CUDA (`4,202.19 MiB`).
- `R15-001` hit `eff_dps=5.51` (below `[10.9, 13.4]`); `CosyVoice3` is `BLOCKED_RUNTIME_DEP`.

## Citation

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Wish-to-Video local director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {0.5.9.dev0},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```
