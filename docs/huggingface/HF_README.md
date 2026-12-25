---
license: apache-2.0
tags:
  - video-generation
  - anime
  - wish-to-video
  - video-design
  - 8gb-vram
  - mcp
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
  <strong>Local Wish-to-Video &amp; Video Design harness for 8 GB GPUs.</strong><br/>
  Pure-stdlib shot graph, 6-stage Video Design contracts, 8-tool MCP server, and adversarial critics. Apache-2.0, zero bundled weights, zero API rent.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.5.10-dev0">
    <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/hero-live-demo.webp" alt="open-koma 4-cut golden-hour anime showcase (1280x720 @ 12fps on-2s, supersampled from Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.5.10-dev0"><img src="https://img.shields.io/badge/release-v0.5.10--dev0-a65d37?style=flat-square" alt="Release v0.5.10-dev0"/></a>
  <a href="#verified-benchmarks-and-ci"><img src="https://img.shields.io/badge/CPU%20tests-682%2F682%20PASS-567846?style=flat-square" alt="CPU tests: 682/682 PASS"/></a>
  <a href="#verified-benchmarks-and-ci"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
</p>

- **Code repository**: https://github.com/jjjjjjjjnnjnn/open-koma
- **Hugging Face repo**: https://huggingface.co/JiajunRong/open-koma
- **Weights bundled here**: **None (`0` bytes).** Source code, schemas, original CC0 plates, and offline tests only.

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/>
</p>

## What Is New in `v0.5.10-dev0`

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/method.webp" alt="open-koma end-to-end architecture diagram" width="100%"/>
</p>

- **Clean-room Video Design Layer (`koma_h3/v3/design/`)**: zero top-level heavy imports (`numpy` loaded lazily).
  - `lighting_and_cel.py`: `RefSheetAntiHaloSpec`, `DirectionalLightingSpec`, neutral flat-lit model-sheet prompt compiler, 360-degree magenta rim-halo detector, and HSV P90 saturation / speckle / flatness audits.
  - `composition_and_acting.py`: `CompositionDesignSpec` (3-plane depth, foreground over-shoulder framing, negative space), `ActingChoreographySpec` (Chekhov micro-prop ban such as `"tiny pebble"` + shot-duration CV), and `EndingBreathSpec` (`0.8-1.2s` fade-to-black).
  - `prop_ledger.py`: `PropConservationLedger` catching count overflows, unacquired objects, and exclusive-quantifier contradictions (`"last can"` followed by a second copy).
  - `capsule_recipe.py`: strict JSON `VideoDesignCapsule` (`allow_nan=False`) and calibrated `YOFUKASHI_NIGHT_CAPSULE`.
- **Pure-NumPy Cel Satsuei v3 (`koma_h3/v3/satsuei/cel_satsuei_v3.py`)**: flat-plane speckle scrub, soft-knee HSV saturation cap, subtle colored lineart (`irotresu`), directional shadow falloff (`para`), and cosine fade-to-black.
- **Cross-Platform CI Fixes (`51774731661`)**: added `.gitattributes` LF normalization, Python 3.10-safe `tomllib` fallback in tests, deterministic O(N) JSON nesting-depth guard (`MAX_JSON_DEPTH = 128`) in `koma_h3/v3/mcp_server.py` (`448 <= 450 LOC`), and `setuptools>=68.0` in `[project.optional-dependencies].dev`.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Shot graph &amp; 3-plane staging</strong><br/>
      <code>ShotGraphV3</code>, <code>QDCreativeBrain</code>, <code>17k+5</code>/<code>4n+1</code> grids, and cuts split by <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Critics &amp; 19-route repair</strong><br/>
      Pure-NumPy gates catch glare, halos, freezes, axis flips, and prop leaks (<code>25/25</code> G1-G5 + <code>9/9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-bed stems</strong><br/>
      Synthetic-only audition (<code>0</code> clones), scale-coupled acoustics, immutable <code>mx</code>/<code>amx</code> stems, cosine <em>Ma</em> pockets.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K upscale &amp; cel satsuei</strong><br/>
      In-process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>2.45x-3.64x</code> sharpness), speckle scrub, saturation cap, <code>on-2s</code> cadence.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/>
    </td>
  </tr>
</table>

## Verified Benchmarks and CI

| Check | Result |
| :--- | :--- |
| **`v0.5.10-dev0` offline CPU suite** | **`682/682` PASS** (`135.1s`, `CUDA_VISIBLE_DEVICES=-1`), `zero_trust --strict PASS` (`files=280, active_errors=0`), `loc_ratchet --strict PASS` (`v3=9,512<=9,800`, `legacy=51,180<=51,200`, `islands=0`), `oss_preflight PASS` (`error_count=0`, `14.352 MiB`), `critic_fuzz AWE=0.0` (`25/25`, `wave_d=9/9`, `false_rejects=0`) |
| **`R32` Wave 5 (`v0.5.9-dev0`, Colab L4)** | `1920x1080`, `695f`, `28.958s`, `-15.5 LUFS / -1.4 dBTP`, `ref_binding 6/6`, `Qwen2.5-Omni-7B` veto `6/6` (headcount `2/2/2/1/2/2`), `sleeve_bleed_s06=0.0463`, `cuts 5/5`, `cons 4/4`, `frz=0.0s`, `47.0 Hz` synthetic F0 gap; 4 visual defects reproduced and gated by `test_video_design_layer.py` (`15/15`) |
| **`R30` Wave 3 (`0.5.7.dev0`, Colab L4)** | Same-seed freeze cut `-95%` (`2.458s -> 0.125s`), `PrefixStream 39f` `seam_mae=3.41`, `1920x1080` `13.04s` |
| **`R28` Fusion W1 (`0.5.5.dev0`, Colab L4)** | `3840x2160` 4K, `266f`, `12/12` PASS (`S03 av=+0.624`, `S05 av=+0.727`, `hair_delta_e=0.0`) |
| **`R21-R23` local 8 GB (`RTX 5060`)** | `Wan2.2-TI2V-5B` GGUF (`5,558-7,108 MiB`, `2.004x` step cache), `Real-CUGAN 4K`, `Qwen3-TTS` (`92.63`), `R23` Kuchipaku (`av_corr=0.690-0.778`) |

## License and Region Policy

- **Code, configs, schemas, tests, CC0 plates**: `Apache-2.0`. Zero bundled weights. Zero `insightface` runtime usage (anime ROI uses MIT `hysts/anime-face-detector-hrnetv2`).
- **Opt-in community backends**: `minimax_h3_*` is blocked under `--apache-only` and excluded for `EU/DE/UK/US/KR` and unknown/empty regions. See [THIRD_PARTY_LICENSES.md](https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md).
