<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Wish-to-Video, locally. Break closed-model paywalls.</strong><br/>
  One sentence in, directed shots out on your own 8 GB GPU — Apache-2.0 open source, zero per-reroll API rent.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4-cut golden-hour anime showcase (1280x720 @ 12fps on-2s, supersampled from Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2"><img src="https://img.shields.io/badge/release-v1.0.0--rc2-a65d37?style=flat-square" alt="Release v1.0.0-rc2"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#5-minute-quickstart"><img src="https://img.shields.io/badge/CPU%20tests-365%2F365%20PASS-567846?style=flat-square" alt="CPU tests: 365/365 PASS"/></a>
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#why-wish-to-video">Contrast</a> ·
  <a href="#how-one-wish-becomes-a-directed-film">Walkthrough</a> ·
  <a href="#what-works-out-of-the-box-today">Maturity</a> ·
  <a href="#5-minute-quickstart">Quickstart</a> ·
  <a href="#verified-benchmarks-rtx-5060-laptop-8-gb">Benchmarks</a> ·
  <a href="#honest-falsifications--known-limits">Limits</a> ·
  <a href="#updates">Updates</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## Why Wish-to-Video?

| Dimension | Closed Video APIs (Pay-per-gacha Monopoly) | Manual 40-Node Local Workflows | `open-koma` (Local Wish-to-Video) |
| :--- | :--- | :--- | :--- |
| **Cost per 10 takes** | Pay per clip generation and retry; API rent scales with every failed roll | Electricity only, but hours of manual graph repair and retakes | Electricity only; `Apache-2.0` kernel with zero API fees and zero weights bundled |
| **Fixing 1 flawed frame or line** | Pay again and pray the rest of the clip holds together | Manual masks, frame swaps, and hand-tuned ComfyUI links | `19` defect-to-repair routes (`surgical_repair.py`); zero blind seed reroll |
| **Directing & story craft** | Single-prompt lottery; no structured reversal, staging, or subtext | External docs and spreadsheets disconnected from the render graph | Autonomous 5-step `StoryRoom`, 3-plane `ShotDirector`, `ColorScript`, `Axis180`, and `G6` critic |
| **Lock-in & portability** | Black-box API rent, quota limits, and closed weights | Fragile custom-node graphs pinned to one server version | `Apache-2.0` harness, 4 prompt dialects, pluggable open backends (`--apache-only` supported) |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/></a>
</p>

---

## How One Wish Becomes a Directed Film

Take the non-rain wish behind the 4-cut, `7.75s` showcase above: `"Golden-hour rooftop, commuter train passing, serene turn and smile."`

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma end-to-end 5-stage pipeline diagram" width="100%"/>
</p>

1. **StoryRoom 5-step script + `G6` (`koma_h3/wish_brain/story_room.py`, `critic/story_critic.py`)**
   Selects one of 6 wish-adaptive archetypes, extracts actual wish anchors (`rooftop`, `commuter train`, `turn`, `smile`), drafts freeform prose (`temp=0.90`, `top_p=0.92`, zero rigid JSON constraint), enforces a single climax with causal setup-payoff (`value_turn`, `subtext_layers`: `said`/`unsaid`/`unsayable`, `echo_prop`, `open_loop_hook`), strips AI clichés via `script_anti_ai`, and compresses constraints to `<= 30%`. `G6` runs up to `3` autonomous rewrite loops without human pauses.
2. **ShotDirector 3-plane staging, `ColorScript`, `Axis180`, and 4-dialect `DirectorIR` (`shot_director.py`, `director_ir.py`)**
   Plans motivated shot scales (`WS -> MCU -> ECU -> CU`, `28/50/85/85 mm`), 3-plane staging (railing foreground, heroine midground, sun and cloud bank background), one golden-hour `ColorScript` key, `FLAT_2D_UNSAFE_MOVES` remapping, and `validate_axis_180_continuity`. Compiles `17k+5` (`minimax_h3`) or `4n+1` (`wan22_apache`) blocks, merges compatible `G1`/`G2` `generation_units`, and emits 4 prompt dialects (`minimax_h3`, silent `<=100`w `wan22_apache`, positive-only `seedance_style`, `kling_style`).
3. **Voice-First audio acting + 4-bed `DX/MX/FX/AMX` + *Ma* silence (`koma_h3/audio_acting/`)**
   Enforces `require_synthetic_or_cc0_anchor=True` (zero biometric cloning), scores vocal casting takes, assigns persistent `(S1)`/`(S2)` actor casting lines, isolates speech away from `overall_soundscape`, tracks immutable `FourBedStemManifest` stems (`DX`/`MX`/`FX`/`AMX`), enforces contact-only foley, and carves click-free cosine-faded *Ma* silence pockets (`-72.0 dB` drop in `R16-001`) with `-2.5 dBFS` pre-AAC headroom.
4. **Prefix continuation, 4K upscale & `on-2s` cadence (`koma_h3/runtime/`)**
   `PrefixStream 39f` cosine-feathered AV continuation aligns multi-block seams (`5.454 -> 0.810` raw seam luma delta, `-85.1%` in `R12-001`). In-process `spandrel` `2xHFA2kReal-CUGAN` lifts frames to `3840x2160` (`MIT`), and `anime_cadence_engine.py` resamples toward the real-anime `on-2s`/`on-3s` band (`10.9-13.4 eff_dps`).
5. **`G1–G6` Critics, 19-route surgical repair & layered `VIDEO.md` (`critic/`, `harness/`, `reverse/`)**
   Audits optical flicker, exposure ceiling (`<= 215.0`), camera-vs-motion freeze (`dead_freeze_motion`), black-frame *Ma* whitelists, pixel text clutter, VBench-2.0 intrinsic faithfulness, and `axis_180_flip`. Routes failures through `19` deterministic actions (`DEFECT_TO_REPAIR_ACTION`) with monotonic no-regression guards, and exports compact `VIDEO.md` plus lazy `video/*.md` reverse-analysis bundles.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Plan blocks &amp; 3-plane staging</strong><br/>
      <code>StoryRoom</code>, <code>K=5</code> divergent treatments, <code>17k+5</code>/<code>4n+1</code> grid alignment, and four rooftop cuts (<code>1.25s</code> / <code>1.75s</code> / <code>1.67s</code> / <code>3.08s</code>) split by <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Spot &amp; repair (19 routes)</strong><br/>
      Pure-NumPy critics catch glare, chromatic fringe, white borders, frozen listeners, and axis flips (<code>34/34</code> exploits: <code>25</code> G1-G5 + <code>9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-bed stems</strong><br/>
      Synthetic F0 audition inside a <code>110-185 Hz</code> band (<code>129.3 Hz</code> winner, score <code>85.03</code>), immutable <code>mx</code>/<code>amx</code> stems, contact-only foley, and a <code>-72.0 dB</code> <em>Ma</em> pocket.<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K upscale &amp; on-2s</strong><br/>
      In-process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>) lifts to <code>3840x2160</code> (<code>2.45x</code>-<code>3.64x</code> sharpness) on 8 GB GPUs (<code>SeedVR2-3B INT8</code> targets <code>16-24 GB+</code>) with <code>on-2s</code> cadence control.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/></a>
    </td>
  </tr>
</table>

---

## What Works Out-of-the-Box Today

Status reflects actual code execution on **RTX 5060 Laptop 8 GB / 32 GB Windows RAM** as of `v0.5.0`:

| Capability | Current Status | Runs Without ComfyUI Server? | Notes |
| :--- | :--- | :--- | :--- |
| Wish -> `StoryRoom` -> `ShotDirector` -> 4-dialect `DirectorIR` -> `G6` | **Real local GGUF (`R19-001` / `R20-001`) + template default** | Yes (`0` HTTP/socket calls) | `Qwen3.5-9B-Q4_K_M.gguf` aligns `speaker_id`, rewrites spoken delivery, smooths emotion arcs, and outputs `SceneAudioBlueprint` (`4` foley, `3` *Ma* pockets); `StoryRoom` JSON falls back deterministically when invalid |
| Critics (`G1-G6`), Wave D/H audits, `19`-route `BoundedRepairExecutor`, `VIDEO.md` | **Real CPU (pure NumPy/stdlib)** | Yes | Zero top-level `torch`; `AWE = 0.0`, `0` false rejects; kappa 95% CI, 10% PASS sampling, correlated-judge dedup |
| Multi-register SSR Voice (`Qwen3-TTS`) + 4-bed + *Ma* + RMS leveling | **Real local Protocol executor (`R17-001` / `R20-001`)** | Yes (`0` daemons) | ASCII audition slugs (`spk_1e450418_take_01..03.wav`), winner `94.78`, naturalness `87.71/100` (`R19-001`: `96.24`), `4,202.19 MiB`, `0` biometric clones |
| `Real-CUGAN 4K` (`spandrel` + optional Lanczos blend) & `comfy_kitchen` `sm_120` | **Real in-process / local subprocess RTX 5060 GPU** | Yes | `12f` 4K in `58.432s` (`2.446x` vs bicubic 4K), frame-alignment check, WCAG `11.361`/`7.254` |
| `NativeDiffusersAVExecutor` (`Wan2.2-TI2V-5B` GGUF / opt-in `LTX-2`) | **In-process executor (`R20-001`: `blocked_dependency`)** | Yes (`local_files_only=True`) | Sequential 3-phase 8 GB staging + CPU-parked tiled VAE + CFG branch step-cache isolation; reports `no_local_video_model_found` honestly when no local checkpoint is cached (`0` downloads) |
| Expressive TTS (`CosyVoice3` / `Qwen3-TTS`) | **Local subprocess / blocked dep** | Yes | `Qwen3-TTS-1.7B` runs via `.venv_tts`; `CosyVoice3` remains `BLOCKED_RUNTIME_DEP` (`torch==2.3.1+cu121` pin vs `sm_120`/Py3.13) |

---

## 5-Minute Quickstart

### Offline CPU mode (zero GPU, zero weights, zero external daemons)

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Run offline tests with CUDA disabled (zero top-level torch)
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v

# Run clean-room hygiene, curated binary budget, and AWE == 0.0 audit
python -X utf8 -B scripts/oss_preflight_audit.py

# Compile one wish in default zero-daemon native mode
open-koma \
  --wish "A 30s woodblock folklore satire short with a yellow weasel and lantern at dusk" \
  --backend wan22_apache \
  --apache-only \
  --dry-run \
  --json
```

`koma-wish` is an alias for `open-koma`. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the complete 26-flag CLI table.

### Core CLI Flags (`scripts/wish.py`)

| Flag | Default | Purpose |
| :--- | :--- | :--- |
| `--wish` | required | Natural-language wish (`EN`, `ZH`, `DE`, `JA`) |
| `--execution-mode` | `native` | `native` (zero-daemon planner) or opt-in `external_legacy` (ComfyUI / external LLM) |
| `--backend` | `auto` | `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream`, `wan22_apache`, `longlive_v2_apache`, `code_render_spec` |
| `--apache-only` | `false` | Restrict backend selection to `Apache-2.0` weights only |
| `--resolution` / `--upscaler` | `auto` / `auto` | `480p`, `720p`, `768p`, `1080p`, `4k`; `real_cugan` or `seedvr2` |
| `--blocks` / `--steps` | `auto` / `auto` | Block count override (`1-6`) and step count (`4`, `8`, `12`) |
| `--native-llm-gguf` | `None` | Local `.gguf` path for optional in-process Stage-0 creative writer |
| `--offline-story` | `false` | Force deterministic offline `StoryRoom` writer |
| `--dry-run` / `--autonomous` / `--json` | `false` | Offline CPU run, no mid-loop pauses, strict RFC-8259 JSON stdout |

### Output Directory Tree

```text
open-koma_run/
├── hero_package.json     # Full result: Director IR, StoryScript, ColorScript, G6, NativeFilmEngine plan, traces
├── wish_spec.json        # Parsed language, intent flags, optical rules, resolved MotionLexicon terms
├── director_ir.json      # Aligned blocks, active_dialect_prompts, generation_units, planned_holds
└── (optional live bridge)
    └── block_XX/         # Per-block rendered clips, _cadence.mp4, and upscaled target MP4
```

### Optional Local Weights Setup (user-initiated)

Read [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) first, especially **MiniMax-H3 Community License** terms.

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## Verified Benchmarks (RTX 5060 Laptop 8 GB)

Measured locally on **RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM** (`fast_disk=False`, `LISTEN_8188=0` after runs):

| Run / Benchmark | Verified Result | Notes |
| :--- | :--- | :--- |
| Standalone `open-koma` CPU tests | **`321/321` PASS** (`CUDA_VISIBLE_DEVICES=-1`, `55.476s`, `0` top-level `torch`) | Curated binaries `14.352 MiB` (< `18.0 MiB`) |
| Critic adversarial fuzzer | **`AWE = 0.0`**, `0` false rejects (`25/25` G1-G5 + `9/9` Wave D) | `koma_h3.critic.run_critic_fuzz_gate()` |
| **`R21-001` real RTX 5060 8 GB `Wan2.2-TI2V-5B` E2E** | **`executed_in_process`** (`local_files_only=True`, `0` downloads): `512x288 x 17f` `stream=False` **`6,929.56 MiB`** driver (`4,531.96` alloc, **`8.49 s/step`**) vs `stream=True` **`7,108.77 MiB`** (**`3.98 s/step`**, **`2.13x` faster**, byte-identical `201,446 B` MP4); `832x480 x 17f` **`6,724.77 MiB`** (`8.34 s/step`). Stage 3 SSR **`98.05/100`**, naturalness **`93.99/100`**, intelligibility **`4/4` PASS**, `ffmpeg` AAC **`-23.9 dBTP`**, 4K `Real-CUGAN` (`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`) | Stage 0 `修表匠`/`迷路的黑猫`, `Act2Cut` isolated, `VIDEO.md` `2,482 B`; live retry clean JSON (`dialogue_lines[1].text_empty`); `C: 140.34 GiB`; `stream=True` hook logged `total_calls=1` |
| **`R20-001` Wave H offline proof** | `0` HTTP/socket calls, `0` downloads, `0` biometric clones, ASCII slugs only (`spk_1e450418_take_01..03.wav`), `C: 154.29 GiB`: Stage 0 `Qwen3.5-9B` (`offline_story=False`, `538.866s`, `修表匠`, `10/10` prosody matrix, `4` foley / `3` *Ma* pockets) + Stage 3 winner **`94.78`**, naturalness **`87.71/100`** (`speaker_f0_cv=0.076`, `4,202.19 MiB`) + Stage 2 `blocked_dependency` (`no_local_video_model_found`, RSS `8,312.41 -> 300.75 MiB`) | `b01` breathy onset flagged (`2/5=0.40`), `post_aac=null` (no `ffmpeg` on PATH), `device_used_peak_mib=null` (`torch 2.12.0+cpu`) |
| **`R19-001` Stage 0 GGUF + voice lock** | `Qwen3.5-9B-Q4_K_M.gguf` + `Qwen3-TTS` `VoiceDesign K=3` -> `Base` (`44.636s`, `4,162.92 MiB`), **`naturalness=96.24/100`**, `speaker_f0_cv=0.0566`, `RMS 2.4176->0.0 dB` | `0` HTTP/socket calls, `0` biometric clones |
| **`R18-001` zero-daemon 2.5D ONNX optics** | `depth=0.842s`, `matte=10.173s`, `12.0 eff_dps`; `dolly_in` `86.32 px` PASS vs `zoom_in` `0.0221 px`; `120.0 BPM` (`0.999`) | Re-checked at `3.2 px` threshold (`1.304 px` PASS) |
| **`R17-001` zero-daemon Stage-3 executors** | `0` HTTP/socket calls, `0` downloads, `partial_executed`: `Qwen3-TTS` `4` lines (`4,095.58 MiB`, `-2.5578 dBTP`, RMS `4.681->0.0 dB`, immutable 4-bed + `Ma`) + `spandrel` 4K `12f` (`58.432s`, `2,010.91 MiB`, `2.446x` vs bicubic 4K, WCAG `11.361`/`7.254`) | `stage_0/1/2` stay `plan_only` |
| **`R16-001` zero-daemon + `spandrel` 4K** | **`0` socket/`urlopen` calls** with host `:11434` alive; **`2xHFA2kReal-CUGAN`** 4K in **`1.182s`** (`2,048.68 MiB`), `LapVar 3.62 -> 13.19` (**`3.642x`**) | `5/5` `comfy_kitchen` kernels (`sol_attn` `3.764 ms`, `nvfp4` `4.947 ms`, `MAE=0.0716`) |
| **`R16-001` 4-bed audio + *Ma* pocket** | Pocket RMS drop **`72.0 dB`**, frozen `mx`/`amx` immutable, post-AAC **`-5.8206 dBTP`** | Synthetic `R14-001` WAVs; `0` biometric clones |
| **`R16-001` D3.1 non-rain leak ablation** | Rain/weather/cool-cyan leaks **`48 -> 0`**, soundscape **`54 -> 0`**, lighting lock **`3 -> 0`** | `3` non-rain wishes (`b4f4f51 -> 8b7cefe`); `all_g6_passed=true` |
| **`R15-001` non-rain folklore 2-block E2E** | B1 `84.53`, B2 **`92.98`**, RMS match **`5.941 -> 0.000 dB`**, post-AAC `-7.7927 dBTP` | `472-528s` / `~5s` block, `VRAM 7,380 MiB`, `eff_dps=5.51` |
| **`R14-001` synthetic voice casting** | `Qwen3-TTS-1.7B-VoiceDesign`: `4` lines in **`47s`** (`VRAM 4,276 MiB`), post-AAC `-2.8436 dBTP` | `CosyVoice3` weights (`5.0543 GiB`) logged `BLOCKED_RUNTIME_DEP` |
| **`R12-001` `PrefixStream 39f` seam** | Raw seam luma delta **`5.454 -> 0.810` (`-85.1%`)**, 6f **`5.925 -> 1.021`** | `MAE 5.922 -> 2.939`, `0` crashes/OOM |
| **`Real-CUGAN 4K` full 124f clip** (`v0.1.1`) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` output | `peak=-1.461 dBFS`, `clip=0.0` |

### Hardware Profiles (`config/h3_profiles.json` v1.1)

| Profile | GPU / RAM | Default DiT Loader | Draft / Hero / Export | Offload | Default Upscaler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8 GB (`sm_120`), 31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3-stage, `fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090 (`sm_89`), 24 GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3-stage (`FP8` DiT) | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+ (`sm_90`/`sm_120`), 96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | Resident | `seedvr2` |

---

## Honest Falsifications & Known Limits

| Tested Idea | Observed Failure | Action Taken |
| :--- | :--- | :--- |
| `--fast-disk` on Windows NVMe + 32 GB RAM | `148.2s/it` (`3.7x` slower), `RAM 32,227.1 MiB` | Locked `fast_disk=False` |
| `12-step` base model at `CFG=1.0` | Audio collapsed (`rms=-39.772 dBFS`) | Kept Turbo `8-step` for joint AV |
| `pi-H3 1.5` LoRA on `MiniMax-H3 ref2va Q4_K` (`R11-001`) | Requires `fl2va` base; blocks `25-49` diverged `>rank 1024` | Marked `NO-GO_BLOCKED_BASE_VARIANT` |
| `Spark-Attn` speedup on 8 GB (`R11-001b`) | `composite 80.53 -> 82.79` but `0.947x` PCIe-bound | Not enabled by default on 8 GB |
| `CosyVoice3` runtime on `sm_120` / Py3.13 (`R14-001`) | Pins `torch==2.3.1+cu121` | Logged `BLOCKED_RUNTIME_DEP`; zero torch downgrade |
| `R15-001` woodblock motion density | Measured `eff_dps=5.51` (below `[10.9, 13.4]` band) | Reported honestly; motion LoRAs did not beat vanilla `8step_v1.1` |
| `native` mode live video DiT (`v0.6.0`) | `Wan2.2-TI2V-5B-Q4_K_M.gguf` verified `executed_in_process` on RTX 5060 8 GB (`6,724.77–7,108.77 MiB` driver peak, CPU UMT5 `~286–372s`, `host_rss=20.6–21.4 GiB`, `PrivateUsage=39.1–40.2 GiB`); 5-step smoke on a 40–50 step model shows warm under-denoising | Run 30–50 steps (or distilled Turbo) for final quality; keep `stream=True` opt-in |
| Split Python env dependencies | `spandrel`/`comfy_kitchen` in `comfy_python`; `soundfile`/`qwen_tts` + CUDA `torch` in `.venv_tts`; system Python has `torch 2.12.0+cpu` and no `ffmpeg` on PATH | Documented explicitly; `R20-001` reports `device_used_peak_mib=null` & `post_aac=null` honestly |

---

## Updates

- **2026-12-23 (`v1.0.0-rc2`, pre-release RC)**: Shipped **Wave K**: atomic `anime_kuchipaku.py` (3-state cel mouth + blinks + `on-2s` RMS drive + head-drift tracking), `lip_and_freshness_audit.py` (`frozen_mouth_during_speech`, recycled-hash & sharpness audits), `acting_dynamics.py` (per-line cues, leading breath trim, `audit_dramatic_arc_contrast`), emotion-disentangled `VoxCPM2` (`K=3`) & `Qwen3-TTS` multi-anchor bank, and `NativeFilmEngine.evaluate_multishot_release_gates`. **`R23-001` *Midnight Pudding Heist*** (`15.96s`, `383f`, `3840x2160`, `0` recycled frames, `0` raw T2V, `4/4` anchored I2V, `3/3` lip-sync `av_corr=0.690–0.778` / `sil_twitch=0.0`, `qwen3_tts` winner `f0_span=6.587 st`, `Ma -114.98 dBFS`, `-4.5 dBTP`, **`365/365` tests**; intentional fridge-dark->ceiling-light reveal triggers `palette_l1_jump=0.6829`).
- **2026-12-23 (`v1.0.0-rc1`, pre-release RC)**: Shipped **Wave J**: packaged `open-koma` / `koma-wish` CLI (`koma_h3/cli.py`, `--version`, offline `doctor [--json]`, clean wheel without `scripts/`, zero PyPI upload yet); fixed 4 real-hardware bugs (`_StepCacheTransformerProxy` + `_PinnedExecDevicePipe`, cross-device `step_cache.py` `_align_like()`, CPU-parked I2V `vae.encode` borrow, `VoxCPM2._generate` seed check) plus atomic `.pt` prompt cache (`404.87s -> 0.52s`), static-frame offset tie-breaker (`0`), and live 9B alias/silent-beat parser (`live_local_writer`, `50.312s`). **`R22-001` (15/15 gates, RTX 5060 8 GB, `0` downloads, `0` clones)**: 20-step `Wan2.2-TI2V-5B` `t2v_off` (`40` calls / `0` reuses, DiT `109.233s`, delta `6,438 MiB`) vs `t2v_on` (`40` calls / **`16` reuses**, DiT **`54.504s`**, **`2.004x` speedup**, SSIM `0.77529`, delta `6,101 MiB`) + real `WanImageToVideoPipeline` `i2v_on` (`mode="i2v"`, DiT `47.327s`, peak **`5,558 MiB`**); `VoxCPM2` 48 kHz (`62.313s`, nat `78.4`, intel `3/4`) vs **`Qwen3-TTS`** 24 kHz (`153.422s`, nat **`92.63`**, intel **`4/4`**); `15.0s` 4K `Real-CUGAN` flagship showreel (`3840x2160`, `360f`, `post_aac_dbtp=-2.4 dBTP`, `mean_corr=0.999306`, `letterbox passed=true`, **`345/345` tests**).
- **2026-12-23 (`v0.6.1`)**: Shipped **Wave I.5**: pluggable Apache-2.0 **`OpenBMB/VoxCPM2`** 48 kHz Design-Then-Controllable-Lock voice backend + 9 Chinese dialects (`biometric_clones=0`, zero downloads, auto-fallback to `qwen3_tts`); `N20D3` two-stage latent-SR planner (`1.42x–1.5x`, zero intermediate VAE round-trip) + `CodecOPSD` static-ref token pruning planner (`70%–80%`); `PropTurnaroundSpec`, `validate_one_shot_one_intent`, `<=0.12` monumental scale ratio, Interactive-Lens camera grammar, post-compositor `OpticalHudOverlaySpec`, WCAG-safe `2..4f` `GraphicFlashSpec` (`<=3.0`/s), `1.65s` vacuum-blast transition (`-14.0 LUFS / -1.5 dBTP`), `audit_hidden_letterbox_bars`, `compute_still_triage_funnel_stats`, `diagnose_three_second_kill_layer`, and `build_lossless_poster_prepend_plan` (`321/321` tests PASS, `AWE=0.0`).
- **2026-12-23 (`v0.6.0`)**: Shipped **Wave I** + first real RTX 5060 8 GB in-process **`Wan2.2-TI2V-5B-Q4_K_M.gguf`** E2E proof (**`R21-001`**, `0` downloads, `0` biometric clones): `512x288 x 17f` `stream=False` (`6,929.56 MiB`, `8.49 s/step`) vs `stream=True` (`7,108.77 MiB`, **`3.98 s/step`**, `2.13x` faster, byte-identical MP4) + `832x480 x 17f` (`6,724.77 MiB`, `8.34 s/step`); Stage 0 fixes (`listener_id="迷路的黑猫"`, cold-start `_ensure_loaded()`, `manju` 4 anti-collision operators, `Act2Cut` 3-layer isolation, kinetic action beats, `VIDEO.md` export); Stage 3 SSR winner **`98.05/100`**, naturalness **`93.99/100`**, calibrated intelligibility **`4/4`**, `ffmpeg` AAC **`-23.9 dBTP`**, 4K `Real-CUGAN` (`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`); driver-first `VRAMStageGuard`, `LowRankModulationCache`, lip-sync cross-correlation lag offset, disagreement audit slice, and CI-lower-bound auto-reject gating (`306/306` tests, `AWE=0.0`, local wheel check clean).
- **2026-12-23 (`v0.5.0`)**: Shipped **Wave H**: text-layer spoken delivery rewriter (`rewrite_line_for_spoken_delivery`), `smooth_emotion_arc`, 3-register synthetic anchor bank (`dna_hash`), `10/10` prosody regression matrix, `audit_speech_intelligibility`, ASCII audition slugs, speaker-role alignment (`"修表匠"`), and `offline_story=False` live Stage 0 scene-craft hook (`foley_count=4`, `ma_pocket_count=3`); added **`NativeDiffusersAVExecutor`** (3-phase 8 GB staging, `z_dim==48`, `low_cpu_mem_usage=True`, CPU-parked tiled VAE, opt-in `LTX-2` profile split), `FixedScheduleStepCache` MoE `expert_switch_step` reset + CFG branch isolation, `VRAMStageGuard` `record_planner_decision` / host RSS / `PrivateUsage` / `cudaMemGetInfo`, Lanczos anti-plastic blend, `BoundedRepairExecutor`, clean-room music energy/silence & upscale alignment checks, `studio_clean` mode, `RationalCutFramePlan` (`Fraction`), and `eval_flywheel` kappa 95% CI / PASS sampling / correlated-judge dedup (`281/281` tests, `AWE=0.0`; `R20-001` verified offline with `0` downloads & `0` biometric clones; Stage 2 `blocked_dependency: no_local_video_model_found`).
- **2026-12-22 (`v0.4.4`)**: Added autonomous **Design-Then-Lock Synthetic Voice & Scene Audio Designer** (`CharacterVoiceBible`, `SceneAudioBlueprint`, `voice_designer.py`, adaptive BPM/key 4-bed synthesis, two-stage `Qwen3-TTS-VoiceDesign` K=3 audition -> `Base` locked synthesis, `0` biometric clones; `R19-001` verified live in-process `Qwen3.5-9B-Q4_K_M.gguf` + **`naturalness=96.24/100`**, `speaker_f0_cv=0.0566`, `stiff=[]`, `4,162.92 MiB`, `0` network calls); added `NativeDiffusersKeyframeExecutor` (Stage 1 opt-in in-process `diffusers`), resolution-relative optical zoom threshold (`3.2 px` @ `1600px`), and synced `ROADMAP.md` (`233/233` tests).
- **2026-12-22 (`v0.4.3`)**: Closed all 5 `@John6666` audit items from `discuss.huggingface.co t/194294` (`wan_graph.py` 5B 48ch vs A14B 16ch preset split, `Fraction` `plan_cuts`, CPU-testable `ltx_graph.py` `8n+1` adapter, `style_lora_recipe.py` blank vs limited-palette advisory split, `native_vram_stage.py` peak-op/pre-cleanup RAM telemetry + `intermediate_canvas`); added `step_cache.py` (inspired by `@bennylabs`, `t/192801`), zero-daemon `native_depth_parallax.py` (cached `Depth-Anything-V2-Small` + `BiRefNet-Lite`), `CameraOpticsSpec` Dolly-vs-Zoom critic (`audit_camera_optics_parallax`), `BeatGridSpec` / `plan_bpm_cuts` / `estimate_wav_bpm_pure_numpy`, `compile_reference_sheet_guard`, and `compile_op_blueprint_timeline` (`212/212` tests; `R18-001` verified `0` network calls, `12.0 eff_dps`, `DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE` caught).
- **2026-12-22 (`v0.4.2`)**: Fixed all 10 HF Hub `resolve/main/docs/images/*.webp` URLs (+ root-path regression test); added Protocol-based atomic stage executors (`StageExecutionReport`, `NativeVoiceSynthesisExecutor`, `NativeVideoFinishExecutor`, `ctransformers` support, `R17-001` `partial_executed` Stage-3 RTX 5060 proof with `0` daemons); moved `DefectTrace` to `L0 contracts.py` (removed `critic -> harness` upward import); fused `DepthPlaneParallaxSpec`, pure-NumPy WCAG `4.5:1` overlay contrast audit, `eval_flywheel` clustering + Cohen's kappa, and `plan_motion_density_budget` (`162/162` tests). Redrew the five docs diagrams in one gallery-light palette with `v0.4.2` metrics and aligned the walkthrough with the 4-cut rooftop short.
- **2026-12-22 (`v0.4.1`)**: Rewrote all 4 READMEs, `HF_README.md`, and `ARCHITECTURE.md` with honest maturity boundaries; wired `NativeFilmEngine` into `AnytimeDirector` (`render_status="plan_only"` honesty), active prompt dialects + `generation_units` into `DirectorIR`, `audit_chinese_spoken_craft` into `story_critic.py`, Wave D adversarial fuzzing (`9/9` exploits) into `run_critic_fuzz_gate()`, DE/JA archetype & title fixes in `story_room.py`, fail-closed blocklist parsing in `flywheel_exporter.py`, and `allow_nan=False` hardening.
- **2026-12-22 (`v0.4.0`)**: Zero-daemon native runtime skeleton (Wave C1), 5-layer open-skill craft fusion (Wave D0-D2), `R16-001` RTX 5060 proof (`0` daemon calls, `spandrel` 4K `3.642x`, 4-bed + `-72.0 dB` *Ma* pocket), and Wave D3.1 elimination of non-rain leaks (`48->0` weather, `54->0` soundscape).
- **2026-12-21 (`v0.3.0`)**: Atomic typed contracts (`TemporalGrid`, `MasterClock`, `StyleContract`), autonomous `StoryRoom`/`ShotDirector`/`G6`, MIT `motion-prompt` lexicon (`168` terms), `WorldMem` prop guard, `VIDEO.md` probe, and `R12-001` `PrefixStream 39f` + RMS ceiling fixes.
- **2026-12-21 (`v0.2.0`)**: Pluggable `BackendRegistry`, `wan22_apache` (`4n+1`), pure-NumPy `compositor_fx`, `style_lora_recipe`, multilingual `EN/ZH/DE/JA` parsing, and split-conformal calibrator.
- **2026-12-21 (`v0.1.1`)**: Original CC0 4-cut golden-hour anime showcase (`7.75s`, `Real-CUGAN 4K`) and the first high-DPI diagram plates (redrawn in `v0.4.2`).
- **2026-12-20 (`v0.1.0`)**: Initial clean-room `Apache-2.0` release (`60/60` standalone tests, `AWE = 0.0`).

---

## Citation

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Wish-to-Video local director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {1.0.0rc2},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

---

## License & Upstream Notice

- **Code, configs, schemas, tests**: `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Preview stills & docs diagrams**: original CC0 plates generated for `open-koma`. Zero model weights or non-redistributed upstream showcase clips are bundled.
- **External weights** (`MiniMax-H3` & Turbo LoRAs under the **`MiniMax-H3 Community License`**, NOT Apache-2.0; optional `SeedVR2-3B`, `Qwen3-TTS-VoiceDesign`, and `CosyVoice3` under `Apache-2.0`; `Real-CUGAN` and `TAEH3` under `MIT`): fetch directly from upstream. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
