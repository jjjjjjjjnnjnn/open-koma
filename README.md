<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Your GPU, your director.</strong><br/>
  An Apache-2.0, zero-gacha local video director harness: turn one sentence into structured anime shots on 8 GB GPUs without closed-API paywalls.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4-cut golden-hour anime showcase (1280x720 @ 12fps on-2s, supersampled from Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-a65d37?style=flat-square" alt="Release v0.1.1"/></a>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#-quickstart"><img src="https://img.shields.io/badge/CPU%20tests-60%2F60%20PASS-567846?style=flat-square" alt="CPU tests: 60/60 PASS"/></a>
  <a href="#verified-benchmarks"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#-updates">Updates</a> ·
  <a href="#-pipeline">Pipeline</a> ·
  <a href="#-quickstart">Quickstart</a> ·
  <a href="#-outputs">Outputs</a> ·
  <a href="#verified-benchmarks">Benchmarks</a> ·
  <a href="#honest-falsifications--limits">Limits</a> ·
  <a href="#-citation">Citation</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 🔥 Updates

- **2026-12-21 (`v0.1.1`)**: Replaced all placeholder frames with an original CC0 **4-cut golden-hour Japanese anime showcase** (`7.75s`, `93` unique `on-2s` drawings @ `12.0 eff_dps`, Dual-DiT + `Qwen-Image-Edit` lock + `MiniMax-H3` + `Real-CUGAN 4K 3840x2160` + `Satsuei` polish; `1280x720` animated hero + full `4K`/`1080p` MP4s on Releases), rebuilt **v3.1 hybrid Obsidian & Antique-Gold** 60 fps promo videos (7-act functional structure + `BV1dwad6cEH8`-style monograph hairlines + original `113 BPM` score with `--custom-bgm`), updated Layer-2 badge to `60/60`, and upgraded all 10 `docs/images/*.webp` diagrams to high-DPI obsidian-gold plates.
- **2026-12-20 (`v0.1.0`)**: Initial clean-room Apache-2.0 release (`open-koma` code only, zero weights), verified offline CPU suite (`60/60` standalone; `349/349` upstream studio suite), adversarial critic fuzz (`AWE = 0.0`), and Wave 6/6B live RTX 5060 Laptop 8 GB benchmarks.

---

**One wish. One graph. Your hardware.**
Closed video APIs charge per blind reroll and return uneditable clips where one flipped hairclip, frozen listener, or clipped dialogue line ruins the take. `open-koma` splits directing, voice casting, auditing, and surgical repair from pixel sampling so an 8 GB laptop builds structured cel-shaded anime shots locally without burning API credits.

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/></a>
</p>

---

## 🧭 Pipeline

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma end-to-end architecture diagram" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Plan 6 shots</strong><br/>
      Wish-Brain expands one sentence into <code>17k+5</code> frame-aligned blocks, <code>K=5</code> divergent treatments, anti-cliché scoring, and <code>1.3-2.2s</code> <code>&lt;|cutoff|&gt;</code> sub-shots with listener reaction beats.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Spot &amp; repair</strong><br/>
      Pure-NumPy 5-axis critics catch exposure jumps, CA fringes, white-border blowouts, and frozen actors (<code>25/25</code> synthetic exploits, <code>AWE = 0.0</code>) and route each defect code to surgical repair instead of blind rerolling.<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First ADR</strong><br/>
      Audition scoring locks male-youth takes into <code>110-185 Hz</code> (winner <code>129.3 Hz</code>, score <code>85.03</code>, <code>2.78%</code> air), blocks stiff <code>93.5 Hz</code> narrator refs, extracts a <code>25ms</code> RMS-masked rain bed, and ducks ambience <code>-4.5 dB</code> under <code>-1.0 dBFS</code> peak limiting.<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K &amp; on-2s</strong><br/>
      Streaming <code>Real-CUGAN 4K</code> (<code>MIT</code>) lifts <code>1024x576</code> to crisp <code>3840x2160</code> in <code>618.89s</code> at <code>3,502 MiB</code> VRAM on 8 GB GPUs (<code>SeedVR2-3B INT8</code> targets <code>16-24 GB+</code>). Cadence resampling locks <code>on-2s</code> at <code>12.0 eff_dps</code>.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/></a>
    </td>
  </tr>
</table>

<p align="center">
  Top hero preview (<code>1280x720 @ 12fps on-2s</code>, 4 cuts) is supersampled from the full <code>Real-CUGAN 4K</code> (<code>3840x2160</code>) anime showcase (<code>open_koma_anime_showcase_4k.mp4</code> &amp; <code>1080p</code>), shipping alongside the <code>v3.1</code> Obsidian &amp; Antique-Gold 60 fps promo MP4s on <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">GitHub Releases v0.1.1</a>.
</p>

---

## ⚡ Quickstart

### 5-minute offline CPU mode (zero GPU, zero weights)

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Run standalone tests with CUDA disabled (zero top-level torch)
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v

# Run clean-room hygiene, curated binary budget, and AWE == 0.0 audit
python -X utf8 -B scripts/oss_preflight_audit.py

# Compile one wish into a deterministic Director IR hero package
open-koma \
  --wish "Create a 40s cel-shaded rain station mystery short with zero AI slop" \
  --resolution 4k \
  --upscaler auto \
  --blocks 1 \
  --steps 8 \
  --dry-run \
  --json
```

`koma-wish` works as an alias for `open-koma`. Validate ComfyUI graph topology without weights:

```bash
python -X utf8 -B scripts/bench_h3_roofline.py --dry-run
```

### Local GPU weight setup (user-initiated)

Review [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) first, especially the **MiniMax-H3 Community License** terms and regional restrictions.

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models

# Optional Apache-2.0 SeedVR2-3B INT8 ConvRot + EMA VAE (~3.69 GiB; 16-24 GB+ GPUs)
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"

# Verify local model headers and SHA-256 specs without downloading
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 📦 Outputs

```text
open-koma_run/
├── hero_package.json          # Director IR, 17k+5 block plan, K=5 treatments, anti-cliché scores
├── workflow_api.json          # UnetLoaderGGUFDynamicVRAM ComfyUI graph (3-stage offload)
├── critic_report.json         # 5-axis hard gates, conformal state, AWE fuzz provenance
├── voice_cast_audit.json      # F0 band / 4-10 kHz air / stiff-TTS rejection log
├── audio_adr_master.wav       # Split-stem condenser ADR + -4.5 dB rain duck (-1.0 dBFS ceiling)
├── shots_1024x576/            # Per-shot clips & Frame-0 AddGuide lighting anchors
└── final_4k_on2s.mp4          # Real-CUGAN 4K (3840x2160) + on-2s cadence (12.0 eff_dps)
```

---

## Verified Benchmarks

Measured locally on **RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM** (`fast_disk=False`, ending with `LISTEN_8188=0`). Host RAM peaked at **`31.7-32.3 GiB`** on this 32 GB laptop.

| Benchmark | Verified Result | Notes |
| :--- | :--- | :--- |
| Standalone `open-koma` CPU tests | **60/60 PASS** (`CUDA_VISIBLE_DEVICES=-1`, 0 top-level `torch`) | Upstream studio full suite: `349/349` PASS |
| Critic adversarial fuzz | **`AWE = 0.0`**, `0` false rejects (`25/25` exploits, `6/6` benign) | `koma_h3.critic.run_critic_fuzz_gate()` |
| Manifest schema `1.2` (`10` models, `35.7458 GiB`) | Headers & SHA-256 specs verified (`0` bytes bundled here) | `config/h3_model_manifest.json` |
| Flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, `8-step`) | **`463.78s` prompt / `491.64s` total**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB` | `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0` |
| Joint-AV baseline `arm_b_native_youth_voice` (`1024x576x124f`) | `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB` | `peak=-1.411 dBFS`, `clip=0.0` |
| Voice-First Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0) | `63s` batch of 5 positive takes; winner **`85.03 / 129.3 Hz`** | `air 2.78%`, `tts_risk=0.0` |
| **`Real-CUGAN 4K`** (`3840x2160 @ 24fps`, `124f`, 8 GB winner) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` output | `peak=-1.461 dBFS`, `clip=0.0` |
| `SeedVR2-3B INT8` 4K (`17f` chunk on 8 GB) | `VRAM 7,837 MiB`, `>420s` per `17f` chunk | Recommended for **`16-24 GB+` GPUs** |
| Real-anime cadence (`on-2s` resample) | **`16.26 -> 12.0 eff_dps`** (`unique_drawings: 84 -> 62`) | `on_2s_pct: 100.0%` |

### Hardware Profiles (`config/h3_profiles.json` v1.1)

| Profile | GPU / RAM | Default DiT Loader | Draft / Hero / Export | Offload | Default Upscaler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8 GB (`sm_120`), 31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3-stage, `fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090 (`sm_89`), 24 GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3-stage (`FP8` DiT) | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+ (`sm_90`/`sm_120`), 96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | Resident | `seedvr2` |

---

## Honest Falsifications & Limits

| Tested Idea | Observed Failure | Action Taken |
| :--- | :--- | :--- |
| `--fast-disk` on Windows NVMe + 32 GB RAM | `148.2s/it` (`3.7x` slower), `RAM 32,227.1 MiB` | Locked `fast_disk=False` |
| `12-step` base model at `CFG=1.0` (`arm_c_f0guide_12step`) | Audio collapsed (`rms=-39.772 dBFS`) | Kept Turbo `8-step` for joint AV |
| Stiff `93.5 Hz` narrator TTS in `<Audio 1>` | Poisoned character age register | Added stiff-TTS guard + Voice-First casting |
| Negation / Hz literals / jargon in VoiceDesign prompts | Male youth flipped to `210.6-403.0 Hz` | Switched to positive natural phrasing |
| `SeedVR2-3B INT8` 4K on 8 GB laptop | `VRAM 7,837 MiB`, `>420s / 17f` chunk | Routed 8 GB to `Real-CUGAN`; `SeedVR2` for `16-24 GB+` |
| Unfamiliar art styles zero-shot (`BV1TsUHzjE4g`) | Base prompt drifts off-style | Marked `unseen_style_requires_few_shot_lora: true` |

Other boundaries: `v0.1.1` ships zero model weights (`bench_h3_roofline.py --dry-run` reports `anchors_present: false`), host RAM hits `31.7-32.3 GiB` during Ref2VA on 32 GB laptops (close heavy apps and call `/free` between stages), and cadence gates target `on-2s`/`on-3s` anime rhythm (`10.9-13.4 eff_dps`), not 60 fps live action.

---

## 📝 Citation

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Apache-2.0, zero-gacha local video director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {0.1.1},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

---

## License & Upstream Notice

- **Code, configs, schemas, tests**: `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Preview stills & docs images**: original CC0 twilight-station anime plates and local renders generated for `open-koma`. No `MiniMax-H3` weights or non-redistributed upstream showcase clips are bundled in this repository.
- **External models** (`MiniMax-H3` & LightX2V Turbo LoRAs under the **`MiniMax-H3 Community License`**, NOT Apache-2.0; optional `SeedVR2-3B` & `Qwen3-TTS-VoiceDesign` & `CosyVoice3` under `Apache-2.0`; `Real-CUGAN` & `TAEH3` under `MIT`): fetched directly by users from upstream. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
