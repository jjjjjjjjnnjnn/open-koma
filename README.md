# open-koma

[English](README.md) | [Deutsch](README.de.md) | [中文](README.zh-CN.md) | [日本語](README.ja.md)

**Your GPU, your director.**
An Apache-2.0, zero-gacha local video director harness: turn one sentence into structured anime shots on 8 GB GPUs without closed-API paywalls.

![open-koma 12s keynote preview](promo_video/dist/open_koma_readme_teaser_12s.gif)

[![open-koma keynote cover](promo_video/dist/cover_16x9.png)](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)

Full 60 fps EN/ZH `16:9` (`1920x1080`, 50s) and `9:16` (`1080x1920`, 42s) keynote MP4s ship as release assets on [GitHub Releases v0.1.0](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0).

- **License**: `Apache-2.0` for all code, configs, schemas, and tests in this repo. **Zero model weights are bundled.** External models (`MiniMax-H3`, `SeedVR2`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3`, `Real-CUGAN`, `TAEH3`) are fetched directly by users under each upstream license (see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)).
- **Status**: `v0.1.0` alpha. Offline CPU tests (`60/60` standalone; `349/349` upstream studio suite), adversarial critic fuzz (`AWE = 0.0`), and live RTX 5060 Laptop 8 GB Wave 6/6B benchmarks are verified locally.
- **Links**: [GitHub](https://github.com/jjjjjjjjnnjnn/open-koma) | [Hugging Face](https://huggingface.co/JiajunRong/open-koma)

---

## Why open-koma Exists

Closed video APIs charge per roll while returning uneditable black-box clips. Blind rerolling burns credits and leaves no deterministic path to fix one flipped hairclip, a frozen listener, a stiff baritone TTS reference, or a blown-out white border.

`open-koma` separates **directing** from **pixel sampling**:

1. **Wish-Brain (`koma_h3/wish_brain/`)**: parses a natural-language brief into `17k+5` frame-aligned narrative blocks, generates `K=5` distinct treatments, scores out visual/narrative clichés, and compiles six-section prompts with `1.3-2.2s` `<|cutoff|>` sub-shots and reaction relays.
2. **Voice-First Casting & ADR (`koma_h3/audio_acting/`)**: scores audition takes against acoustic register and upper-air targets (`voice_caster.py`), blocks out-of-band TTS references before they poison `<Audio 1>` (`acting_router.py`), extracts quiet-masked ambience beds (`25ms` RMS gate) so echo tails do not leak, and runs a split-stem condenser ADR chain with sidechain ducking and `-1.0 dBFS` true-peak limiting (`scene_acoustic_mixer.py`).
3. **Harness (`koma_h3/harness/`)**: tracks candidates in a canonical-hash Pareto DAG, gates early aborts with split-conformal calibration plus a Clopper-Pearson audited stopping state machine (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`), stores counterfactually verified primitives in a CRC32 mmap Engram vault, and routes failures to targeted repair actions (blind reroll disabled).
4. **Critic & Fuzzer (`koma_h3/critic/`)**: enforces 5 hard gates (visual integrity, lighting continuity, cadence `eff_dps`, audio prosody / true-peak `-1.0 dBFS`, taste/intent) and ships an adversarial fuzz suite (`AWE == 0.0`, `false_rejects == 0`).
5. **Runtime & 4K Upscale (`koma_h3/runtime/`)**: builds ComfyUI API graphs for `UnetLoaderGGUFDynamicVRAM`, three-stage memory offload (`encode_and_free` -> `sample_and_free` -> `decode_av`), Frame-0 `AddGuide` lighting/audio lock, and dual-tier 4K upscaling (`Real-CUGAN 2x` MIT verified for 8 GB, `SeedVR2-3B INT8` Apache-2.0 for 16–24 GB+).

---

## Architecture

```mermaid
flowchart LR
    W["One-line Wish (CLI)"] --> WB["Wish-Brain: K=5 Divergent + Anti-Cliché"]
    WB --> IR["Director IR (17k+5 blocks, 1.3-2.2s sub-shots)"]
    IR --> VC["Voice-First Caster + ADR Mixer (-1.0 dBFS)"]
    IR --> RT["ComfyUI Runtime Graph (3-Stage Offload)"]
    VC --> RT
    RT --> CP["Conformal Pruner + Audited Stopping Gate"]
    CP --> CG["5-Axis Critic Gates (AWE = 0.0)"]
    CG -->|"defect_code"| SR["Surgical Repair Router (no blind reroll)"]
    SR --> RT
    CG -->|"pass"| UP["Dual-Tier 4K (Real-CUGAN 8 GB / SeedVR2 16-24 GB+)"]
    UP --> OUT["Verified Hero Package + MP4 (-1.0 dBFS)"]
```

---

## Hardware Matrix (`config/h3_profiles.json` v1.1)

| Profile | GPU / Memory | Default DiT Loader | Draft / Hero / Export | Offload Strategy | Default Upscaler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** (default) | RTX 5060 8 GB Laptop (`sm_120`), 31.64 GiB RAM | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3-stage offload (`encode_and_free`, `sample_and_free`, `decode_av`), `fast_disk=False` | `real_cugan` verified on 8 GB (`auto` falls back safely) |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090 (`sm_89`), 24 GB VRAM, 48 GiB RAM | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3-stage offload (`FP8` DiT preferred) | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+ workstation (`sm_90`/`sm_120`), 96 GiB RAM | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | Resident pipeline | `seedvr2` |

---

## Verified Benchmarks (RTX 5060 Laptop 8 GB / 32 GB Windows RAM)

All live runs used `fast_disk=False` and ended cleanly with `LISTEN_8188=0`. Host RAM peaked at **`31.7–32.3 GiB`** on this 32 GB laptop, which is an honest ceiling worth knowing before running heavy background apps.

| Benchmark | Verified Result | Notes |
| :--- | :--- | :--- |
| Standalone `open-koma` CPU tests | **60/60 PASS** (`CUDA_VISIBLE_DEVICES=-1`, 0 top-level `torch`) | Upstream studio full suite: `349/349` PASS |
| Critic adversarial fuzz | **`AWE = 0.0`**, `0` false rejects (`25/25` exploits, `6/6` benign) | `koma_h3.critic.verifier_fuzzer.run_critic_fuzz_gate()` |
| Manifest schema `1.2` (`10` models, `35.7458 GiB`) | Headers & SHA-256 specs verified (`0` bytes bundled here) | `config/h3_model_manifest.json` |
| Flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, `8-step` Turbo) | **`463.78s` prompt / `491.64s` total**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB` | `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0` |
| Joint-AV baseline `arm_b_native_youth_voice` (`1024x576x124f`) | `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB` | `peak=-1.411 dBFS`, `clip=0.0` |
| Voice-First Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0) | `63s` batch of 5 positive-phrased takes; winner **`85.03 / 129.3 Hz`** | `air 2.78%`, `tts_risk=0.0`; rejected baritone & pitch-up flips |
| **`Real-CUGAN 4K`** (`3840x2160 @ 24fps`, `124f`, 8 GB winner) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` output | `peak=-1.461 dBFS`, `clip=0.0` |
| `SeedVR2-3B INT8` 4K (`17f` chunk on 8 GB) | `VRAM 7,837 MiB`, `>420s` per `17f` chunk (exceeds 8 GB budget) | Recommended for **`16–24 GB+` GPUs** |
| Real-anime cadence (`on-2s` resample) | **`16.26 -> 12.0 eff_dps`** (`unique_drawings: 84 -> 62`) | `on_2s_pct: 100.0%`, inside reference anime band |

### What Failed (Falsified Approaches Kept Honest)

| Tested Idea | Observed Failure | Action Taken |
| :--- | :--- | :--- |
| `--fast-disk` offload on Windows NVMe + 32 GB RAM | `148.2s/it` (`3.7x` slower), did not cut host RAM (`32,227.1 MiB`) | Locked `fast_disk=False` |
| `12-step` base model at `CFG=1.0` (`arm_c_f0guide_12step`) | Audio collapsed to near-silence / unintelligible (`rms=-39.772 dBFS`) | Kept Turbo `8-step` for joint AV |
| Stiff `93.5 Hz` narrator TTS clip inside `<Audio 1>` | Poisoned character age register across downstream generation | Added anti-stiff-TTS guard + Voice-First casting |
| Negation / Hz literals / jargon inside VoiceDesign prompts | Pushed male youth takes into pitch-up flips (`210.6–403.0 Hz`) | Switched to positive natural-voice phrasing |
| Unfamiliar art styles zero-shot (`BV1TsUHzjE4g`) | Base prompt drifts off-style without style adaptation | Marked `unseen_style_requires_few_shot_lora: true` |

---

## Quickstart

### 1. Offline CPU Mode (5 minutes, zero GPU, zero weights)

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Run full offline test suite with CUDA disabled
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v

# Run clean-room hygiene + AWE == 0.0 audit
python -X utf8 -B scripts/oss_preflight_audit.py

# Compile one deterministic wish into a verified Director IR hero package
open-koma \
  --wish "Create a 40s cel-shaded rain station mystery short with zero AI slop" \
  --resolution 4k \
  --upscaler auto \
  --blocks 1 \
  --steps 8 \
  --dry-run \
  --json
```

`koma-wish` works as an alias for `open-koma`. Dry-run ComfyUI graph validation without weights:

```bash
python -X utf8 -B scripts/bench_h3_roofline.py --dry-run
```

### 2. Fetching Optional External Weights (User-Initiated, Local GPU)

Review [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) first, especially the **MiniMax-H3 Community License** terms and regional restrictions.

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models

# Optional Apache-2.0 SeedVR2-3B INT8 ConvRot + EMA VAE (~3.69 GiB; recommended for 16-24 GB+ GPUs)
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"

# Verify existing local model headers & SHA-256 checksums without downloading
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## Honest Limitations

- **Unseen-style LoRA gap (`BV1TsUHzjE4g` forensics)**: Zero-shot base prompts hold consistent geometry on mainstream cel-shaded anime aesthetics, but drift on unfamiliar stylized art without a small few-shot style LoRA (`v0.1.0` does not automate LoRA training yet).
- **8 GB laptop ceiling**: `Real-CUGAN 4K` is fast enough on 8 GB VRAM (`618.89s`, `3,502 MiB`), whereas `SeedVR2-3B INT8` exceeded practical 8 GB laptop budgets (`>420s` per `17f` chunk, `7,837 MiB`). System RAM during Ref2VA reaches `31.7–32.3 GiB`; close heavy apps and call `/free` between stages.
- **License boundary on MiniMax-H3 weights**: `open-koma` code is `Apache-2.0`. External `MiniMax-H3` weights (and LightX2V Turbo LoRAs) use the **MiniMax-H3 Community License**, not Apache-2.0.
- **No bundled media or weights**: `scripts/bench_h3_roofline.py --dry-run` validates graph topology without `demo_assets/`, reporting `anchors_present: false`. Live GPU runs require your own character/world reference PNGs and WAVs.
- **Limited-animation pacing target**: Cadence gates target `on-2s`/`on-3s` anime rhythm (`eff_dps` `10.9-13.4`, numeric priors only under `ideas_only_do_not_copy`), not 60 fps interpolated live-action motion.

---

## Contributing & Security

- Setup without a GPU, extension guides, and Good First Issues: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Code of conduct: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md)
- Vulnerability reporting: [`SECURITY.md`](SECURITY.md)
- Roadmap: [`ROADMAP.md`](ROADMAP.md)
- Notice & third-party licenses: [`NOTICE`](NOTICE), [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
