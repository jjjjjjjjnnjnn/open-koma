# Draft: Hugging Face Discussions (`JiajunRong/open-koma`)

**Title**: `open-koma v0.1.1: Apache-2.0 local wish-to-video director harness for 8 GB GPUs (code only, zero weights)`

**Body**:

`open-koma` is a clean-room Apache-2.0 harness that separates directing (shot planning, anti-cliché filtering, cadence gating, and targeted repair) from pixel sampling in ComfyUI.

- GitHub: https://github.com/jjjjjjjjnnjnn/open-koma
- HF repo: https://huggingface.co/JiajunRong/open-koma

### What ships in v0.1.1
- `koma_h3/wish_brain/`: parses a single brief into `17k+5` frame-aligned narrative blocks, generates `K=5` distinct treatments, scores out clichés, and outputs six-section prompts with `1.3-2.2s` `<|cutoff|>` sub-shots and listener reaction beats.
- `koma_h3/harness/`: canonical-hash Pareto DAG, split-conformal seed pruner with Clopper-Pearson audited stopping (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`), CRC32 mmap Engram vault, and defect-mapped surgical repair router (blind reroll disabled).
- `koma_h3/critic/`: 5-axis gates + adversarial fuzz suite (`AWE = 0.0`, `0` false rejects, `25/25` exploits caught, `6/6` benign passed).
- `koma_h3/runtime/`: ComfyUI API graph builders for `UnetLoaderGGUFDynamicVRAM`, 3-stage offload, Frame-0 `AddGuide` lighting lock, and dual-tier 4K upscaling (`SeedVR2-3B INT8` Apache-2.0 or streaming tiled `Real-CUGAN 2x` MIT).
- `scripts/download_h3_models.py` + `config/h3_model_manifest.json` (schema `1.2`, `10` models, `35.7458 GiB` header/SHA-256 specs verified locally; `0` bytes redistributed here).

### License separation
- Code, schemas, tests, docs in `open-koma`: **`Apache-2.0`**.
- Optional `SeedVR2-3B` & `CosyVoice3`: `Apache-2.0` (user-fetched). `TAEH3` & `Real-CUGAN`: `MIT` (user-fetched).
- External `MiniMax-H3` weights & Turbo LoRAs: **`MiniMax-H3 Community License`** (NOT Apache-2.0). Users fetch directly from upstream and must review regional/commercial terms first.

### Verification status (RTX 5060 Laptop 8 GB / 32 GB RAM, `fast_disk=False`)
- Offline CPU tests (`CUDA_VISIBLE_DEVICES=-1`): **60/60 PASS**, zero top-level `torch` (`349/349` upstream studio suite).
- Critic fuzz gate: **`AWE = 0.0`**, `0` false rejects (`25/25` exploits, `6/6` benign).
- Flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + Voice-First ADR): **`463.78s` prompt / `491.64s` total**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0`.
- Joint-AV baseline `arm_b_native_youth_voice`: `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB`, `peak=-1.411 dBFS`.
- Voice-First casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0): `63s` batch of 5 takes; winner **`85.03 / 129.3 Hz`** (`air 2.78%`, `tts_risk=0.0`).
- `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`, 8 GB winner): **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` output, `peak=-1.461 dBFS`, `clip=0.0`.
- `SeedVR2-3B INT8` 4K (`17f` chunk on 8 GB): `VRAM 7,837 MiB`, `>420s` (recommended for `16-24 GB+` GPUs).
- Cadence (`on-2s` resample): `16.26 -> 12.0 eff_dps` (`unique_drawings: 84 -> 62`, `on_2s_pct: 100.0%`).
- Falsified configs kept out of defaults: `--fast-disk` (`148.2s/it`, `3.7x` slower, `RAM 32,227.1 MiB`) and `12-step` base `CFG=1.0` (`rms=-39.772 dBFS`).

### Honest gaps
- Unseen art styles still drift without a small few-shot style LoRA (`BV1TsUHzjE4g` forensics).
- Host RAM peaks at `31.7-32.3 GiB` during Ref2VA sequences on a 32 GB laptop; `/free` between stages and closing heavy apps are still required.
- Preview clips (`docs/images/hero-live-demo.webp`, `docs/images/method.webp`, `docs/images/step04-4k-loupe.webp`) showcase original CC0 twilight-station plates; full 60 fps EN/ZH `16:9` and `9:16` Obsidian & Antique-Gold (`113 BPM`) MP4s live on GitHub Releases `v0.1.1`.

Reproduce the offline check in under 30 seconds:
```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py
```
