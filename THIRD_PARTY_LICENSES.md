# Third-Party Licenses & Weight Non-Redistribution Notice

This repository contains **zero model weights, checkpoints, datasets, or media binaries**. Code and configuration schemas authored inside `open-koma` are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)).

When running live GPU inference outside the offline CPU test suite, users fetch external weights directly from upstream repositories. Each external component remains governed by its own upstream license.

## 1. Repository Code vs. External Components

| Component | Upstream Repo | License | Bundled Here? | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`open-koma` source, configs, tests, docs** | this repository | `Apache-2.0` | Yes | Clean-room standalone harness, zero weights |
| **SeedVR2-3B INT8 ConvRot + EMA VAE** (optional 4K-Ultra upscaler) | `Comfy-Org/SeedVR2` | `Apache-2.0` | No | Fetched by user via `scripts/download_h3_models.py --seedvr2-only` |
| **CosyVoice3** (optional expressive TTS router target) | upstream CosyVoice3 | `Apache-2.0` | No | Optional external TTS backend; not imported at runtime |
| **TAEH3 preview VAE** | `madebyollin/taehv` | `MIT` | No | Optional 21.66 MiB latent preview decoder |
| **Real-CUGAN 2x** (`2xHFA2kReal-CUGAN.safetensors`, optional 4K-Fast) | upstream Real-CUGAN | `MIT` | No | Pre-installed by user in ComfyUI `upscale_models/` |
| **MiniMax-H3 DiT / Text Encoder / Video & Audio VAE / Turbo LoRAs** | `MiniMaxAI/MiniMax-H3`, `Comfy-Org/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`, `lightx2v/Minimax-h3-Turbo` | **`MiniMax-H3 Community License`** | No | **NOT Apache-2.0.** Subject to upstream license, territorial, acceptable-use, and redistribution terms |
| **IndexTTS-2 / Seed-VC** (optional acting router targets only) | upstream repos | upstream licenses (check before use) | No | Referenced by string label in `acting_router.py` only; zero code or weights included |

## 2. MiniMax-H3 Community License Disclaimer

`MiniMax-H3` and its derived quantizations / Turbo LoRAs are distributed under the **MiniMax-H3 Community License**, **not** Apache-2.0.

- `open-koma` does not host, mirror, re-license, or redistribute any MiniMax-H3 weights.
- Before downloading or running MiniMax-H3 weights, review the exact upstream license text in `MiniMaxAI/MiniMax-H3`, `Comfy-Org/MiniMax-H3`, `unsloth/MiniMax-H3-GGUF`, and `lightx2v/Minimax-h3-Turbo` for commercial, attribution, safety, and **regional availability / jurisdiction restrictions**.
- Switching to a different open-weight video backend only requires implementing a workflow builder adapter that honors the `AnytimeDirector` `renderer_fn` interface; `open-koma` itself imposes no dependency on MiniMax-H3.

## 3. Forensic Cadence Targets (`ideas_only_do_not_copy`)

Numeric summary statistics in `config/taste_cliche_rules.json` and `koma_h3/wish_brain/anime_acting_grammar.py` (for example median shot length, effective drawings-per-second, hold percentage, and dynamic range dB) are descriptive statistical priors used for rhythm gating. No frames, audio, scripts, or copyrighted assets from referenced videos are included in this repository, nor used for training.

## 4. Transitive Runtime Dependencies (Optional)

- Core offline CPU suite: `Python >= 3.10`, `numpy` (BSD-3-Clause).
- Optional media helpers: `opencv-python-headless` (Apache-2.0 / MIT depending on wheel build), `Pillow` (HPND / MIT-CMU), system `ffmpeg` (LGPL/GPL depending on your local binary build; invoked strictly as an external subprocess).
- Optional live GPU execution: your local `ComfyUI` installation and `torch` environment.
