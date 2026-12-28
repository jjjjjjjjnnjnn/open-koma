# Third-Party Licenses & Weight Non-Redistribution Notice

This repository contains **zero model weights, checkpoints, or datasets**. Code and configuration schemas authored inside `open-koma` are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). Curated showcase preview images are governed separately as noted in Section 6 below.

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

## 5. Compact Motion & Camera Lexicon (`config/motion_prompt_lexicon.json`)

`config/motion_prompt_lexicon.json` projects the 7 video/animation packs (`camera`, `camera2`, `photo`, `artstyle`, `motion`, `motion2`, `diagram`; 168 entries, web-only packs `ui`/`lp`/`lp2`/`lp3` excluded) from `showheyohtaki/motion-prompt` (`api/v1/catalog.json`, version `1.e0c91c6ecb`), licensed under the MIT License:

```text
MIT License

Copyright (c) 2026 Shohei Ohtaki

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Upstream acknowledgment: `showheyohtaki/motion-prompt`'s `THIRD-PARTY-NOTICES.md` credits `Seokwoooo/lucian-uxui` (`MIT License`, `Copyright (c) 2026 Seokwoooo`) for the catalog layout and CLI design pattern. No `lucian-uxui` element, style, or script is included in `open-koma`.

## 6. Demo Showcase Previews (Community Mascot Fan-Art Carveout)

The following curated preview assets depict **non-commercial open-source community mascot fan-art** rendered locally on an RTX 5060 `8 GB` GPU:

- `docs/images/gallery-05-local-zap-chain.webp`
- `docs/images/gallery-06-local-chase-rl.webp`
- `docs/images/gallery-07-local-parry-afro.webp`
- `docs/images/gallery-08-local-boop-finale.webp`
- The local cel-comedy cuts fused into `docs/images/hero-live-demo.webp` (`56` of `106` frames) and `promo_video/dist/open_koma_readme_teaser_12s.gif` (`34` of `120` frames)

Generation toolchain used locally for these preview frames (no weights bundled here):

- Opt-in `MiniMax-H3` (`MiniMax-H3 Community License` — **not** `Apache-2.0`)
- Opt-in `ACE-Step 1.5 Turbo` (upstream license; check upstream terms before use)
- `Real-CUGAN 2x` (`MIT`)

**License boundary**:

- These fan-art preview assets are **NOT re-licensed under `Apache-2.0`** and carry a non-commercial attribution caveat. Do not redistribute them as `Apache-2.0` assets or use them for commercial endorsement.
- They are **excluded from the Python wheel**: `pyproject.toml` sets `include = ["koma_h3*"]` and excludes `docs*` (and `promo_video/` is outside `koma_h3*`), so built wheels contain zero `docs/` or `promo_video/` media files.
- Original diagram plates and golden-hour showcase previews (`method.webp`, `step01..04-*.webp`, `gallery-01..04-*.webp`) remain separate from this fan-art carveout.

## 7. Isolated ComfyUI Copyleft & Community Bridge (`integrations/comfyui_copyleft_bridge/`)

Optional ComfyUI ecosystem plugins and external weights are documented strictly behind an air-gap contract in [`integrations/comfyui_copyleft_bridge/LICENSE_BOUNDARY.md`](integrations/comfyui_copyleft_bridge/LICENSE_BOUNDARY.md) and [`bridge_manifest.json`](integrations/comfyui_copyleft_bridge/bridge_manifest.json).

- **Protocol isolation**: External `GPL-3.0` (`ComfyUI`, `ComfyUI-VideoHelperSuite`, `ComfyUI-KJNodes`), `Apache-2.0` (`ComfyUI-GGUF`), `MIT` (`Practical-RIFE`), `MiniMax-H3 Community License` weights, `ACE-Step 1.5 Turbo` (upstream license — check upstream terms before use), and upstream opt-in node packs (`Smooth-Derope`, `LiteCa`, `RefMod`) are accessed exclusively over HTTP JSON (`/prompt`, `/free`, `/history`), subprocess CLI calls, or user-supplied external weights.
- **Zero re-licensing & wheel exclusion**: Nothing inside `integrations/` is re-licensed as `Apache-2.0`, imported by `koma_h3/`, or packaged in Python wheels (`pyproject.toml` sets `include = ["koma_h3*"]`).
- **Automated enforcement**: `tests/test_phase5_offline_demo_and_license_isolation.py` verifies via AST scan that zero files under `koma_h3/` import `integrations`, `comfy`, `folder_paths`, or top-level ComfyUI `nodes`.
