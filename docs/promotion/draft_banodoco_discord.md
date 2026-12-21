# Draft: Banodoco Discord (`discord.gg/8Wx9dFu5tP`)

> **Policy**: Human-written, zero hype. Drop the raw workflow + memory numbers + what still breaks. Post in the appropriate ComfyUI / open-video workflow channel.

## Draft Message

Hey folks — sharing a reproducible local 8 GB VRAM setup (`open-koma` v0.1.1, Apache-2.0, code only, zero weights bundled): https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1 (architecture diagram: `docs/images/method.webp`, 1:1 4K loupe: `docs/images/step04-4k-loupe.webp`, live demo preview: `docs/images/hero-live-demo.webp`).

What's actually useful for ComfyUI folks here:
- Switched the default `MiniMax-H3` Ref2VA Q4_K GGUF loader to **`UnetLoaderGGUFDynamicVRAM`** with 3-stage offload (`encode_and_free` -> `sample_and_free` -> `decode_av`), `taeh3.safetensors` under `vae_approx/`, and `-1.0 dBFS` audio true-peak limiting.
- Wired native `comfy_extras/nodes_seedvr.py` (`SeedVR2Preprocess` -> `VAEEncode` -> `SeedVR2TemporalChunk` `4n+1` -> `SeedVR2Conditioning` -> `KSampler 1-step euler/simple` -> `SeedVR2TemporalMerge` -> `VAEDecodeTiled` -> `SeedVR2PostProcessing`) for **`SeedVR2-3B INT8 ConvRot`** (`Apache-2.0`, `3.2208 GiB` + `0.4669 GiB` EMA VAE). We rejected `cmeka/SeedVR2-GGUF` because `ComfyUI-GGUF/loader.py`'s `IMG_ARCH_LIST` doesn't recognize `seedvr`/NaDiT.
- Added an offline CPU critic fuzz suite (`CUDA_VISIBLE_DEVICES=-1`) keeping `AWE = 0.0` (`25/25` synthetic exploits caught, `6/6` benign passed) plus atomic `1.3-2.2s` `<|cutoff|>` sub-shot prompting so secondary characters stop freezing.

RTX 5060 8 GB Laptop (`sm_120`, 32 GB Windows RAM, `fast_disk=False`) verified numbers:
- Flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + Voice-First ADR): `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0`. (Joint-AV baseline `arm_b_native_youth_voice`: `497.58s` prompt / `534.16s` total, `VRAM 7,540 MiB`, `peak=-1.411 dBFS`.)
- Voice-First Auto-Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, Apache-2.0): `63s` batch of 5 positive-phrased takes; winner `85.03 / 129.3 Hz` (`air 2.78%`, `tts_risk=0.0`). Negation/jargon/Hz literals caused pitch-up flips (`210.6-403.0 Hz`), and a stiff `93.5 Hz` narrator ref poisoned downstream age register.
- `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`, 8 GB winner): `618.89s`, `VRAM 3,502 MiB`, `14.63 MiB` output, `peak=-1.461 dBFS`, `clip=0.0`. `SeedVR2-3B INT8` (`17f` chunk on 8 GB) hit `VRAM 7,837 MiB` and `>420s`, so `SeedVR2` is recommended for `16-24 GB+` GPUs.
- Cadence (`on-2s` resample): `16.26 -> 12.0 eff_dps`, `unique_drawings: 84 -> 62`, `on_2s_pct: 100.0%`.
- Failed configs worth skipping: `--fast-disk` (`148.2s/it`, `3.7x` slower, `RAM 32,227.1 MiB`) and `12-step` base `CFG=1.0` (`rms=-39.772 dBFS` near-silence).

Honest caveats:
- Still needs a small few-shot style LoRA for unfamiliar art styles (`BV1TsUHzjE4g` test showed zero-shot base drifts off-style).
- Host RAM gets close to 32 GB during big Ref2VA sequences; `/free` between H3 and SeedVR2 matters.
- Code is Apache-2.0; external MiniMax-H3 weights stay under the MiniMax-H3 Community License (fetched from upstream).

Offline graph validator (no weights needed):
`python -X utf8 -B scripts/bench_h3_roofline.py --dry-run`

Happy to compare VRAM/RAM traces if anyone tests it on 12 GB or 24 GB cards.
