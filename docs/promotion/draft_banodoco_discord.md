# Draft: Banodoco Discord (`discord.gg/8Wx9dFu5tP`)

> **Policy**: Human-written, zero hype. Drop reproducible workflow + VRAM/RAM traces + honest limits.

## Draft Message

Hey folks — sharing `open-koma v0.4.2` (`Apache-2.0`, code only, zero weights): https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2 (static explorer: https://huggingface.co/spaces/JiajunRong/open-koma-demo).

What's useful for local ComfyUI / open-video builders:
- `UnetLoaderGGUFDynamicVRAM` 3-stage offload + `taeh3.safetensors` under `vae_approx/` + `-2.5 dBFS` pre-AAC headroom (`-2.0 dBTP` post-AAC ceiling).
- Native `comfy_extras/nodes_seedvr.py` workflow builders (`SeedVR2-3B INT8` `3.2208 GiB`, `Apache-2.0`) — skipped `cmeka/SeedVR2-GGUF` because `IMG_ARCH_LIST` lacks `seedvr`/NaDiT.
- New `v0.4.2` Protocol stage executors running Stage 3 with zero HTTP daemons (`R17-001`, `urlopen=0`, `socket=0`, `LISTEN_8188=0`): `Qwen3-TTS-1.7B-VoiceDesign` (`4` lines, RMS `4.681 -> 0.0 dB`, immutable 4-bed + *Ma* pocket, `-2.5578 dBTP`, `4,095.58 MiB`) + `spandrel` `2xHFA2kReal-CUGAN` (`12f` 4K `58.432s`, `2,010.91 MiB`, `2.446x` vs bicubic 4K).
- Offline CPU critic suite (`162/162` pass, zero `torch`): `25/25` G1-G5 + `9/9` Wave D exploits (`AWE = 0.0`), pure-NumPy WCAG `4.5:1` contrast check, and `eval_flywheel` Cohen's kappa calibration.

Skipped dead ends: `--fast-disk` (`148.2s/it`, `3.7x` slower), `12-step CFG=1.0` (`-39.772 dBFS`), `CosyVoice3` (`torch==2.3.1+cu121` pin vs `sm_120`).

Honest limits: `stage_2_av_diffusion` is still `plan_only` in `native` mode (ComfyUI `external_legacy` renders DiT until `v0.5`), `R15-001` hit `eff_dps=5.51`, unseen art styles need a few-shot style LoRA, and external `MiniMax-H3` weights stay under their own Community License.

Happy to compare 12/16/24 GB VRAM/RAM traces.
