# Awesome Lists, ComfyUI Registry & Ecosystem Synergy Pack (`v0.4.2`)

Check each target repo's `CONTRIBUTING.md`, existing PRs, and sorting rules before opening a PR. All metrics below come from verified RTX 5060 Laptop 8 GB runs (`R12`/`R14`/`R15`/`R16`/`R17`, `fast_disk=False`).

---

## 1. `jalberty2018/awesome-comfyui`
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Apache-2.0 Wish-to-Video local director harness for 8 GB GPUs: Protocol stage executors, `UnetLoaderGGUFDynamicVRAM` / `SeedVR2` / `Real-CUGAN 4K` workflow builders, `19` surgical repair routes, and zero-`torch` critics (`AWE = 0.0`, zero weights bundled).
```
**PR body**: Adds `open-koma v0.4.2` (`Apache-2.0`, zero weights; Release: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2; demo: https://huggingface.co/spaces/JiajunRong/open-koma-demo). `162/162` offline CPU tests (`349/349` upstream studio), `AWE = 0.0` (`25/25` G1-G5 + `9/9` Wave D), `R17-001` zero-daemon Stage 3 proof (`Qwen3-TTS` `4,095.58 MiB` + `spandrel` 4K `12f` `2,010.91 MiB`, `2.446x` vs bicubic 4K), `stage_2_av_diffusion` honestly marked `plan_only` in `native` mode (ComfyUI `external_legacy` renders DiT).

---

## 2. `ComfyUI-Workflow/awesome-comfyui`
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Local Wish-to-Video director harness outputting validated ComfyUI API graphs for 8 GB VRAM (`UnetLoaderGGUFDynamicVRAM`, 3-stage offload, `PrefixStream 39f`, `SeedVR2-3B INT8` / `Real-CUGAN 2x` 4K). Code: Apache-2.0.
```

---

## 3. `AlonzoLeeeooo/awesome-video-generation`
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) (`Apache-2.0`, code only) - Wish-to-Video director harness separating 5-step story/camera planning (`DepthPlaneParallaxSpec`, 4 prompt dialects, `AWE = 0.0` critics, `eval_flywheel` Cohen's kappa) from pixel sampling on 8 GB GPUs.
```

---

## 4. `candytools-ai/awesome-ai-video`
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Open-source (`Apache-2.0`) local Wish-to-Video director harness built to avoid closed-API per-reroll fees on 8 GB consumer GPUs. External model weights remain under their upstream licenses.
```

---

## 5. Upstream Ecosystem Synergy Notes (Issue / Discussion Only With Concrete Data)
- **`ModelTC/lightx2v`**: share `8step_v1.1` RTX 5060 `sm_120` traces (`--fast-disk` `148.2s/it` regression, `12-step CFG=1.0` `-39.772 dBFS` audio collapse, `R15-001` `eff_dps=5.51`).
- **`ByteDance-Seed/SeedVR` / `comfyorg/comfyui_seedvr2`**: note `cmeka/SeedVR2-GGUF` `IMG_ARCH_LIST` mismatch vs native `Comfy-Org/SeedVR2` (`7,837 MiB`, `>420s/17f` on 8 GB -> routed to `16-24 GB+`).
- **`QwenLM/Qwen3-TTS`**: note `AutoProcessor.from_pretrained(..., fix_mistral_regex=True)` pings HF Hub under `HF_HUB_OFFLINE=1` unless resolved via `snapshot_download(..., local_files_only=True)` first.
