# Awesome Lists, ComfyUI Registry & Ecosystem Synergy Pack

Check each target repository's `CONTRIBUTING.md`, existing PRs, and alphabetical/category rules before submitting. All benchmark numbers below come from verified Wave 6/6B RTX 5060 Laptop 8 GB runs (`fast_disk=False`).

---

## 1. `jalberty2018/awesome-comfyui`
**Entry**:
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Apache-2.0 offline-testable video director harness compiling one-line briefs into `UnetLoaderGGUFDynamicVRAM` ComfyUI graphs, 3-stage 8 GB offload plans, atomic sub-shot prompts, and `SeedVR2`/`Real-CUGAN` 4K upscaling workflows (zero weights bundled).
```
**PR body**:
> Adds `open-koma` v0.1.1 (Apache-2.0 code; zero weights redistributed; visual pipeline: `docs/images/method.webp`, 1:1 4K loupe: `docs/images/step04-4k-loupe.webp`, live demo: `docs/images/hero-live-demo.webp`, Release `v0.1.1`: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1). Includes offline CPU tests (`60/60` passing, zero top-level `torch`; `349/349` upstream studio tests), critic fuzz gate (`AWE = 0.0`), and native `comfy_extras/nodes_seedvr.py` + `UnetLoaderGGUFDynamicVRAM` API workflow builders. Verified RTX 5060 8 GB Laptop (`32 GB` RAM, `fast_disk=False`): flagship `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo) finished in `463.78s` prompt / `491.64s` total (`VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, ADR `peak=-4.602 dBFS`, `clip=0.0`); `Real-CUGAN 4K` (`3840x2160x124f`) ran in `618.89s` at `VRAM 3,502 MiB` (`14.63 MiB` output, `peak=-1.461 dBFS`).

---

## 2. `ComfyUI-Workflow/awesome-comfyui`
**Entry**:
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Local wish-to-video director harness outputting validated ComfyUI API graphs for 8 GB VRAM (`UnetLoaderGGUFDynamicVRAM`, 3-stage offload, Frame-0 `AddGuide` lighting lock, `SeedVR2-3B INT8` / `Real-CUGAN 2x` 4K pipelines). Code: Apache-2.0.
```

---

## 3. `AlonzoLeeeooo/awesome-video-generation`
**Entry**:
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) (`Apache-2.0`, code only) - Director harness separating story/camera planning (`K=5` anti-cliché divergence, `1.3-2.2s` `<|cutoff|>` sub-shots, conformal seed pruning, 5-axis critic with `AWE = 0.0`) from ComfyUI pixel sampling on 8 GB GPUs.
```

---

## 4. `candytools-ai/awesome-ai-video`
**Entry**:
```markdown
- [open-koma](https://github.com/jjjjjjjjnnjnn/open-koma) - Free open-source (`Apache-2.0`) local video director harness targeting 8 GB consumer GPUs. Compiles text briefs into structured anime shot plans and ComfyUI workflows without closed-API fees. External model weights remain under their upstream licenses.
```

---

## 5. ComfyUI Registry (`registry.comfy.org`) Onboarding Note
`open-koma` v0.1.0 is currently a standalone Python CLI + workflow builder (not yet a ComfyUI custom-node pack). Before publishing to `registry.comfy.org` in v0.2.0:
1. Wrap the dry-run `Wish-Brain`, `Director IR`, and `Critic Gate` helpers in a minimal custom-node directory with `__init__.py` exposing `NODE_CLASS_MAPPINGS`.
2. Add `[tool.comfy]` to `pyproject.toml`:
   ```toml
   [tool.comfy]
   PublisherId = "<your-registry-publisher-id>"
   DisplayName = "open-koma"
   Icon = ""
   ```
3. Run `comfy node validate` and publish via `comfy-cli` (no weights bundled; keep Apache-2.0 header clean).

---

## 6. Upstream Ecosystem Synergy Notes (Issue / Discussion Only When Relevant)
- **`ModelTC/lightx2v`**: Share verified `lora_ref2v_turbo_8step_v1.1` (`e56863a7524e0300`) loading metrics under `UnetLoaderGGUFDynamicVRAM` on Blackwell `sm_120` 8 GB (`arm_e_male_adr` `1024x576x124f`: `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `fast_disk=False`; `--fast-disk` regressed to `148.2s/it`, `3.7x` slower). Also note `12-step` base `CFG=1.0` collapsed audio (`rms=-39.772 dBFS`).
- **`Wan-Video/Wan2.2`**: Target for `v0.2.0` second Apache-2.0 backend adapter (`renderer_fn` interface) so users have a pure Apache-2.0 weight option alongside MiniMax-H3.
- **`ByteDance-Seed/SeedVR` / `comfyorg/comfyui_seedvr2`**: Document the confirmed compatibility finding (`cmeka/SeedVR2-GGUF` fails because `ComfyUI-GGUF/loader.py` lacks `seedvr`/NaDiT in `IMG_ARCH_LIST`, whereas native `Comfy-Org/SeedVR2` `seedvr2_3b_int8_convrot.safetensors` loads cleanly via `UNETLoader` + `comfy_extras/nodes_seedvr.py`) along with Wave 6 8 GB laptop measurements: `17f` chunk peaked at `VRAM 7,837 MiB` and took `>420s`, so `open-koma` routes 8 GB GPUs to `Real-CUGAN 4K` (`618.89s`, `VRAM 3,502 MiB` for `124f`) and reserves `SeedVR2-3B INT8` for `16-24 GB+` cards.
