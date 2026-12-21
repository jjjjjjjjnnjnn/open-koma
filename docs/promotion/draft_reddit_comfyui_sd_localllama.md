# Drafts: Reddit (`r/ComfyUI`, `r/StableDiffusion`, `r/LocalLLaMA`)

> **MANDATORY GATES BEFORE POSTING**:
> 1. **`r/LocalLLaMA` karma gate**: Account MUST have **`>= 5` comment karma earned specifically inside `r/LocalLLaMA`** via substantive technical comments before submitting a link/project post.
> 2. **Natural-voice check (`stylome-ai-detection`)**: Rewrite in your own phrasing before submitting. Vary sentence lengths, drop symmetrical list templates, and keep only verified bugs, flags, and numbers.
> 3. **Anti-spam rule**: Do NOT post to multiple subreddits on the same day. Wait `>= 7` days across projects in the same subreddit. If filtered (`removed_by_category`), do NOT repost.

---

## Subreddit A: `r/ComfyUI` (Workflow + 8 GB RAM/VRAM focus)

**Title**: `Got MiniMax-H3 Ref2VA + SeedVR2-3B INT8 4K wired for 8 GB laptops via UnetLoaderGGUFDynamicVRAM (Apache-2.0 harness, no weights)`

**Body (rewrite in personal voice before posting)**:
I spent the past week decoupling the planning/QA layer above ComfyUI into a standalone Apache-2.0 repo (`open-koma` v0.1.1, code only, no weights): https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1 (visual pipeline: `docs/images/method.webp`; 4K loupe: `docs/images/step04-4k-loupe.webp`; animated preview: `docs/images/hero-live-demo.webp`).

Two concrete ComfyUI gotchas I hit that might save people time:
1. `cmeka/SeedVR2-GGUF` doesn't load in `ComfyUI-GGUF` because `IMG_ARCH_LIST` lacks `seedvr`/NaDiT. Native `Comfy-Org/SeedVR2` `seedvr2_3b_int8_convrot.safetensors` (`3.2208 GiB`, `Apache-2.0`) + `seedvr2_ema_vae_fp16.safetensors` (`0.4669 GiB`) work directly with `UNETLoader` + `comfy_extras/nodes_seedvr.py` (`SeedVR2TemporalChunk` `4n+1`).
2. `taeh3.safetensors` goes in `vae_approx/`, and switching the H3 DiT loader to `UnetLoaderGGUFDynamicVRAM` with 3-stage offload (`encode_and_free` -> `sample_and_free` -> `decode_av`) + calling `/free` before SeedVR2 avoids carrying both models at once.

Repo also includes an offline CPU validator (`60/60` tests, `torch` never imported; `349/349` upstream studio tests) and a critic fuzzer (`AWE = 0.0`) catching blown-out white borders, frozen listeners, and audio clipping above `-1.0 dBFS`.

RTX 5060 8 GB Laptop (`sm_120`, 32 GB Windows RAM, `fast_disk=False`) verified numbers:
- `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + ADR): `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `ADR peak=-4.602 dBFS`, `clip=0.0`. (Joint-AV baseline `arm_b_native_youth_voice`: `497.58s` / `534.16s`, `VRAM 7,540 MiB`.)
- `Real-CUGAN 4K` (`3840x2160 @ 24fps`, `124f`): `618.89s`, `VRAM 3,502 MiB`, `14.63 MiB` output, `peak=-1.461 dBFS`.
- `SeedVR2-3B INT8` (`17f` chunk on 8 GB): `VRAM 7,837 MiB`, `>420s`, so I recommend `SeedVR2` for `16-24 GB+` GPUs and keep `Real-CUGAN` for 8 GB.
- Two dead ends worth knowing: `--fast-disk` hit `148.2s/it` (`3.7x` slower, `RAM 32,227.1 MiB`), and `12-step` base at `CFG=1.0` collapsed audio (`rms=-39.772 dBFS`).

Caveats: MiniMax-H3 weights remain under the MiniMax-H3 Community License (fetched separately from upstream), and unfamiliar art styles still need a small few-shot style LoRA.

---

## Subreddit B: `r/StableDiffusion` (Focus on anime lineart & zero-gacha repair)

**Title**: `Separating directing from pixel sampling: why I stopped blind-rerolling anime video clips (open-koma, Apache-2.0)`

**Body outline**:
- Lead with concrete failures: flipped asymmetric hairpins, frozen secondary listener, shadow jump mid-shot, `-0.0 dBFS` micro-clipping.
- Explain `1.3-2.2s` `<|cutoff|>` sub-shots + explicit listener reaction beats + defect-mapped repair instead of changing the seed blindly.
- Include verified Wave 6/6B numbers on RTX 5060 8 GB (`fast_disk=False`) and reference `docs/images/step04-4k-loupe.webp` + `docs/images/hero-live-demo.webp`: `arm_e_male_adr` `463.78s` prompt / `491.64s` total (`VRAM 7,570 MiB`, `RAM 31,738.68 MiB`); `Real-CUGAN 4K` `618.89s` at `VRAM 3,502 MiB` (`14.63 MiB` output, `peak=-1.461 dBFS`) vs `SeedVR2-3B INT8` `17f` chunk (`VRAM 7,837 MiB`, `>420s` — `16-24 GB+` tier); `on-2s` cadence `16.26 -> 12.0 eff_dps` (`unique_drawings: 84 -> 62`, `on_2s_pct: 100.0%`).
- Keep license split and `BV1TsUHzjE4g` unseen-style LoRA gap clear.

---

## Subreddit C: `r/LocalLLaMA` (ONLY AFTER `>= 5` sub comment karma)

**Title**: `Built a CPU-only director harness + conformal audited stopping gate for local 8 GB video generation (Apache-2.0)`

**Body outline**:
- Angle for systems/harness engineers: canonical-hash Pareto DAG, split-conformal early-abort thresholds, Clopper-Pearson audited stopping (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`), CRC32 mmap Engram vault with `eval_overlap == 0`, adversarial critic fuzzing (`AWE = 0.0`, zero `torch`).
- Attach `60/60` standalone CPU test output (`349/349` upstream studio tests) + verified Wave 6/6B RTX 5060 numbers (`arm_e_male_adr` `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`; `Qwen3-TTS-12Hz-1.7B-VoiceDesign` `63s` / 5 takes winning `85.03 / 129.3 Hz`; `Real-CUGAN 4K` `618.89s` / `3,502 MiB`; falsified `--fast-disk` `148.2s/it` and `12-step CFG=1.0` `rms=-39.772 dBFS`).
- Keep natural first-person tone (`stylome-ai-detection` pass: avoid canned headings and triple-bullet symmetry).
