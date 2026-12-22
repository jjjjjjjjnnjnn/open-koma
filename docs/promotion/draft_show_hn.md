# Fact Sheet & Outline: Show HN (`ai_text_policy: forbidden`)

> **WARNING**: Hacker News forbids AI-generated or AI-polished submissions. Do NOT copy-paste this text. Write your final Show HN title, text, and comments manually from these verified facts.

## Suggested Title Direction (Write Yourself)
`Show HN: open-koma – Apache-2.0 local Wish-to-Video director harness for 8 GB GPUs`

## URL
`https://github.com/jjjjjjjjnnjnn/open-koma` (Release `v0.4.2`: `https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2`; live static demo: `https://huggingface.co/spaces/JiajunRong/open-koma-demo`)

## Verified Facts (Type in Your Own Words)
- **Hook**: Wish-to-Video, locally. Break closed-model paywalls. Apache-2.0 harness (code only, zero weights bundled).
- **Architecture**: `L0` pure-stdlib contracts (`TemporalGrid`, `MasterClock`, `DefectTrace`, `StageExecutionReport`, `DepthPlaneParallaxSpec`, 10 `Protocol`s), `L1` `StoryRoom` + `ShotDirector` + 4-dialect `DirectorIR`, `L2` synthetic-only 4-bed `DX/MX/FX/AMX` + *Ma* silence pockets, `L3` `AnytimeDirector` + 19-route `surgical_repair` (blind reroll disabled), `L4` `NativeFilmEngine` + `comfy_kitchen` / `spandrel` 4K + WCAG `4.5:1` pixel contrast, `L5` `G1-G6` critics + `eval_flywheel` (defect clustering + exact Cohen's kappa) + adversarial fuzzer (`25/25` + `9/9`, `AWE = 0.0`).
- **Offline CPU check**: `162/162` tests pass with `CUDA_VISIBLE_DEVICES=-1` (zero top-level `torch`); upstream studio suite: `349/349` pass.
- **Verified RTX 5060 8 GB / 32 GB RAM numbers (`fast_disk=False`)**:
  - `R17-001` zero-daemon Stage 3 (`urlopen=0`, `socket=0`, `0` downloads, `partial_executed`): `Qwen3-TTS-1.7B-VoiceDesign` `4` lines (`9.04s`, RMS `4.681->0.0 dB`, `-2.5578 dBTP`, `4,095.58 MiB`, `0` clones) + `spandrel` `2xHFA2kReal-CUGAN` `12f` `3840x2160` (`58.432s`, `2,010.91 MiB`, `2.446x` vs bicubic 4K, WCAG `11.361`/`7.254`).
  - `R16-001`: `5/5` `comfy_kitchen sm_120` kernels, single-frame 4K `1.182s` (`3.642x`), *Ma* pocket `-72.0 dB`.
  - `R15-001`: non-rain folklore 2-block (B2 `92.98`, RMS `5.941->0.000 dB`, honest miss `eff_dps=5.51`).
  - `R12-001`: `PrefixStream 39f` raw seam `5.454 -> 0.810` (`-85.1%`).
  - `Real-CUGAN 4K` full `124f`: `618.89s`, `3,502 MiB`; `SeedVR2-3B INT8` `17f`: `7,837 MiB`, `>420s` (`16-24 GB+`).
- **Dead ends & honest limits**:
  - `stage_2_av_diffusion` is still `plan_only` in `native` mode (real DiT runs via opt-in ComfyUI `external_legacy` until `v0.5`).
  - `--fast-disk` `148.2s/it` (`3.7x` slower); `12-step CFG=1.0` audio collapse (`-39.772 dBFS`); `CosyVoice3` pinned to `torch==2.3.1+cu121` (`BLOCKED_RUNTIME_DEP`); `pi-H3 1.5` requires `fl2va`; unseen art styles still need a small few-shot style LoRA.
  - External `MiniMax-H3` weights stay under `MiniMax-H3 Community License` (not Apache-2.0).
- **Zero-GPU command**:
  `open-koma --wish "A 30s woodblock folklore satire short with a yellow weasel and lantern at dusk" --backend wan22_apache --apache-only --dry-run --json`
