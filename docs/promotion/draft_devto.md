# Draft: DEV.to Article

> **Platform policy**: Set the explicit AI-disclosure selector accurately (`Hand Written` / `AI-Assisted` / `Fully Autonomous`). Max 4 tags: `opensource`, `python`, `comfyui`, `ai`.

**Title**: Wish-to-Video Locally on 8 GB: Protocol Executors, AWE 0.0 Critics, and Honest Boundaries

**Tags**: `opensource`, `python`, `comfyui`, `ai`

## Why Separate Directing From Sampling
Closed video APIs charge per generation and hand back uneditable clips. When one hairpin flips side, a background listener freezes, or an audio track peaks at `0.0 dBFS`, you pay to roll the dice again.

`open-koma` (`v0.4.2`, `Apache-2.0`, code only, zero weights) moves directing, QA, and targeted repair into a pure-CPU Python kernel above local open-weight models. Core idea: **Wish-to-Video, locally. Break closed-model paywalls.**

## 1. Zero-`torch` `L0` Contracts and Protocol Stage Executors
In `v0.4.2`, `koma_h3/contracts.py` owns `TemporalGrid`, `MasterClock`, `StyleContract`, `DepthPlaneParallaxSpec`, `DefectTrace`, `StageExecutionReport`, and 10 runtime-checkable `Protocol`s. Moving `DefectTrace` to `L0` eliminated the upward `critic -> harness` import.

Every execution stage returns an explicit `StageExecutionReport`:
- `executed_in_process` / `executed_local_subprocess` / `executed_external_legacy`
- `plan_only` / `blocked_dependency`

`summarize_stage_render_status()` refuses to report `rendered_full` unless Stages 1, 2, and 3 finish executed AND emit a real MP4 artifact. When `NativeVoiceSynthesisExecutor` and `NativeVideoFinishExecutor` execute locally while `stage_2_av_diffusion` stays `plan_only`, the engine honestly reports `partial_executed`.

One subtle Windows offline catch: `qwen_tts` calls `AutoProcessor.from_pretrained(..., fix_mistral_regex=True)`, which pings `huggingface.co/api/models/...` even under `HF_HUB_OFFLINE=1` when handed a repo ID string. Resolving the cached path locally via `snapshot_download(model_ref, local_files_only=True)` before loading avoids network probes cleanly.

## 2. Adversarial Critics, WCAG `4.5:1` Contrast, and Cohen's Kappa
- **Demote PSNR/SSIM**: classic perception-distortion traps make blurry frames outscore sharp shifted cel frames, so PSNR/SSIM sit strictly in `guardrails`.
- **Fuzz gate**: `run_critic_fuzz_gate()` tests `25` G1-G5 exploits + `9` Wave D exploits alongside benign controls (`AWE = 0.0`, `0` false rejects, zero `torch`).
- **Pure-NumPy WCAG `4.5:1` pixel contrast**: `audit_overlay_pixel_contrast()` measures mean and worst `p10`/`p90` relative luminance contrast inside subtitle/title boxes directly on RGB frames.
- **Local Eval Flywheel**: `koma_h3/critic/eval_flywheel.py` clusters `DefectTrace` objects deterministically and computes `NaN`-free confusion matrices, false-reject rates, and exact **Cohen's kappa** against human director labels.

## 3. Verified RTX 5060 8 GB Benchmarks (`fast_disk=False`, `LISTEN_8188=0`)
- Standalone CPU tests: **`162/162` PASS** (`349/349` upstream studio).
- **`R17-001` zero-daemon Stage 3 (`partial_executed`)**: `0` HTTP/socket calls, `0` downloads. `Qwen3-TTS-1.7B-VoiceDesign` generated `4` synthetic lines (`9.04s`, RMS `4.681 -> 0.0 dB`, immutable 4-bed + *Ma* pocket, post-AAC `-2.5578 dBTP`, `4,095.58 MiB`); `spandrel` `2xHFA2kReal-CUGAN` upscaled `12f` to `3840x2160` in `58.432s` (`2,010.91 MiB`, **`2.446x`** Laplacian sharpness vs bicubic 4K, WCAG `11.361`/`7.254`).
- **`R16-001` zero-daemon + `comfy_kitchen sm_120`**: `5/5` CUDA kernels (`sol_attn 3.764 ms`, `nvfp4 4.947 ms`, `MAE=0.0716`), single-frame 4K `1.182s` (`3.642x`), *Ma* pocket `-72.0 dB`.
- **`R15-001` non-rain folklore 2-block**: B2 `92.98`, `PrefixStream 39f` boundary (`MAE 2.074`), honest miss on `eff_dps=5.51` vs `[10.9, 13.4]`.
- **`R12-001` `PrefixStream 39f`**: raw seam luma `5.454 -> 0.810` (`-85.1%`).
- **`Real-CUGAN 4K` full `124f`**: `618.89s`, `3,502 MiB` (`SeedVR2-3B INT8` `17f`: `7,837 MiB`, `>420s`, `16-24 GB+`).
- **Failed dead ends kept visible**: `--fast-disk` (`148.2s/it`, `3.7x` slower), `12-step CFG=1.0` (`rms=-39.772 dBFS`), `CosyVoice3` pinned to `torch==2.3.1+cu121` (`BLOCKED_RUNTIME_DEP`), `pi-H3 1.5` requiring `fl2va`.

## Try Offline (Zero GPU)
Repo: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2
Static Space: https://huggingface.co/spaces/JiajunRong/open-koma-demo
HF Model Card: https://huggingface.co/JiajunRong/open-koma

License split: `open-koma` code is `Apache-2.0` (zero weights bundled); external `MiniMax-H3` weights stay under `MiniMax-H3 Community License`.
