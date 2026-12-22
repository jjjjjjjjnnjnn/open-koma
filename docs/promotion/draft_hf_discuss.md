# Draft: Hugging Face Discussions (`JiajunRong/open-koma`)

**Title**: `open-koma v0.4.2: Wish-to-Video locally on 8 GB GPUs — Protocol stage executors, zero-daemon Stage 3, AWE 0.0`

**Body**:

**Wish-to-Video, locally. Break closed-model paywalls.**
One sentence in, directed shots out on your own 8 GB GPU — `Apache-2.0` open source, zero per-reroll API rent, zero weights bundled.

- GitHub (`v0.4.2`): https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2
- HF repo: https://huggingface.co/JiajunRong/open-koma
- Interactive Static Space (CPU-precompiled, zero GPU): https://huggingface.co/spaces/JiajunRong/open-koma-demo

### What ships in `v0.4.2`
- **Protocol-based atomic stage executors (`koma_h3/contracts.py`, `runtime/native_executors.py`)**: clean separation across `KeyframeExecutorProtocol`, `AVDiffusionExecutorProtocol`, `VoiceSynthesisExecutorProtocol`, and `VideoFinishExecutorProtocol`, emitting honest per-stage `StageExecutionReport` statuses (`plan_only`, `partial_executed`, `rendered_full`).
- **5-step `StoryRoom` + `ShotDirector` + 4-dialect `DirectorIR`**: extracts actual wish anchors (zero unprompted rain leaks in Wave D3.1: `48 -> 0` weather, `54 -> 0` soundscape), plans 3-plane staging with `DepthPlaneParallaxSpec`, `ColorScript`, `Axis180`, `plan_motion_density_budget`, and compiles `minimax_h3`, silent `<=100`w `wan22_apache`, positive-only `seedance_style`, and `kling_style`.
- **Critics & Eval Flywheel (`koma_h3/critic/`)**: `G1-G6` gates + pure-NumPy WCAG 2.1 `4.5:1` overlay contrast audit + defect clustering and exact Cohen's kappa autorater calibration (`eval_flywheel.py`), guarded by `25/25` G1-G5 + `9/9` Wave D adversarial fuzz tests (`AWE = 0.0`, `0` false rejects).
- **19 deterministic repair routes (`surgical_repair.py`)**: `DefectTrace` moved to `L0 contracts.py`, removing upward `critic -> harness` coupling; blind random seed reroll is disabled.

### Verified RTX 5060 Laptop 8 GB benchmarks (`fast_disk=False`, `LISTEN_8188=0`)
- Standalone CPU tests (`CUDA_VISIBLE_DEVICES=-1`, zero top-level `torch`): **`162/162` PASS** (upstream studio suite: `349/349` PASS).
- **`R17-001` zero-daemon Stage-3 proof (`partial_executed`)**: `0` HTTP/socket calls (`urlopen=0`, `socket=0`), `0` bytes downloaded:
  - `stage_3_voice` (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`, `0` biometric clones): `4` lines (`9.04s`), RMS `4.681 -> 0.0 dB`, immutable 4-bed `DX/MX/FX/AMX` + *Ma* pocket, post-AAC **`-2.5578 dBTP`**, peak VRAM **`4,095.58 MiB`**.
  - `stage_3_finish` (`spandrel` `2xHFA2kReal-CUGAN` `4K`, `12f` `3840x2160`): **`58.432s`**, peak VRAM **`2,010.91 MiB`**, **`2.446x`** Laplacian sharpness vs bicubic 4K, WCAG white-sub `11.361` mean / `7.254` p10-p90.
- **`R16-001` zero-daemon + `comfy_kitchen sm_120`**: `5/5` CUDA kernels (`sol_attn 3.764 ms`, `nvfp4 4.947 ms`, `MAE=0.0716`), single-frame 4K `1.182s` (`3.642x`), *Ma* pocket `-72.0 dB` drop.
- **`R15-001` non-rain folklore 2-block**: B2 `92.98`, `PrefixStream 39f` boundary (`MAE 2.074`), honest miss on `eff_dps=5.51` vs `[10.9, 13.4]`.
- **`R12-001` `PrefixStream 39f` seam**: raw luma jump `5.454 -> 0.810` (`-85.1%`).
- **Falsified dead ends**: `--fast-disk` (`148.2s/it`, `3.7x` slower); `12-step` base `CFG=1.0` (`rms=-39.772 dBFS`); `pi-H3 1.5` on `ref2va Q4_K` (`fl2va` required); `CosyVoice3` pinned to `torch==2.3.1+cu121` (`BLOCKED_RUNTIME_DEP`).

### Honest maturity & license split
- **`stage_2_av_diffusion` stays `plan_only`** in `v0.4.2` (native in-process DiT is planned for `v0.5`). Real diffusion still uses opt-in ComfyUI (`--execution-mode external_legacy`).
- `open-koma` code, configs, schemas, tests, and CC0 preview stills: **`Apache-2.0`**.
- Optional user-fetched `SeedVR2-3B`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3`: `Apache-2.0`; `Real-CUGAN` / `TAEH3`: `MIT`.
- External `MiniMax-H3` weights & Turbo LoRAs: **`MiniMax-H3 Community License`** (NOT `Apache-2.0`). Zero weights bundled here.

Reproduce offline in under 30 seconds:
```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py
```
