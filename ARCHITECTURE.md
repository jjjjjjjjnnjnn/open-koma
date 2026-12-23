# open-koma Architecture (`KOMA v3-Atomic`, `v1.0.0-rc1`)

`open-koma` is an `Apache-2.0`, offline-testable Wish-to-Video director harness built for 8 GB VRAM GPUs. Core planning, world-state continuity tracking, workflow compilation, audio RMS leveling, and critic gates run on pure CPU with zero top-level `import torch`.

## Six-Layer Architecture

```text
+-----------------------------------------------------------------------+
| L0  Contracts & Typed Boundaries (`koma_h3/contracts.py`)             |
|     TemporalGrid (`17k+5`/`4n+1`/`8n+1`) | CutFramePlan | StyleContract |
|     CameraOpticsSpec | BeatGridSpec | DepthPlaneParallaxSpec | DefectTrace|
|     StageExecutionReport | typing.Protocol (10)                         |
+-----------------------------------------------------------------------+
| L1  Wish-Brain & Continuity (`koma_h3/wish_brain/`)                   |
|     intent_parser -> story_room -> shot_director -> concept_divergent |
|     -> director_ir (4 dialects + generation_units)                    |
|     CastWorldVault (immutable) + WorldStateLedger (mutable per-block) |
+-----------------------------------------------------------------------+
| L2  Audio Acting & ADR (`koma_h3/audio_acting/`)                      |
|     acting_router (native / CosyVoice3 / IndexTTS-2 / GPT-SoVITS /    |
|     Chatterbox / Seed-VC), voice_caster, scene_acoustic_mixer (4-bed  |
|     DX/MX/FX/AMX + Ma silence pockets) + synthetic/CC0 anchor guard   |
+-----------------------------------------------------------------------+
| L3  Harness Loop (`koma_h3/harness/`)                                 |
|     AnytimeDirector + NativeFilmEngine (plan_only)                    |
|     + ConformalPrunerAdapter + CriticGatesAdapter                     |
|     + SurgicalRepairAdapter (19 routes, constructor DI via Protocols) |
+-----------------------------------------------------------------------+
| L4  Runtime Graph Compilers & Native Ops (`koma_h3/runtime/`)         |
|     BackendRegistry -> minimax_h3 | pi_h3_dwd | h3_prefix_stream |    |
|     wan22_apache (5B 48ch / A14B 16ch) | longlive_v2_apache | ltx_video |
|     code_render_spec | step_cache | native_depth_parallax (ONNX 2.5D)   |
|     native_vram_stage | native_llm | native_av_ops | native_av_diffusion|
|     native_engine | native_executors | compositor_fx (WCAG 4.5)       |
|     chain_bridge (`plan_cuts`, Fraction, BPM, OP) | upscale_4k          |
+-----------------------------------------------------------------------+
| L5  Verification & Reverse Probe (`koma_h3/critic/`, `koma_h3/reverse`)
|     critic_gates (G1..G6) | story_critic | eval_flywheel (kappa) |    |
|     motion_qa | verifier_fuzzer (25 G1-G5 + 9 Wave D) | video_probe   |
+-----------------------------------------------------------------------+
```

## Protocol Boundaries

`koma_h3/contracts.py` defines runtime-checkable `typing.Protocol` interfaces so `AnytimeDirector` uses direct typed imports and optional constructor dependency injection instead of `getattr` reflection:

| Protocol | Default Implementation | Responsibility |
| --- | --- | --- |
| `SeedPrunerProtocol` | `ConformalPrunerAdapter` | Split-conformal early accept/continue/abort on nonconformity loss |
| `ClipCriticProtocol` | `CriticGatesAdapter` | `G1..G6` hard critic evaluation returning `(overall_pass, defect_codes)` |
| `RepairRouterProtocol` | `SurgicalRepairAdapter` | Deterministic `19`-route defect-to-repair routing (blind seed reroll forbidden) |
| `BackendCompilerProtocol` | `BackendRegistry` dispatchers | Pure-stdlib ComfyUI API workflow JSON compilation |
| `WorldMemoryProtocol` | `WorldStateLedger` | Immutable anchor resolution + mutable per-block continuity checks |
| `StoryWriterProtocol` | `NativeLocalCreativeWriter` / `DeterministicCreativeWriter` / `OpenAICompatibleCreativeWriter` | Freeform prose drafting (`CreativeModelProfile`: `temp=0.90`, `top_p=0.92`, zero tool-calling/JSON constraint) |
| `KeyframeExecutorProtocol` | `PlanOnlyKeyframeExecutor` | Stage 1 keyframe spec / execution returning `StageExecutionReport` |
| `AVDiffusionExecutorProtocol` | `PlanOnlyAVDiffusionExecutor` | Stage 2 AV stream planning / execution returning `StageExecutionReport` |
| `VoiceSynthesisExecutorProtocol` | `NativeVoiceSynthesisExecutor` | Stage 3 synthetic-anchor `Qwen3-TTS` synthesis + 4-bed `DX/MX/FX/AMX` + *Ma* pocket |
| `VideoFinishExecutorProtocol` | `NativeVideoFinishExecutor` | Stage 3 anime cadence + `spandrel` `Real-CUGAN 4K` finish |

## Execution Maturity Matrix (Honest Stage Status)

Default execution (`--execution-mode native`, `execution_mode="native_in_process"`) runs strictly in-process inside the 4-stage `VRAMStageGuard` with **zero external daemons** (`external_daemons_called=0`) and emits granular per-stage `stage_reports` (`plan_only`, `partial_executed`, or `rendered_full`). External Ollama, LM Studio, and ComfyUI HTTP endpoints are strictly opt-in (`--execution-mode external_legacy`, `allow_external_daemon=True`).

| Stage | Module(s) | Execution Maturity (`v1.0.0-rc1`) | Notes |
| --- | --- | --- | --- |
| **Stage 0: Creative Brain** | `native_llm.py`, `story_room.py`, `shot_director.py`, `director_ir.py`, `story_critic.py` | **Real Local GGUF (`R19-001`–`R21-001`) + Template Fallback** | Verified in-process `Qwen3.5-9B-Q4_K_M.gguf` (`offline_story=False`, `修表匠`/`迷路的黑猫`, `Act2Cut` 3-layer isolation, `manju` 4 operators, `VIDEO.md` export, `10/10` prosody matrix; cold-start `_ensure_loaded()` fixed -> live JSON caught strictly on `dialogue_lines[1].text_empty`). |
| **Stage 1: Keyframe** | `native_keyframe.py` (`NativeDiffusersKeyframeExecutor`) / `native_executors.py` | **Protocol Ready (opt-in `native` / ComfyUI-legacy)** | `dry_run=True` stays `plan_only`; `dry_run=False` runs local `diffusers` (`local_files_only=True`) or reports `blocked_dependency`. |
| **Stage 2: AV Stream / 2.5D Parallax** | `native_av_diffusion.py`, `native_executors.py`, `native_depth_parallax.py`, `step_cache.py`, `native_av_ops.py` | **Real RTX 5060 8 GB `Wan2.2-TI2V-5B` GGUF (`R21-001`) + 2.5D ONNX (`R18-001`)** | Verified `executed_in_process` (`local_files_only=True`, `0` downloads): `512x288 x 17f` `stream=False` (`6,929.56 MiB`, `8.49 s/step`) vs `stream=True` (`7,108.77 MiB`, `3.98 s/step`, `2.13x`, byte-identical MP4), `832x480 x 17f` (`6,724.77 MiB`, `8.34 s/step`). Driver-first `VRAMStageGuard` (`device_used_mib`), `LowRankModulationCache`, `torch.inference_mode()` tiled FP32 VAE. |
| **Stage 3: Voice / Mix / 4K / QA** | `native_executors.py`, `voice_designer.py`, `compositor_fx.py`, `critic/eval_flywheel.py`, `harness/surgical_repair.py` | **Real Zero-Daemon E2E Execution (`R17-001`–`R21-001`)** | Verified `executed_local_subprocess` (`Qwen3-TTS` 3-register SSR winner `98.05/100`, naturalness `93.99/100`, intelligibility `4/4`, real `ffmpeg` AAC `-23.9 dBTP`, 2-pass 4K `Real-CUGAN` `lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`). `CosyVoice3` remains `BLOCKED_RUNTIME_DEP`. |

## Complete `scripts/wish.py` CLI Reference (26 Flags)

Synced directly from `scripts/wish.py:build_arg_parser()`:

| Flag | Default | Choices / Type | Description |
| --- | --- | --- | --- |
| `--wish` | required | `str` | Natural-language creative wish (`EN`, `ZH`, `DE`, `JA`). |
| `--style` | `"auto"` | `str` | Style override or `'auto'`. |
| `--aspect` | `"auto"` | `str` | Aspect ratio (`16:9`, `9:16`, `21:9`, `1:1`) or `'auto'`. |
| `--duration` | `"auto"` | `str` | Duration in seconds or `'auto'`. |
| `--quality` | `"auto"` | `str` | Quality tier (`draft`, `balanced`, `hero`) or `'auto'`. |
| `--voice` | `"auto"` | `str` | Voice mode (`h3_native`, `expressive_tts`, `cosyvoice3`, `indextts2`, `seedvc`) or `'auto'`. |
| `--platform` | `"auto"` | `str` | Target platform (`bilibili`, `douyin`, `xiaohongshu`, `contest`) or `'auto'`. |
| `--cast` | `"auto"` | `str` | Comma-separated cast IDs or `'auto'`. |
| `--resolution` | `"auto"` | `auto\|480p\|720p\|768p\|1080p\|4k` | Target output resolution tier. |
| `--upscaler` | `"auto"` | `auto\|seedvr2\|real_cugan` | 4K/HD upscaler selection. |
| `--blocks` | `None` | `int` (`1-6`) | Optional explicit narrative block count override. |
| `--steps` | `None` | `4\|8\|12` | Sampling step count (`4=turbo4`, `8=turbo8`, `12=base`). |
| `--backend` | `"auto"` | `auto\|minimax_h3\|pi_h3_dwd\|h3_prefix_stream\|wan22_apache\|longlive_v2_apache\|code_render_spec` | Video backend selection. |
| `--apache-only` | `False` | flag | Restrict video backend selection to `Apache-2.0` weights only. |
| `--frame0-guide` | `"on"` | `on\|off` | Enable Frame-0 `AddGuide` lighting lock. |
| `--dry-run` | `False` | flag | Run deterministic offline CPU simulation (zero GPU). |
| `--autonomous` | `False` | flag | Enable autonomous repair loop without interactive pauses. |
| `--execution-mode` | `"native"` | `native\|external_legacy` | Zero-daemon native in-process (default) or opt-in legacy bridge. |
| `--native-llm-gguf` | `None` | `Path` | Optional local `.gguf` path for in-process Stage-0 creative writing. |
| `--creative-llm-url` | `None` | `str` | Legacy opt-in OpenAI-compatible URL (requires `--execution-mode external_legacy`). |
| `--creative-llm-model` | `None` | `str` | Legacy opt-in external creative LLM model ID (requires `--execution-mode external_legacy`). |
| `--offline-story` | `False` | flag | Force deterministic offline `StoryRoom` writer (zero network). |
| `--seed` | `42` | `int` | Deterministic base seed. |
| `--out-dir` | `None` | `Path` | Output directory for hero package JSONs. |
| `--export-flywheel` | `None` | `Path` | Optional JSONL path for verified contrastive export. |
| `--json` | `False` | flag | Print compact strict JSON summary to stdout. |

## Soft-Craft Brain (`StoryRoom` -> `ShotDirector` -> `G6 StoryCritic`)

1. **Creative-vs-Code Decoupling (`CreativeModelProfile`)**: Local model discovery prioritizes literary/creative families (`gemma`, `qwen3`, `glm`, `mistral-nemo`, `deepseek-v3`, `llama-3.3`, `yi`) and deprioritizes coder/math/embed models. Prompts use lightweight headings parsed tolerantly instead of rigid JSON schemas.
2. **5-Step `StoryRoom` (`koma_h3/wish_brain/story_room.py`)**: Design -> Editorial Audit -> 4-stage Cognitive Reversal & Setup-Payoff -> Anti-AI Lint -> Brief Compression (`<= 30%` constraint density) across 6 wish-adaptive archetypes (`folklore_irony_satire`, `intimate_pov_micro_acting`, `absurd_workplace_inversion`, `optical_mystery_reversal`, `kinetic_chase_match_cut`, `tactile_object_subtext`) in `EN`/`ZH`/`DE`/`JA`.
3. **3-Plane `ShotDirector` (`koma_h3/wish_brain/shot_director.py`)**: Produces motivated shot scales, focal lengths, `MotionLexicon`-validated camera slugs (`FLAT_2D_UNSAFE_MOVES` remapped when `is_flat_2d_style=True`), 3-plane staging, `ColorScript` cues, `ActorBlockingBox` / `validate_axis_180_continuity`, and `planned_holds`.
4. **Autonomous `G6 StoryCritic` (`koma_h3/critic/story_critic.py`)**: Checks wish fidelity, single climax & causality, show-don't-tell subtext, shot variety, ColorScript contrast, and hold bounds (plus additive `audit_chinese_spoken_craft`, `soundscape_speech_leak`, `axis_180_flip`, `lighting_color_script_mismatch`, `value_turn` diagnostics), driving up to `max_rewrites=3` internal `ReFactor` loops.
5. **`WorldMem` Continuity (`WorldStateLedger`)**: Tracks `location`, `camera_pose_slug`, `active_props`, `lighting_key`, and `timestamp_s`, flagging `unmotivated_prop_vanish` inside the same non-empty `location` unless `drop_prop:` or `cut_location:` appears in `reason`.

## License Separation

| Surface | License | Notes |
| --- | --- | --- |
| `open-koma` kernel (`koma_h3/`, `scripts/`, `tests/`) | `Apache-2.0` | Zero bundled weights, zero media binaries outside allowlisted previews |
| `wan22_apache`, `longlive_v2_apache`, `code_render_spec` | `Apache-2.0` | Selected automatically when `--apache-only` is set (`4n+1` or `exact_fps`) |
| `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream` | MiniMax-H3 Community License | External weights not distributed by this repo; blocked under `--apache-only` |
| Reverse-engineering outputs (`VIDEO.md`) | `ideas_only_do_not_copy` | Structural priors only; no pixel or dialogue copying |

## Numeric Directing Contracts

- **Temporal grids (`TemporalGrid`)**:
  - `17k+5` @ 24 fps: `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream`
  - `4n+1` @ 16 fps: `wan22_apache`, `longlive_v2_apache`
  - `exact_fps` @ 24 fps: `code_render_spec` (`code_render_isolated` domain)
- **Master clock (`MasterClock`)**: `source` in `voice_first | beat_grid | duration_budget`; `audio_peak_ceiling_dbtp=-2.0`; `cross_block_rms_tolerance_db=2.5` (`pre_aac_headroom_db=0.5`, `-2.5 dBFS` effective ceiling).
- **Style contract (`StyleContract`)**: `focal_mm=28`, `key_temp_k=5600`, `rim_temp_k=4200`, `spring_damping_ratio=0.72`, `hero_min_px_1080p=220`, `max_border_luma=215.0`, `max_same_gag_count=2`, `clean_first_frame_no_text=True`.
- **Voice anchor guard (`acting_router`)**: `require_synthetic_or_cc0_anchor=True` rejects biometric or personal voice-cloning tags with `ValueError`.

## ComfyUI Node Sync Points (Legacy Bridge)

- `koma_h3/runtime/pi_h3_graph.py`: `ModelSamplingPiFlow`, `pi-Flow Scheduler`, `BlockSparseAttention`, `DWD Decode`.
- `koma_h3/runtime/prefix_stream_graph.py`: `MiniMaxPrefixCacheConfig` (`continuation_frames="39"`), `MiniMaxPrefixCacheApplier`, `MiniMaxLoadLatent`, `MiniMaxContextAVVAEDecode`, `MiniMaxTrimPrefixLatent`.

## Offline Verification

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/wish.py --wish "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片" --backend wan22_apache --apache-only --dry-run --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```
