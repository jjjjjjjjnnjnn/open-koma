# open-koma Architecture (`KOMA v3-Atomic`)

`open-koma` is an `Apache-2.0`, offline-testable video director harness designed for 8 GB VRAM GPUs. Core planning, world-state continuity tracking, workflow compilation, audio RMS leveling, and critic gates run on pure CPU with zero top-level `import torch`.

## Six-Layer Architecture

```text
+-----------------------------------------------------------------------+
| L0  Contracts & Typed Boundaries (`koma_h3/contracts.py`)             |
|     TemporalGrid | MasterClock | StyleContract | typing.Protocol      |
+-----------------------------------------------------------------------+
| L1  Wish-Brain & Continuity (`koma_h3/wish_brain/`)                   |
|     intent_parser -> concept_divergent -> director_ir                 |
|     CastWorldVault (immutable) + WorldStateLedger (mutable per-block) |
+-----------------------------------------------------------------------+
| L2  Audio Acting & ADR (`koma_h3/audio_acting/`)                      |
|     acting_router (native / CosyVoice3 / IndexTTS-2 / GPT-SoVITS /    |
|     Chatterbox / Seed-VC) + synthetic/CC0 anchor guard                |
+-----------------------------------------------------------------------+
| L3  Harness Loop (`koma_h3/harness/`)                                 |
|     AnytimeDirector + ConformalPrunerAdapter + CriticGatesAdapter     |
|     + SurgicalRepairAdapter (constructor DI via Protocols)            |
+-----------------------------------------------------------------------+
| L4  Runtime Graph Compilers (`koma_h3/runtime/`)                      |
|     BackendRegistry -> minimax_h3 | pi_h3_dwd | h3_prefix_stream |    |
|     wan22_apache | longlive_v2_apache | code_render_spec              |
|     chain_bridge.match_block_audio_rms (cross-block RMS leveling)     |
+-----------------------------------------------------------------------+
| L5  Verification & Reverse Probe (`koma_h3/critic/`, `koma_h3/reverse`)
|     critic_gates (G1..G5) | motion_qa | video_probe (`VIDEO.md`)      |
+-----------------------------------------------------------------------+
```

## Protocol Boundaries

`koma_h3/contracts.py` defines runtime-checkable `typing.Protocol` interfaces so `AnytimeDirector` uses direct typed imports and optional constructor dependency injection instead of `getattr` reflection:

| Protocol | Default Implementation | Responsibility |
| --- | --- | --- |
| `SeedPrunerProtocol` | `ConformalPrunerAdapter` | Split-conformal early accept/continue/abort on nonconformity loss |
| `ClipCriticProtocol` | `CriticGatesAdapter` | 5-axis hard critic evaluation returning `(overall_pass, defect_codes)` |
| `RepairRouterProtocol` | `SurgicalRepairAdapter` | Deterministic defect-to-repair routing (blind seed reroll forbidden) |
| `BackendCompilerProtocol` | `BackendRegistry` dispatchers | Pure-stdlib ComfyUI API workflow JSON compilation |
| `WorldMemoryProtocol` | `WorldStateLedger` | Immutable anchor resolution + mutable per-block continuity checks |
| `StoryWriterProtocol` | `DeterministicCreativeWriter` / `OpenAICompatibleCreativeWriter` | Freeform prose drafting (`CreativeModelProfile`: `temp=0.90`, `top_p=0.92`, zero tool-calling/JSON constraint) |

## Zero-Third-Party Native In-Process 4-Stage Architecture

Default execution (`--execution-mode native`, `execution_mode="native_in_process"`) runs strictly in-process inside a single `VRAMStageGuard` lifecycle with **zero external daemons** (`external_daemons_called=0`). External Ollama, LM Studio, and ComfyUI HTTP endpoints are strictly opt-in legacy bridges (`--execution-mode external_legacy`, `allow_external_daemon=True`).

```text
+-----------------------------------------------------------------------+
| Stage 0  In-Process Creative GGUF (`native_llm.py`)                   |
|          NativeLocalCreativeWriter (llama_cpp / transformers GGUF     |
|          or deterministic fallback; temp=0.90, top_p=0.92, no tools)  |
|          -> compile_director_ir (StoryRoom -> ShotDirector -> G6)     |
|          -> unload() + gc.collect() + empty_cache()                   |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| Stage 1  Native In-Process Keyframe (`native_engine.py`)              |
|          Style-grounded keyframe spec (zero ComfyUI HTTP)             |
|          -> unload() + zero-residual VRAM check                       |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| Stage 2  Native AV Stream (`native_av_ops.py`)                        |
|          LayerStreamBudgetPlanner (8/16/24 GB resident vs mmap)       |
|          + NativePrefixMaskSchedule (39f cosine feather, 65 ticks)    |
|          + SinkFrameRoPEPhaseShift + MOSAICacheScheduler              |
|          -> unload() + zero-residual VRAM check                       |
+-----------------------------------------------------------------------+
                                  |
                                  v
+-----------------------------------------------------------------------+
| Stage 3  Audio Acting, Finishing & QA                                 |
|          CosyVoice3 / EmoPilot (synthetic/CC0 anchors only)           |
|          + chain_bridge RMS leveling (-2.5 dBFS pre-AAC ceiling)      |
|          + on-2s cadence + in-process spandrel 4K                     |
|          + motion_qa.parse_freezedetect_log(..., planned_holds=...)   |
+-----------------------------------------------------------------------+
```

## Soft-Craft Brain (`StoryRoom` -> `ShotDirector` -> `G6 StoryCritic`)

1. **Creative-vs-Code Decoupling (`CreativeModelProfile`)**: Local model discovery prioritizes literary/creative families (`gemma`, `qwen3`, `glm`, `mistral-nemo`, `deepseek-v3`, `llama-3.3`, `yi`) and deprioritizes coder/math/embed models. Prompts use lightweight headings parsed tolerantly instead of rigid JSON schemas.
2. **5-Step `StoryRoom` (`koma_h3/wish_brain/story_room.py`)**: Design -> Editorial Audit -> 4-stage Cognitive Reversal & Setup-Payoff -> Anti-AI Lint -> Brief Compression (`<= 30%` constraint density) across 6 wish-adaptive archetypes (`folklore_irony_satire`, `intimate_pov_micro_acting`, `absurd_workplace_inversion`, `optical_mystery_reversal`, `kinetic_chase_match_cut`, `tactile_object_subtext`).
3. **3-Plane `ShotDirector` (`koma_h3/wish_brain/shot_director.py`)**: Produces motivated shot scales, focal lengths, `MotionLexicon`-validated camera slugs, 3-plane staging (`fg`/`mid`/`bg` payoff), archetype-distinct `ColorScript` cues, and `planned_holds` windows passed to `motion_qa.parse_freezedetect_log`.
4. **Autonomous `G6 StoryCritic` (`koma_h3/critic/story_critic.py`)**: Checks wish fidelity (zero unprompted rain/umbrella/corridor leakage), single climax & causality, show-don't-tell subtext, shot variety, ColorScript contrast, and hold bounds, driving up to `max_rewrites=3` internal `ReFactor` reflection-rewrite loops with zero human pause.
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
  - `17k+5` @ 24 fps: `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream` (aligned natively inside `compile_director_ir`).
  - `4n+1` @ 16 fps: `wan22_apache`, `longlive_v2_apache` (aligned natively inside `compile_director_ir`; no `17k+5` leak).
  - `exact_fps` @ 24 fps: `code_render_spec` (`round(duration_s * fps)` in isolated `code_render_isolated` domain; rejected if targeted at `raster_only`).
- **Master clock (`MasterClock`)**:
  - `source`: `"voice_first" | "beat_grid" | "duration_budget"`.
  - `audio_peak_ceiling_dbtp`: `-2.0` dBTP default ceiling.
  - `cross_block_rms_tolerance_db`: `2.5` dB adjacent-block tolerance; `chain_bridge.match_block_audio_rms` trims active blocks toward `-18.0` dBFS within `max_gain_db=10.0` while skipping silence safely.
- **Style contract (`StyleContract`)**:
  - `focal_mm=28`, `key_temp_k=5600`, `rim_temp_k=4200`, `spring_damping_ratio=0.72`, `hero_min_px_1080p=220`, `max_border_luma=215.0`, `max_same_gag_count=2`, `clean_first_frame_no_text=True`, `draft_resolution=(832, 480)`, `hero_resolution=(3840, 2160)`.
- **World continuity (`WorldStateLedger`)**:
  - Carries forward `lighting_state`, `prop_states`, `character_marks_or_injuries`, `palette_drain_or_weather`, and `active_location`.
  - Changing/clearing marks or injuries requires `revert:`; switching `active_location` requires `cut_location:`; changing lighting, weather, or established prop states requires `revert:` or `cut_location:`.
- **Voice anchor guard (`acting_router`)**:
  - `require_synthetic_or_cc0_anchor=True` rejects biometric or personal voice-cloning tags with `ValueError`.

## ComfyUI Node Sync Points

Graph builders isolate external custom-node class names as top-level module constants aligned with live `ComfyUI v0.49.0` `/object_info` probes:

- `koma_h3/runtime/pi_h3_graph.py`: `ModelSamplingPiFlow`, `pi-Flow Scheduler` (`max_raw_t=1.0`, `final_step_size_scale=0.5`), `BlockSparseAttention` (`selection="spark-attn"`), and `DWD Decode` (no 3D video VAE decode; ComfyUI `>= 0.45.0` / Spark-Attn `>= 0.48.0`).
- `koma_h3/runtime/prefix_stream_graph.py`: `MiniMaxPrefixCacheConfig` (`continuation_frames="39"`, `spectral_clamp_strength`, `dit_feature_guard`, `ref_lighting_balance`, `anchor_sink_mode`), `MiniMaxPrefixCacheApplier`, `MiniMaxLoadLatent`, `MiniMaxContextAVVAEDecode`, and `MiniMaxTrimPrefixLatent`.

## Offline Verification

```powershell
$env:CUDA_VISIBLE_DEVICES="-1"
python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/wish.py --wish "做一个零AI味、赛璐璐手绘感、20秒雨夜反转日漫短片" --backend wan22_apache --apache-only --dry-run --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```
