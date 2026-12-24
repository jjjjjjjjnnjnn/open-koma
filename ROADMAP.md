# Roadmap

Status labels follow Claim-Evidence discipline: every completed entry cites verified local modules, releases, and test artifacts.

## v0.5.0.dev0 – v0.5.1.dev0 (Current Local Dev: Option C Phased Hybrid Strangler)

> Version deliberately reset from `1.0.0-rc2` back to `0.5.x.dev0` demo/dev series until new cross-genre 4K renders pass human visual and audio review. **Local commits only; no remote push or PyPI upload.**

- [x] **Phase 0 (`0.5.0.dev0`, local commit `47be8be`)**: Stop-bleed fixes for `R25-001` (story archetype/speaker guard, clean signage guard, prompt lint, `frame_count` route sync, silent-reaction hard mute to `-42.0 dBFS` warm room tone, `nvidia-smi` stage VRAM fallback, `attempt_gate_history`).
- [x] **Dual-GPU Phase 0 Baselines Verified**:
  - Local RTX 5060 8 GB (`R25-001-p0`): `4,288.3s` (`71.5 min`), `comfy_starts=1`, `LISTEN_8188=0`, GPU idle `514 MiB`, `7/7` keyframes `border=False`, silent blocks locked at `-42.0 dBFS` (`gain=0.0 dB`), `S04` mouth `r=0.618`, `S07` mouth `r=0.658` (ROI detached from lantern), `Real-CUGAN p1 fp16` `392f` in `651.98s` (`1.663 s/f`), `-15.4 LUFS / -1.5 dBTP`. Three retries (`937.1s`) were traced to two critic false positives (`S01` soup-splash burst `83.3 vs 24.0`, `S04/S07` uncompensated tail head-motion).
  - Cloud Colab NVIDIA L4 22 GB (`R25-001-p0-colab`): `1,622.41s` (`27.0 min`, zero OOM), `ACE-Step 1.5` `27.85s`, `NetaYumev4` `24.88 s/img` (`2.45x`), `MiniMax-H3 w6a8` 7 shots `757.89s` (`2.13x`, warm `69.0s` / `107.1s` at `95.3-96.6%` util), `Real-CUGAN tile=1024` `477f` in `184.58s` (`0.387 s/f`, `4.30x` vs local 5060 and `29.85x` vs `SeedVR2 3B int8` `11.554 s/f`). Honest caveat: L4 `S04/S07` lacked `VoxCPM2` audio-guide lock (`flow=0.10-0.13`, `mouth_av_r=-0.19/-0.27`).
- [x] **Phase 1 (`0.5.1.dev0`, local commit `ae23cf7`)**: Strangler core `koma_h3/v3/` (`11` modules, `2,018 LOC`, zero top-level heavy imports, zero `insightface`): `ShotGraphV3` IR, `capabilities.py` (`--apache-only` + `EU/DE/UK/US/KR` exclusions), native-4K `0 MiB VRAM` `HyperFrames` lane, MIT `liveportrait_silent` lane, `h3_adapter.py`, Tier-3 `anime_vfx_overlay.py`, and `HybridShotGraphCompiler` (`PaperContract` caching + `J/L-cut` spans). Verified `553/553` offline CPU tests (`170.293s`), `zero_trust_audit --phase 3 --strict PASS` (`active_errors=0`), `oss_preflight_audit PASS` (`AWE=0.0`, `exploits=25/25`), and dual cross-genre E2E (`DE --apache-only` zero H3 calls).

## Planned Phases (0.5.2.dev0 -> 0.6.0-alpha)

- [ ] **Phase 2A (`0.5.2.dev0`, 2–3 days)**: Clean-room v3 director IR contracts (`VisualStateHandover`, `VoiceIdentitySpec`, `keyframe_instant_prompt` vs `motion_process_prompt`, `ActionPhysicsSpec`, net-duration trim budget, `listener_silent_action`, `end_state_ongoing_motion`); strip internal paths/labels from `h3_adapter.py` + wire `extra_loras` into `fl2va`; fix 3 Phase 0 critic gaps (`silent_mouth_twitch` head-motion compensation, `lighting_pop_discontinuity` action-burst exemption, `border_guard` bright bottom-bar catch); run first live `HybridShotGraphCompiler` 4K render on Colab L4 with `VoxCPM2` audio-guide lock + `HyperFrames` + `DiegeticSignageSpec` + `Real-CUGAN tile=1024`.
- [ ] **Phase 2B (`0.5.3.dev0`, 3–4 days)**: Non-template 3-stage QD creative brain (`koma_h3/v3/brain/`), playable-script abstract-verb linter, live end-frame VLM `FrameStateReader`, layered surgical repair, and **Mode A** default two-stage funnel (`--draft -> --hero` automatically, optional `--pause-after-draft`). Verify 2 net-new unhardcoded genres end-to-end.
- [ ] **Phase 3 (`0.5.4.dev0`, 2–3 days)**: Strangler convergence (`56K -> 12-16K LOC` via LOC ratchet), lightweight `stdio MCP` plugin (`koma_wish_draft`, `koma_inspect_graph`, `koma_patch_shot`, `koma_render_hero`), 4 original Apache-2.0 templates under `examples/templates/`, and unified `--profile colab-l4 / local-8gb` runners.
- [ ] **Phase 4 (`0.6.0-alpha`, post human sign-off)**: Refresh 4-language GitHub/HuggingFace READMEs with real verified 4K multi-genre reels and dual-GPU benchmarks, then resume community outreach.

## v0.1.0 / v0.1.1 (Completed)
- [x] Standalone Apache-2.0 codebase (`open-koma`, CLI entrypoints `open-koma` and `koma-wish`) decoupled from private studio assets.
- [x] Zero-`torch` offline CPU suite: Wish-Brain, K=5 divergent blackboard, Director IR, conformal seed pruner with Clopper-Pearson audited stopping gate, CRC32 mmap Engram vault, 5-axis critic gates + adversarial fuzzer (`AWE == 0.0`).
- [x] Manifest schema `1.2` (`scripts/download_h3_models.py`): SHA-256 verified header specs for MiniMax-H3 Ref2VA 1A + SeedVR2-3B INT8 ConvRot + Real-CUGAN 2x + TAEH3 (weights fetched by users from upstream, zero bundled weights).
- [x] Dual-tier 4K upscaling workflow builders (`SeedVR2` 4K-Ultra Apache-2.0 & streaming tiled `Real-CUGAN` 4K-Fast MIT) + Satsuei post-polish & `-1.0 dBFS` audio limiter.
- [x] Real-anime acting grammar (`atomic 1.3-2.2s <|cutoff|> sub-shots`, listener reaction relay, KyoAni micro-acting beats, multi-view collage anchor spec, B&W impact frame budget).
- [x] Live RTX 5060 8 GB Wave 6/6B roofline & dual-4K A/B benchmarks verified (`arm_e_male_adr`: `463.78s` / `VRAM 7,570 MiB` / `RAM 31,738.68 MiB` / `peak=-4.602 dBFS`; `Real-CUGAN 4K`: `618.89s` / `VRAM 3,502 MiB`; `SeedVR2-3B INT8` scoped honestly to `16–24 GB+`; `on-2s`: `16.26 -> 12.0 eff_dps`).

## v0.2.0 (Completed)
- [x] Pluggable backend registry supporting `wan22_apache` (`4n+1`, 8 GB GGUF / 24 GB FP8 + voice-first ADR) alongside `minimax_h3` (`17k+5`, `MiniMax-H3 Community License`) via `koma_h3/runtime/backend_registry.py` and `koma_h3/runtime/wan_graph.py`.
- [x] Automated few-shot style LoRA dataset auditor and training recipe compiler (`koma_h3/models/style_lora_recipe.py`: `musubi_tuner`, `ai_toolkit`, `kohya_ss` across 8/16/24 GB tiers; `tests/test_style_lora_recipe.py`).
- [x] Pure-NumPy post-compositor FX layering engine (`koma_h3/runtime/compositor_fx.py`: `tokako_bloom`, `weather_particles`, `impact_flash`, `subtitle_cards`, border-luma `<= 215.0`).
- [x] Cross-language Wish-Brain regex, duration, and anti-cliche coverage across EN, DE, JA, and ZH (`koma_h3/wish_brain/intent_parser.py`, `tests/test_multilang_and_calibrator.py`).
- [x] Conformal calibration utility accepting user-supplied labeled clip JSONLs (`koma_h3/harness/conformal_calibrator.py`: split-conformal accept/abort quantiles + Clopper-Pearson UCBs).

## v0.3.0 – v0.4.3 (Completed)
- [x] Zero-daemon sequential 4-stage native runtime (`koma_h3/runtime/native_engine.py`, `native_vram_stage.py`, `native_av_ops.py`, `native_llm.py`, `native_executors.py`) with `VRAMStageGuard` peak-memory telemetry (`torch_allocated_peak_mib`, `torch_reserved_peak_mib`, `active_op_at_peak`).
- [x] Wan 2.2 preset split (`ti2v_5b` 48-channel `wan2.2_vae.safetensors` @ 24 fps vs `i2v_a14b` 16-channel `wan_2.1_vae.safetensors` @ 16 fps) with strict VAE pairing checks (`koma_h3/runtime/wan_graph.py`).
- [x] LTX-Video `8n+1` workflow compiler and opt-in registry entry (`koma_h3/runtime/ltx_graph.py`, `auto_eligible=False`), plus exact rational `BeatGridSpec` / `CutFramePlan` / OP blueprint planners (`koma_h3/runtime/chain_bridge.py`).
- [x] Native 2.5D parallax animator (`koma_h3/runtime/native_depth_parallax.py`, `on-2s` cadence), `FixedScheduleStepCache` residual reuse (`koma_h3/runtime/step_cache.py`), `CameraOpticsSpec` prompt clauses and anti-sheet-leak guard (`koma_h3/wish_brain/shot_director.py`), and `audit_camera_optics_parallax` (`koma_h3/critic/critic_gates.py`), verified by `tests/test_wave_f_community_and_native.py`.
- [x] Style LoRA audit distinction between flat blank frames and two-tone cel plates with `limited_palette_advisory` (`koma_h3/models/style_lora_recipe.py`).

## v0.4.4 (Completed: Wave G)
- [x] Stage 0 real local GGUF creative brain (`NativeLocalCreativeWriter` in `koma_h3/runtime/native_llm.py`, strictly local loading with zero external daemons).
- [x] Stage 1 native `diffusers` keyframe executor (`NativeDiffusersKeyframeExecutor` in `koma_h3/runtime/native_keyframe.py`): local cache and directory discovery (`local_files_only=True`), ColorScript / ShotDesign / optics / reference-sheet-guard prompt compilation with subtitles excluded, lazy `torch`/`diffusers` loading with `enable_model_cpu_offload()` and `vae.enable_tiling()`, honest `plan_only` / `blocked_dependency` / `executed_in_process` reports.
- [x] Autonomous Design-Then-Lock synthetic voice and scene audio designer (`koma_h3/audio_acting/`).
- [x] Resolution-relative optical zoom threshold in `audit_camera_optics_parallax` (`max(1.2, round(0.002 * max(H, W), 4))`), clearing the `R18-001` `factor=9` sub-pixel rounding false positive (`1.3301 px` at `1600 px`) while preserving `1.2 px` at `<= 600 px` and reporting `effective_max_zoom_differential_px`.

## v0.5.0 (Completed: Wave H)
- [x] Stage 2 in-process `diffusers` video DiT executor (`NativeDiffusersAVExecutor`, `Wan2.2-TI2V-5B` GGUF 48ch `z_dim` contract + opt-in `LTX-2` profile split, CPU-parked tiled VAE, `low_cpu_mem_usage=True`, `FixedScheduleStepCache` CFG branch isolation & MoE `expert_switch_step` reset, `VRAMStageGuard` planner/RSS/private-bytes/`cudaMemGetInfo` telemetry). Verified offline discovery (`blocked_dependency: no_local_video_model_found`, `0` downloads) in `R20-001`.
- [x] Voice-craft & Stage 0 fixes: text-layer spoken delivery rewriter, emotion arc smoother, 3-register synthetic anchor bank (`dna_hash`), 10-condition prosody regression matrix (`10/10`), `audit_speech_intelligibility`, ASCII audition WAV slugs (`spk_1e450418_take_01..03.wav`), speaker-role alignment (`"修表匠"`), and `offline_story=False` live scene-craft hook (`foley_count=4`, `ma_pocket_count=3`).
- [x] Community audits (`t/194294 #4`, `t/194350 #2/#3`, `t/192801 #5/#6`, `t/194351 #2/#3`), clean-room music energy/silence & upscale alignment checks, `studio_clean` shot mode, Lanczos anti-plastic blend, and `BoundedRepairExecutor` (`max_attempts_per_defect=2`, `max_total_repairs=4`).
- [x] Local zero-daemon offline verification (`R20-001`, `LISTEN_8188=0`, `urlopen=0`, `socket=0`, `biometric_clones=0`, `281/281` tests PASS, `AWE=0.0`).

## v0.6.0 (Completed: Wave I)
- [x] First real RTX 5060 8 GB in-process `Wan2.2-TI2V-5B-Q4_K_M.gguf` E2E proof (`R21-001`, `local_files_only=True`, `0` downloads): `512x288 x 17f` `stream=False` (`6,929.56 MiB`, `8.49 s/step`) vs `stream=True` (`7,108.77 MiB`, **`3.98 s/step`**, `2.13x` faster, byte-identical MP4), plus `832x480 x 17f` (`6,724.77 MiB`, `8.34 s/step`).
- [x] Director-craft & community audit upgrades: `manju-first-principles` 4 operators, `listener_id` boundary fix (`"迷路的黑猫"`), `Act2Cut` 3-layer prompt isolation + shot causal mask, kinetic action beats, `VIDEO.md` blueprint export, `LowRankModulationCache`, driver-first `VRAMStageGuard`, lip-sync cross-correlation lag offset, disagreement audit slice, and CI-lower-bound auto-reject gating.
- [x] Stage 3 Multi-Register SSR winner **`98.05/100`**, `naturalness=93.99/100`, calibrated intelligibility `4/4` PASS, real `ffmpeg` AAC mux (`post_aac_dbtp=-23.9 dBTP`), real 2-pass 4K `Real-CUGAN` (`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`), and local wheel packaging smoke check (no PyPI upload).

## v0.6.1 (Completed: Wave I.5)
- [x] OpenBMB/VoxCPM2 (`Apache-2.0`) pluggable 48 kHz Design-Then-Controllable-Lock voice backend + 9 Chinese dialects (`biometric_clones=0`, zero downloads, automatic `qwen3_tts` fallback).
- [x] `N20D3` two-stage latent-SR planner + `CodecOPSD` reference token pruning planner, `PropTurnaroundSpec`, `<=0.12` monumental scale ratio, Interactive-Lens camera grammar, optical HUD overlay, WCAG-safe `2..4f` graphic flash accents, `1.65s` vacuum-blast transition, hidden letterbox pixel auditor, still-frame triage funnel, 3-second kill layer diagnostic router, and lossless `avcC` Frame-0 poster prepend (`321/321` tests PASS, `AWE=0.0`).

## v1.0.0-rc1 (Completed: Wave J)
- [x] Packaged CLI (`koma_h3/cli.py`, `open-koma` / `koma-wish` console scripts, `--version`, offline `doctor [--json]`, clean wheel with zero `scripts/` entries) + Hardware Benchmark contribution guide & `good first issue` template.
- [x] Four real-hardware Wave J fixes verified on RTX 5060 8 GB (`R22-001`, 15/15 gates): `_StepCacheTransformerProxy` + `_PinnedExecDevicePipe`, cross-device `step_cache.py` `_align_like()`, real `WanImageToVideoPipeline` I2V with CPU-parked VAE encode, atomic `.pt` prompt-pair cache (`404.87s -> 0.52s`), `upscale_4k.py` static-frame tie-breaker (`0`), `story_room.py` alias/silent-beat parser (`live_local_writer`), and `VoxCPM2` `_generate` seed inspection.
- [x] Flagship `15.0s` 4K `Real-CUGAN` showreel (`3840x2160`, `360f`, `post_aac_dbtp=-2.4 dBTP`, `mean_corr=0.999306`, `letterbox passed=true`), `20`-step `StepCache` `2.004x` DiT speedup (`40/40` calls, `16` reuses), and `VoxCPM2` 48 kHz vs `Qwen3-TTS` 24 kHz A/B.
- [x] Packaged CLI, real-hardware StepCache/I2V fixes, and `R22-001` baseline benchmark.

## v1.0.0-rc2 (Current Pre-Release: Wave K)
- [x] Atomic 2D anime Kuchipaku lip-sync (`anime_kuchipaku.py`), anti-monotony/anti-reuse/frozen-mouth critics (`lip_and_freshness_audit.py`, `acting_dynamics.py`), multi-shot I2V anchor discipline, and `NativeFilmEngine.evaluate_multishot_release_gates`.
- [x] Emotion-disentangled voice acting (`VoxCPM2` per-line `(acting_ctrl)` + `K=3` retry vs `Qwen3-TTS` multi-register emotion anchor bank + leading breath trimmer).
- [x] 100% net-new `R23-001` *Midnight Pudding Heist* (`383f`, `15.96s`, `3840x2160` 4K, `0` recycled frames, `0` raw T2V, `3/3` lip-sync PASS, `3/3` voice arms `arc_pass=True`).
- [ ] *(Superseded by deliberate reset to `0.5.x.dev0` above — no `v1.0.0` GA or PyPI publication until new cross-genre 4K renders pass visual & audio sign-off.)*
