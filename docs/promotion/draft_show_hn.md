# Fact Sheet & Outline: Show HN (`ai_text_policy: forbidden`)

> **WARNING**: Hacker News forbids AI-generated or AI-polished submissions. Do NOT copy-paste this text. Write your final Show HN title, text, and comments manually from these verified facts.

## Suggested Title Direction (Write Yourself)
`Show HN: open-koma – Apache-2.0 local Wish-to-Video and Video Design harness for 8 GB GPUs`

## URL
`https://github.com/jjjjjjjjnnjnn/open-koma` (HF card: `https://huggingface.co/JiajunRong/open-koma`; live static demo: `https://huggingface.co/spaces/JiajunRong/open-koma-demo`)

## Verified Facts (Type in Your Own Words)
- **Hook**: Local Wish-to-Video and Video Design harness for 8 GB GPUs (`v0.6.0a0`, `Apache-2.0` code/configs/schemas/tests, zero bundled weights, zero API rent).
- **Architecture**: Pure-stdlib `ShotGraphV3`, 6-stage Video Design Layer (`koma_h3/v3/design/`, `cel_satsuei_v3.py`, `clip_trimmer_v3.py`), `stdio` MCP server (`8` tools, JSON-RPC `2.0`), declarative presets (`yofukashi_night_v1`, `daily_comedy_cel_v1`), and standalone QA CLI (`scripts/open_koma_qa.py`). All `30` legacy compat facades retired (`30 -> 0`, `v3_loc = 14,231 <= 14,250`, `legacy_loc = 49,625 <= 49,645`, `islands = 0`).
- **New `koma_h3/v3/qa/` gates**:
  - `real_video_gate.py` (`2d4d1fb`): 6-DOF affine IRLS anti-slideshow gate, dual Gaussian anti-aliasing, provenance checks, and EN/ZH negation-aware anti-stiffness prompt compiler.
  - `continuity_edit_gate.py` (`9814979`): cross-shot timeline, boundary, jump-cut, sharpness-step, and cut-audio continuity audits, calibrated for `on-2s`/`on-3s` held frames (`active_mads` baseline) and `motivated_insert_cuts`.
- **Offline CPU check (zero `torch`, zero GPU)**:
  - `756/756` unit tests pass (`CUDA_VISIBLE_DEVICES=-1`, `128.136s`).
  - `koma-bench`: `13/13` defect detectors caught (`6` core + `7` extended), `13/13` clean controls pass, `0` false rejects, `AWE = 0.0`.
  - `critic_fuzz`: `25/25` G1-G5 + `9/9` Wave D exploits caught, `AWE = 0.0`, `0` false rejects.
  - `zero_trust --phase 3 --strict PASS` (`files=269, configs=6, total_loc=67864, active_errors=0`); `oss_preflight PASS` (`error_count=0`, `27` curated binaries, `14.457 MiB <= 18.000 MiB`).
- **Pure-local RTX 5060 8 GB cel-comedy `v2` (`chibi-static-thor-v2`, `$0` Colab/API)**:
  - `1920x1080`, `24fps`, `464f / 19.333s`, `final_luma = 0.000`, `0` internal jump cuts, `duration_cv = 0.4222`, `1` `0.92s` scene-break card, `S01A->S01B` `Frame-0` chain seam `MAD = 8.198`, kitchen `S04->S05` `luma -0.83 / hist 0.989` & `S05->S06` `luma +7.35 / hist 0.976`, `lap_var_ratio 1.04-1.70x`, `pure_black_edge = 0.07%`, `6/6` non-affine PASS, `6/6` sharpness PASS, `-18.5 LUFS` / `LRA 9.0 LU` / `-1.6 dBTP`, `silence_lt36db = 33.68%`, `cut_cliff_fraction = 0.0`, `open_koma_qa.py --provenance --edit-continuity` exit `0`.
  - Historical `R32` (`v0.5.9-dev0`, `28.958s`, `ref_binding 6/6`, `Qwen2.5-Omni-7B 6/6`), `R30` (`-95%` freeze), `R28` (`12/12` 4K), and `R21-R23` local 8 GB proofs remain in `README.md`.
- **Honest residuals & roadmap (`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`)**:
  - `on-2s/3s` `hold >= 4f = 3.9%` (vs hand-crafted reference `30.9%`).
  - `S01_continuous [74, 76]` zap-dash frames still trip `interior_locked_camera_jump_cut` (dropped `30 -> 2` after calibration).
  - `shot_acting` still flags `on-2s` holds on `S01/S04/S06`; `S04` omits direct fridge impact-contact frame; `gallery-06` hair strand kisses top edge; `gallery-07` puffball covers face (intended gag).
  - `v0.6.1` plans `on-2s`-aware `shot_acting`, `ChainedWindowPlanner`, single-GPU `/free` orchestrator, ComfyUI `<Picture 1..N>` adapter, and declarative audio ducking linter.
- **License & region boundary**:
  - Core code, configs, schemas, tests, and CC0 plates (`method.webp`, `step01..04`, `gallery-01..04`): `Apache-2.0`. Zero `insightface` runtime usage.
  - Row-2 demo stills (`gallery-05..08`) and fused local cel-comedy cuts inside `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` depict non-commercial community mascot fan-art previews, are **not** re-licensed under `Apache-2.0`, and are excluded from Python wheels (`THIRD_PARTY_LICENSES.md` Section 6).
  - External `MiniMax-H3` weights stay under `MiniMax-H3 Community License` and are blocked under `--apache-only` and `EU/DE/UK/US/KR` (plus unknown/empty regions); `ACE-Step 1.5 Turbo` uses upstream terms; `Real-CUGAN 2x` is `MIT`.
- **Zero-GPU commands**:
  - `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests`
  - `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py`
  - `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json`
