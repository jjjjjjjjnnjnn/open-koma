# Draft: X Thread (`x`)

> **Verified media checklist** (attach directly via web composer):
> - Post 1: `docs/images/hero-live-demo.webp` (`1280x720`, `106f @ 12fps`, `8.80s`, `4.503 MiB`: 4 golden-hour cuts + 4 pure-local RTX 5060 8 GB cel-comedy cuts)
> - Post 2: `docs/images/method.webp`
> - Post 4: `docs/images/gallery-05-local-zap-chain.webp` .. `gallery-08-local-boop-finale.webp` (or `docs/images/step04-4k-loupe.webp`)

**1/5 (Root)**
Local Wish-to-Video & Video Design harness for 8 GB GPUs.

`open-koma v0.6.0a0` (`Apache-2.0`, zero bundled weights, zero API rent): pure-stdlib shot graph, 6-stage Video Design contracts, 8-tool MCP server, and real-video/continuity QA gates.
Repo: https://github.com/jjjjjjjjnnjnn/open-koma
HF card: https://huggingface.co/JiajunRong/open-koma

**2/5**
Why split directing from pixel sampling?
- Closed APIs charge again when one prop flips, an axis jumps, or a shot turns into a slideshow
- `open-koma` retired all `30` legacy compat facades (`30 -> 0`; `v3_loc = 14,231 <= 14,250`, `legacy_loc = 49,625 <= 49,645`, `islands = 0`)
- New `koma_h3/v3/qa/`: `real_video_gate.py` (`2d4d1fb`, 6-DOF affine IRLS + EN/ZH negation-aware prompt compiler) & `continuity_edit_gate.py` (`9814979`, calibrated for `on-2s`/`on-3s` holds and `motivated_insert_cuts`)

**3/5**
Offline CPU verification (zero `torch`, zero GPU):
- `756/756` unit tests pass (`CUDA_VISIBLE_DEVICES=-1`)
- `koma-bench`: `13/13` defect detectors caught, `13/13` clean controls pass, `0` false rejects, `AWE = 0.0`
- `critic_fuzz`: `25/25` G1-G5 + `9/9` Wave D caught, `AWE = 0.0`
- Standalone validator: `scripts/open_koma_qa.py --provenance --edit-continuity --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json`

**4/5**
Pure-local RTX 5060 8 GB cel-comedy `v2` (`chibi-static-thor-v2`, `$0` Colab/API):
- `1920x1080`, `24fps`, `464f / 19.333s`, `final_luma = 0.000`, `0` internal jump cuts, `duration_cv = 0.4222`, `1` `0.92s` scene-break card
- `S01A->S01B` `Frame-0` chain seam `MAD = 8.198`; kitchen `S04->S05` `luma -0.83 / hist 0.989` & `S05->S06` `luma +7.35 / hist 0.976`
- `6/6` non-affine PASS, `6/6` sharpness PASS, `lap_var_ratio 1.04-1.70x`, `pure_black_edge = 0.07%`
- `-18.5 LUFS` / `LRA 9.0 LU` / `-1.6 dBTP`, `silence_lt36db = 33.68%`, `cut_cliff_fraction = 0.0`
(Historical `R32`/`R30`/`R28`/`R21-R23` benchmarks retained in `README.md`.)

**5/5**
Honest residuals & licenses:
- `hold >= 4f = 3.9%` (vs reference `30.9%`); `S01_continuous [74, 76]` zap-dash frames still trip `interior_locked_camera_jump_cut` (`30 -> 2`); `shot_acting` flags `on-2s` holds on `S01/S04/S06`; `S04` omits direct fridge impact-contact frame; `gallery-06` hair strand kisses top edge; `gallery-07` puffball covers face (intended gag).
- Code & CC0 plates (`method.webp`, `step01..04`, `gallery-01..04`): `Apache-2.0`. Row-2 previews (`gallery-05..08`) & fused local cuts are non-commercial community mascot fan-art, NOT re-licensed under `Apache-2.0`, excluded from wheels (`THIRD_PARTY_LICENSES.md` Sec. 6).
- Opt-in `MiniMax-H3` uses `MiniMax-H3 Community License` and is blocked under `--apache-only` and `EU/DE/UK/US/KR`.
Check offline: `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests`
