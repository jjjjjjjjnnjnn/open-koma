# Phase 9: Clip Harvesting, pyJianYingDraft 0.3.x & 60fps EDL Pipe

Phase 9 adds clean-room micro-slice harvesting for AI video outputs, upgrades the offline JianYing exporter for `pyJianYingDraft 0.3.x` compatibility, extends `beat_fx_compositor_v3` with exact frame-coverage checks and a deadlock-safe raw `bgr24` FFmpeg pipe, and adds pure-NumPy chorus/rise audio detectors. All `koma_h3/v3/` modules stay Apache-2.0 with zero heavy top-level imports.

## 1. License & Clean-Room Boundaries

| Reference | License | Status in `open-koma` |
| :--- | :--- | :--- |
| `GuanYixuan/pyJianYingDraft` `0.3.1` | Apache-2.0 | Optional runtime exporter target in `koma_h3/v3/nle_jianying.py` (graceful offline JSON fallback when absent) |
| `beat-montage` / `beat-sync-edit` patterns | MIT | Clean-room design reference for anti-grain moment slicing, peak alignment, and `pin`/`exclude`/`lead_s` planning |
| `jianying-autoedit-mcp` | GPL-3.0 | Quarantined (`D4_IDEAS_ONLY`): zero code, prompt, or asset imported or copied |

## 2. New & Upgraded APIs

- **`koma_h3/v3/nle_jianying.py`**: `build_jianying_draft_spec` preserves optional `media_path`, `audio_path`, `bgm_path`, `speed`, `zoom_start`, `zoom_end`, `transition`, and `source_duration_us` with strict non-bool positive/non-negative validation. `_write_pyjianying` detects `pyJianYingDraft 0.3.x` (`DraftFolder.create_draft(...) -> ScriptFile`, `VideoMaterial`/`AudioMaterial`, `source_timerange`, `speed=None` auto-retiming, `uniform_scale` keyframes, non-VIP transitions, `script.save()`, `draft_meta_info.json` patching) while keeping mock and offline JSON fallback parity.
- **`koma_h3/v3/satsuei/clip_harvester_v3.py`**: `KeyMomentSpec`, `harvest_ai_clip_moments` (9x9-blurred anti-grain motion & brightness scoring, internal cut splitting, trailing blackout/whip-blur/braking-stall trim, RGB signature vector), and `plan_harvested_edl` (energy-tier & match-cut assignment, peak alignment, `pin`/`exclude`/`lead_s`, host-boundary snapping, `max_recycle_ratio` gate).
- **`koma_h3/v3/satsuei/beat_fx_compositor_v3.py`**: optional `zoom_start`, `zoom_end`, `center_x`, `center_y`, `bump_at_s`, `bump_zoom`, `vignette`, and `tail_fade_s` on `BeatFxShotSpec` / `render_beat_fx_shot`; `validate_edl_frame_coverage` (gap-free, overlap-free integer frame audit); `build_ffmpeg_bgr24_pipe_command` and `render_edl_to_mp4_pipe` (temp-file stderr draining to avoid Windows `stderr=PIPE` deadlocks; no `blend`/`overlay`/`zoompan` filter graphs).
- **`koma_h3/v3/audio/beat_energy_v3.py`**: `find_top_chorus_windows` (non-overlapping RMS highlight windows via cumulative sum of squares), `detect_buildup_to_drop_rises` (forward 1s vs trailing 3s RMS surge peaks), and `build_half_beat_grid` (strictly increasing full + midpoint half-beat timestamps).

## 3. Offline Verification

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest tests.test_phase9_clip_harvester_jianying_and_audio
```
