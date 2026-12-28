# Beat Pop MV Demo (`Neon Arcade Rhythm Study`)

Clean-room, CPU-only offline demo generating a 16s `150 BPM` (`24 fps`, `384f`) Apache-2.0 production bundle (`wan22_ti2v_5b` default) compatible with `presets/beat_pop_mv_v1/preset.json` and `scripts/open_koma_qa.py`.

Zero model weights, zero external downloads, zero top-level NumPy/Torch/CV2 imports. Note: the default demo checks the pure `Apache-2.0` video backbone (`wan22_ti2v_5b`), while the `bgm_optional_music_bed` session stage label references an optional external upstream audio checkpoint (`ACE-Step 1.5 Turbo`, see [`integrations/comfyui_copyleft_bridge/bridge_manifest.json`](../../../integrations/comfyui_copyleft_bridge/bridge_manifest.json)).

## Offline Commands

Verify the full planning, `tome`/hitstop, `cel_cas_only`, ducking envelope, and audio continuity self-test:

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B examples/demos/beat_pop_mv_demo/build_demo.py --verify-only --json
```

Regenerate `production_bundle.json`:

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B examples/demos/beat_pop_mv_demo/build_demo.py --out examples/demos/beat_pop_mv_demo --json
```

Validate the saved bundle against the Apache-2.0 preset pack:

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --bundle examples/demos/beat_pop_mv_demo/production_bundle.json --preset presets/beat_pop_mv_v1/preset.json --apache-only --json
```

Optional regional opt-in preview (`minimax_h3_a2`, `<Picture 1..N>` markers; blocked under `--apache-only`, requires explicit permitted `--region` and writes `production_bundle.h3_opt_in.json` without overwriting `production_bundle.json`):

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B examples/demos/beat_pop_mv_demo/build_demo.py --h3-opt-in --region CN --verify-only --json
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B examples/demos/beat_pop_mv_demo/build_demo.py --h3-opt-in --region CN --out examples/demos/beat_pop_mv_demo --json
```
