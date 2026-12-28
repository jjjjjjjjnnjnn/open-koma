# Director Methodology Fusion (Phase 6)

This document maps public cinema directing craft notes and permissive 3D/camera research contracts onto deterministic, pure-stdlib `open-koma` APIs. All modules under `koma_h3/` are written clean-room under Apache-2.0 with zero top-level GPU or array dependencies.

## 1. Module & Preset Mapping

| Concern | `open-koma` Implementation | What It Enforces |
| :--- | :--- | :--- |
| 2.5D painterly NPR medium lock | `STYLE_PRESETS["painterly_npr_25d"]` in `koma_h3/v3/ir/shot_graph_v3.py` | Angular sculptural planes, rough oil/gouache impasto matte texture, warm/cool rim polarity, neutral color-reflector matte wardrobe |
| Metaphor arc & persistence | `MetaphorArcSpec`, `audit_metaphor_emotional_arc()` in `koma_h3/v3/design/director_one_take.py` | Single object metaphor (`feeling`, `object_metaphor`, `transformation_beat`), cold-to-warm hex polarity shift, mirrored opening/ending location callback, persistent state carry-forward until `resolved_at_shot_id`, non-essential filler pruning candidates |
| Multi-panel storyboard grid | `StoryboardGridSpec`, `build_and_audit_storyboard_grid()` in `koma_h3/v3/design/director_one_take.py` | `2x2`, `3x2`, and `3x3` layouts; `hard_cut_head_trim` (`hard_cut_at_0s=True`, `trim_head_frames >= 1`); `forbid_grid_lines_in_output=True`; `1..N` ordering; anchor consistency; resolution-dilution warning for `>4` panels below `2048 px` |
| One-take visual anchors | `OneTakeAnchorSpec`, `audit_one_take_transition_plan()` in `koma_h3/v3/design/director_one_take.py` | Requires all 3 anchors (`shared_backdrop_or_void`, `continuous_motion_vector`, `particle_wipe_mask`) and rejects `allow_dissolve=True` |
| 4-part long-take prompt | `DirectorPromptSections`, `compile_director_long_take_prompt()` in `koma_h3/v3/design/director_one_take.py` | Anti-plastic texture placed first, explicit camera trajectory vector, unmotivated `360°` orbit detection plus `"No 360-degree orbits."` guard, optional multi-speaker lip isolation (`"Only the speaking character moves their lips."`), duration compression ratio `[1.0, 1.25]` (`<0.5` or `>1.25` fails), `standard` vs `dense_sakuga` density checks |
| Same-prompt style bakeoff | `StyleBakeoffEntry`, `score_style_bakeoff_matrix()` in `koma_h3/v3/design/director_one_take.py` | Deterministic 6-axis ranking (`perspective_boldness`, `sculptural_planes`, `texture_authenticity`, `silhouette_separation`, `lighting_polarity`, `negative_space`) across identical `prompt_id` values |
| 3D previz & VCU contract | `CameraTrackSpec`, `PrevizRenderPassSpec`, `VcuBindingSpec`, `audit_previz_3d_contract()` in `koma_h3/v3/design/previz_3d_contract.py` | Coordinate frame enum (`opencv_rdf`, `opengl_rub`, `blender_zup`), normalized intrinsics, FOV lock drift check, `4x4 c2w` orthonormality and `det(R) ~ +1`, decoupled `camera_motion` vs `object_trajectories`, `lighting_diagnostic` isolation from final composites, `RGB=(127, 127, 127)` missing fill, `src_mask`, `<= 5.0s` chunk bound, `firstclip_anchor_uri`, `480p -> 1080p` locked upscale check |
| Acoustic vacuum & J-cut mix | `koma_h3/v3/audio/comedy_mix_spec.py` (existing) | Reused as-is (`MaDropPocketSpec`, `JlCutBridgeSpec`, `FoleyMassCueSpec`); new preset records `audio_vacuum_db_range: [-40, -20]` and `delayed_sub_bass_offset_s: 0.35` |
| Beat-cut & `tome` timing | `koma_h3/v3/design/tome_and_beat_cut.py` (existing) | Reused as-is (`plan_beat_synced_mv_cuts`, `audit_tome_and_hitstop_craft`) |
| Declarative preset | `presets/painterly_npr_one_take_v1/preset.json` | Apache-2.0 (`wan22_ti2v_5b` default), zero bundled weights/frames/fonts, verified RTX 5060 8 GB and Colab L4 22 GB VRAM tables |

## 2. Offline Verification CLI

Validate a preset and a director/previz JSON bundle without any GPU:

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --preset presets/painterly_npr_one_take_v1/preset.json \
  --apache-only --json

CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py \
  --director-plan path/to/director_plan.json --json
```

`--director-plan` accepts any non-empty subset of: `metaphor_arc`, `storyboard_grid`, `one_take_transitions`, `director_prompt`, `style_bakeoff`, `previz_3d`. Empty plans, non-finite JSON (`NaN`/`Infinity`), BOM/CRLF files, and PII home paths fail closed with exit code `1`.

Run the deterministic regression suite (now 21 defect classes + 21 clean controls):

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py --json
```

## 3. Clean-Room & License Isolation

- **Permissive references (`PERMISSIVE_OK`)**: VCU gray-fill/mask conditioning (`ali-vilab/VACE`, Apache-2.0), `4x4 c2w` camera poses (`KlingAIResearch/ReCamMaster`, MIT), normalized intrinsics (`hehao13/CameraCtrl`, Apache-2.0), decoupled camera/object motion (`TencentARC/MotionCtrl`, Apache-2.0), and state-ledger workflows (`HKUDS/ViMax`, MIT; `HITsz-TMG/VideoClaw`, MIT).
- **Isolated ideas only (`D4_IDEAS_ONLY`)**: non-commercial or unlicensed repositories (`kling45-anime-director`, `In-Context-LoRA`, `MovieAgent`, `Anim-Director`, `Director3D`) contribute zero code, weights, or prompt templates.
- **Region policy**: unchanged from `745ec4f`. If running opt-in regional community backends outside `--apache-only`, pass an explicit permitted region code such as `--region SG`.

## 4. Scope & Limitations

- All Phase 6 checks run offline on CPU against declarative JSON specs and deterministic Python math. They do not call diffusion backends or judge final rendered pixels directly.
- Image/video perceptual quality still depends on the target checkpoint and local/cloud inference verification.
- `style_bakeoff` ranks human- or critic-supplied `[0, 10]` scores; it does not auto-score images itself.
