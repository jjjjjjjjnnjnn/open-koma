---
license: apache-2.0
tags:
  - video-generation
  - anime
  - wish-to-video
  - video-design
  - 8gb-vram
  - mcp
  - director-harness
  - open-weight
language:
  - en
  - zh
  - de
  - ja
pipeline_tag: text-to-video
---

<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Local Wish-to-Video &amp; Video Design harness for 8 GB GPUs.</strong><br/>
  Pure-stdlib shot graph, 6-stage Video Design contracts, 8-tool MCP server, and fail-closed critics. Apache-2.0, zero bundled weights, zero API rent.
</p>

<p align="center">
  <a href="#verified-benchmarks-and-ci">
    <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/hero-live-demo.webp" alt="open-koma fused 8-cut showcase (1280x720, 106f @ 12fps, 8.80s): 4 golden-hour cuts (50f) + 4 pure-local RTX 5060 8 GB cel-comedy cuts (56f)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0a0-a65d37?style=flat-square" alt="Release v0.6.0a0"/></a>
  <a href="#verified-benchmarks-and-ci"><img src="https://img.shields.io/badge/CPU%20tests-784%2F784%20PASS-567846?style=flat-square" alt="CPU tests: 784/784 PASS"/></a>
  <a href="#verified-benchmarks-and-ci"><img src="https://img.shields.io/badge/koma--bench-18%2F18%20PASS-2f5d50?style=flat-square" alt="koma-bench: 18/18 PASS"/></a>
  <a href="#verified-benchmarks-and-ci"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
</p>

- **Code repository**: https://github.com/jjjjjjjjnnjnn/open-koma
- **Hugging Face repo**: https://huggingface.co/JiajunRong/open-koma
- **Weights bundled here**: **None (`0` bytes).** Source code, schemas, original CC0 plates, and offline tests only.

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/>
</p>
<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-05-local-zap-chain.webp" alt="05 pure-local Frame-0-chained static zap (f86)" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-06-local-chase-rl.webp" alt="06 pure-local RIGHT-to-LEFT chase with yellow slipper (f180)" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-07-local-parry-afro.webp" alt="07 pure-local slipper parry cyan starburst afro gag (f262)" width="24%"/>
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/gallery-08-local-boop-finale.webp" alt="08 pure-local sunlit kitchen counter cheek boop smile (f426)" width="24%"/>
</p>
<p align="center">
  <sub>Row 1: original golden-hour plates (<code>gallery-01..04</code>). Row 2: pure-local RTX 5060 8 GB cel-comedy cuts (<code>gallery-05..08</code>, non-commercial community mascot fan-art previews, <strong>not</strong> re-licensed under <code>Apache-2.0</code>; see <a href="https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout"><code>THIRD_PARTY_LICENSES.md</code> Section 6</a>).</sub>
</p>

## What Changed in `v0.6.0a0` + Unreleased `v0.6.1` Upgrades

- **Retired all 30 legacy compat facades (`30 -> 0`)**: Rewired `koma_h3/`, `scripts/`, and `tests/` directly to canonical modules, cutting `legacy_loc` to `49,625 <= 49,645` (`v3_loc = 15,685 <= 15,750`, `islands = 0`).
- **Unified `scripts/wish.py` onto `v3` by default (`--legacy` opt-in)**: `--wish` routes through `ModeAFunnelRunner` + `rehearse_shot_graph_pacing` (`execution_path="v3"`), enforcing Apache-2.0 (`wan22*`) gating under `--apache-only`.
- **`real_video_gate.py` (`2d4d1fb`) & `continuity_edit_gate.py` (`9814979`, `9be7c13`)**: Added 6-DOF affine IRLS anti-slideshow auditing, dual Gaussian anti-aliasing, EN/ZH negation-aware anti-stiffness prompt compilation, and cross-shot timeline/boundary/jump-cut/audio-cliff gates calibrated for `on-2s`/`on-3s` held frames (`active_mads`) and `motivated_insert_cuts`.
- **Unreleased `v0.6.1` Gaps 2–4, community craft & Phase 5 upgrades (`1e61dd6`, `8758263`, `06550b9`, plus Phase 5)**: Added `audit_cel_ping_pong_vs_limited_cadence()` (`chibi-static-thor-v2` `shot_acting` `3/6 -> 5/6`; `S04` `noisy_hold_judder` honestly retained), `ChainedWindowPlanner`, `koma_h3/v3/audio/comedy_mix_spec.py`, `audit_seam_sharpness_step()` ROI/strip scans, `audit_motion_coupled_sharpness_drop()`, `evaluate_cadence_against_plan()`, `build_halo_free_sharpen_filter(cel_cas_only=True)`, `koma_h3/v3/design/tome_and_beat_cut.py` (`plan_beat_synced_mv_cuts()`, `audit_tome_and_hitstop_craft()`), and pure-stdlib `koma_h3/v3/qa/production_preflight.py`.
- **`koma-bench` regression pack (`18/18` PASS)**: `benchmarks/koma_bench/` + `v061_fixtures.py` + `scripts/run_koma_bench.py` test `6` core + `7` extended + `5` v0.6.1 craft/continuity defect classes plus `18` clean controls (`caught=18/18`, `clean=18/18`, `false_rejects=0`, `AWE=0.0`).
- **Four declarative presets**: `presets/yofukashi_night_v1/preset.json`, `presets/daily_comedy_cel_v1/preset.json`, `presets/lofi_real_cel_v1/preset.json`, and `presets/beat_pop_mv_v1/preset.json` load via `VideoDesignCapsule.from_dict()` with zero weights/frames/fonts, `$0` pacing rehearsal metadata, ComfyUI compiler options, and verified RTX 5060 `sm_120` 8 GB & Colab L4 22 GB VRAM tables.
- **`open-koma-qa` validator & skill**: `scripts/open_koma_qa.py` (`--graph`, `--capsule`, `--preset`, `--provenance`, `--edit-continuity`, `--ledger`, `--audio-mix`, `--bundle`, `--apache-only`, `--json`) + [`docs/skills/open-koma-qa/SKILL.md`](https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/docs/skills/open-koma-qa/SKILL.md) for pluggable CI/pipeline gating (`0` pass / `1` fail).
- **6-generation retrospective**: [`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`](https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md) documents the pure-local RTX 5060 8 GB `chibi-static-thor-v2` recipe and all four shipped calibration/architecture upgrades (Gaps 1–4).
- **Fused hero & teaser**: `hero-live-demo.webp` (`1280x720`, `106f @ 12fps`, `8.80s`, `4.503 MiB`) merges 4 golden-hour cuts (`50f`) + 4 local cel-comedy cuts (`56f`); `promo_video/dist/open_koma_readme_teaser_12s.gif` (`640x360`, `120f`, `12.0s`, `2.677 MiB`) preserves original opening/golden-hour/end-card bytes and inserts `34f` local comedy cuts.

## What Changed in `v0.5.12-dev0` (includes `v0.5.11-dev0`)

<p align="center">
  <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/method.webp" alt="open-koma end-to-end architecture diagram" width="100%"/>
</p>

All new `koma_h3/v3/` modules keep zero top-level heavy imports (`numpy`, `torch`, `cv2`, `PIL`, `scipy`, `onnxruntime`, `insightface`).

- **Anti-slop design gates (`0.5.11.dev0`)**: `koma_h3/v3/design/anti_slop_gates.py`, `consistency_gates.py`, and `cadence_and_seam.py` add tail-braking detection (`last_1s / peak_1s < 0.55`, `intentional_ma_tome=True` exempt) plus `17k+5` grid overrun, prop subtraction, pure-black outline ratio cap (`<= 0.035`), centered-portrait bbox check, typed `MicroFeatureSpec`, `diff_bible_vs_storyboard()`, fail-closed `audit_keyframe_anchor_binding()`, compound-morph two-cut splitting, `classify_on_twos_cadence()`, and `audit_seam_sharpness_step()`. `release_audit_v3.py` closes the rigid cutout scale-drift loophole (`|fg-bg| >= 0.045`).
- **Executable trimmer & satsuei wiring (`0.5.12.dev0`)**: `koma_h3/v3/satsuei/clip_trimmer_v3.py` provides lazy-NumPy `trim_frames_numpy()`, `compute_movie_timescale()` (`lcm(48000, fps)`), and dry-run-default FFmpeg builders (`-protocol_whitelist file,pipe`, `-bf 0`, `-c copy` numeric concat). `nle_jianying.py` honors `trim_in_frames` / `trim_out_frames` and head/tail trim fallbacks. `cel_satsuei_v3.py` adds `compose_bg_rife_char_hold()`, `build_halo_free_sharpen_filter()`, `apply_low_strength_color_match(<=0.30)`, and `audit_ycbcr_color_burn()`.
- **Asset sheets, axis anchors & graph preflight**: `koma_h3/v3/design/asset_sheets.py` and `_pixel_common.py` add `BlockingSketchSpec` (rejects color-ref bleed), hero-only `ExpressionSheet2x3Spec`, standalone 16:9 neutral-gray `PropCardSpec`, non-overwrite `allocate_versioned_asset_id()`, and `ShotAxisAnchorSpec` (`hflip_recommended`). `SubtextDialogueTurn.target_cps_max` defaults to `5.0` (hard `8.0`). `run_graph_design_preflight()` is wired into `compiler.py`, `funnel.py`, and `mcp_server.py`, with MCP take contracts `koma_select_scene_take` and `koma_retry_scene` (`render=False`).
- **License-gated ComfyUI accel patcher**: `koma_h3/v3/engines/graph_accel_nodes.py` patches workflow JSON with `LiteCa bf16` (`K1`/`K3`), `FirstBlockCache` (`steps > 8`, skipped on `pi_h3_dwd`), `RefMod`, `H3_REF_IMAGE_SHORT_EDGE=768`, and `wan22_ti2v_5b` `NVFP4`. Under `--apache-only`, only `wan22*` is allowed. `h3_adapter.py` enforces `audio_exclusion_lock=True` while preserving `continuity_ambient_bed`.
- **Grammar-locked critic & GPU lease guard**: `koma_h3/v3/continuity/structured_critic_v3.py` emits strict JSON Schema (`additionalProperties: false`) and GBNF grammar locking `shot_id` to IR IDs, VRAM-tiered `select_critic_profile()` (`enable_thinking=False`, `mmproj_dtype="f16"`), fail-closed `parse_and_validate_critic_response()` (rejects `<think>` leaks, refusal prefixes including `"I cannot evaluate..."`, repetition loops, `null` types, and length overflows), and `ExclusiveGpuLeaseSpec` (single-engine lock, LLM VRAM yield/CPU fallback, Windows Shared GPU Memory spill guard). Adds `sm120_8gb_safe` and `l4_22gb_hero` runtime profiles.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Shot graph &amp; 3-plane staging</strong><br/>
      <code>ShotGraphV3</code>, <code>QDCreativeBrain</code>, <code>17k+5</code>/<code>4n+1</code> grids, and cuts split by <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Critics &amp; 19-route repair</strong><br/>
      Pure-NumPy gates catch glare, halos, freezes, axis flips, and prop leaks (<code>25/25</code> G1-G5 + <code>9/9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-bed stems</strong><br/>
      Synthetic-only audition (<code>0</code> clones), scale-coupled acoustics, immutable <code>mx</code>/<code>amx</code> stems, cosine <em>Ma</em> pockets.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K upscale &amp; cel satsuei</strong><br/>
      In-process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>2.45x-3.64x</code> sharpness), speckle scrub, saturation cap, <code>on-2s</code> cadence.<br/><br/>
      <img src="https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/>
    </td>
  </tr>
</table>

## Verified Benchmarks and CI

| Check | Result |
| :--- | :--- |
| **`v0.6.0a0` + unreleased `v0.6.1` offline CPU suite** | **`784/784` PASS** (`CUDA_VISIBLE_DEVICES=-1`), `zero_trust --phase 3 --strict PASS` (`files=274, configs=6, total_loc=69399, active_errors=0`), `loc_ratchet --strict PASS` (`v3=15,685<=15,750, legacy=49,625<=49,645, facades=0, islands=0, violations=0`), `oss_preflight --skip-tests PASS` (`file_count=492, error_count=0, curated=27 files / 14.457 MiB <= 18.000 MiB`), `koma-bench PASS` (`18/18` caught, `18/18` clean, `false_rejects=0`, `AWE=0.0`) |
| **Pure-local cel-comedy `v2` (`chibi-static-thor-v2`, RTX 5060 8 GB, `$0`)** | `1920x1080`, `24fps`, `464f / 19.333s`, `final_luma=0.000`, `0` internal jump cuts, `duration_cv=0.4222`, `1` `0.92s` scene-break card, `S01A->S01B` `Frame-0` chain seam `MAD=8.198`, kitchen `S04->S05` `luma -0.83 / hist 0.989` & `S05->S06` `luma +7.35 / hist 0.976`, `lap_var_ratio 1.04-1.70x`, `pure_black_edge=0.07%`, `6/6` non-affine PASS, `6/6` sharpness PASS, `shot_acting 5/6` PASS (`S04` `noisy_hold_judder` retained), `-18.5 LUFS / LRA 9.0 LU / -1.6 dBTP`, `silence_lt36db=33.68%`, `cut_cliff_fraction=0.0`, `open_koma_qa.py --provenance --edit-continuity` exit `0`. Residuals: `hold>=4f=3.9%` (vs ref `30.9%`), `S01_continuous [74, 76]` zap-dash frames (`30 -> 2`), `S04` omits direct fridge impact-contact frame, `gallery-06` hair strand kisses top edge, `gallery-07` puffball covers face (intended gag). |
| **`v0.5.12-dev0` CI (`51818565764`)** | **4/4 matrix PASS** (`ubuntu-latest` & `windows-latest` x Python `3.10`/`3.12`) |
| **RTX 5060 `sm_120` 8 GB local** | `ring3_sync`: `749.08 ms/step` (**`3.05x`** vs naive `2,284.90 ms`, `1.62x` vs exact, **`12.26 GiB`** peak WDDM RSS, `-34.9%` vs `full_pin_2slot`, `bitwise_equal=True`). `int8_convrot_fused` Video VAE (36-blk ViT): `116.54 ms/tile` median (**`2.83x`** vs `fp16_dequant`, **`-48.4%`** peak VRAM alloc at `2,471.86 MiB`, `62.02 dB` PSNR vs tensor peak). `LiteCa K3 bf16`: **`-93.73%`** history-cache VRAM (`541.5` vs `8,640.0 MiB`, `15.96x`, `cos=0.99503`). `BG-RIFE 2x + CharHold on-2s`: preserved **`0.250`** inner-character unique-step ratio at `48 fps`. |
| **`R32` Wave 5 (`v0.5.9-dev0`, Colab L4)** | `1920x1080`, `695f`, `28.958s`, `-15.5 LUFS / -1.4 dBTP`, `ref_binding 6/6`, `Qwen2.5-Omni-7B` veto `6/6` (headcount `2/2/2/1/2/2`), `sleeve_bleed_s06=0.0463`, `cuts 5/5`, `cons 4/4`, `frz=0.0s`, `47.0 Hz` synthetic F0 gap |
| **`R30` Wave 3 (`0.5.7.dev0`, Colab L4)** | Same-seed freeze cut `-95%` (`2.458s -> 0.125s`), `PrefixStream 39f` `seam_mae=3.41`, `1920x1080` `13.04s` |
| **`R28` Fusion W1 (`0.5.5.dev0`, Colab L4)** | `3840x2160` 4K, `266f`, `12/12` PASS (`S03 av=+0.624`, `S05 av=+0.727`, `hair_delta_e=0.0`) |

## Scope and Offline Check

- Out of the box (CPU, `numpy>=1.24` only): shot-graph planning, design preflight, trim/concat command builders, grammar-locked critic parsing, and MCP `stdio` server.
- Local GPU generation requires a separate ComfyUI/PyTorch runtime and user-supplied weights. `open-koma` ships zero model weights.

```bash
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests
python -X utf8 -B scripts/loc_ratchet_audit.py --strict
```

## License and Region Policy

- **Code, configs, schemas, tests, CC0 plates (`method.webp`, `step01..04`, `gallery-01..04`)**: `Apache-2.0`. Zero `insightface` runtime usage (anime ROI uses MIT `hysts/anime-face-detector-hrnetv2`).
- **Demo showcase fan-art carveout**: Row-2 stills (`gallery-05..08`) and fused local cel-comedy cuts inside `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` are non-commercial community mascot fan-art previews, **not** re-licensed under `Apache-2.0`, and excluded from Python wheels (`pyproject.toml` sets `include = ["koma_h3*"]`, excludes `docs*`). See [`THIRD_PARTY_LICENSES.md` Section 6](https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout).
- **Opt-in community backends**: `minimax_h3_*` is blocked under `--apache-only` and excluded for `EU/DE/UK/US/KR` and unknown/empty regions. See [THIRD_PARTY_LICENSES.md](https://github.com/jjjjjjjjnnjnn/open-koma/blob/main/THIRD_PARTY_LICENSES.md).
