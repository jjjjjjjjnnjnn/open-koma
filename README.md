<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Local Wish-to-Video &amp; Video Design harness for 8 GB GPUs.</strong><br/>
  Pure-stdlib shot graph, 6-stage Video Design contracts, 8-tool MCP server, and adversarial critics. Apache-2.0, zero bundled weights, zero API rent.
</p>

<p align="center">
  <a href="#verified-benchmarks-and-honest-residuals">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma fused 8-cut showcase (1280x720, 106f @ 12fps, 8.80s): 4 golden-hour cuts (50f) + 4 pure-local RTX 5060 8 GB cel-comedy cuts (56f)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0a0-a65d37?style=flat-square" alt="Release v0.6.0a0"/></a>
  <a href="#verified-benchmarks-and-honest-residuals"><img src="https://img.shields.io/badge/CPU%20tests-784%2F784%20PASS-567846?style=flat-square" alt="CPU tests: 784/784 PASS"/></a>
  <a href="#verified-benchmarks-and-honest-residuals"><img src="https://img.shields.io/badge/koma--bench-18%2F18%20PASS-2f5d50?style=flat-square" alt="koma-bench: 18/18 PASS"/></a>
  <a href="#verified-benchmarks-and-honest-residuals"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="#maturity-license-and-region-policy"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
  <a href="#verified-benchmarks-and-honest-residuals"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060%20%2F%20L4-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060 / L4"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#why-open-koma">Compare</a> ·
  <a href="#architecture-and-6-stage-video-design-layer">Architecture</a> ·
  <a href="#60-second-offline-quickstart">Quickstart</a> ·
  <a href="#stdio-mcp-server-8-tools-and-nle-export">MCP &amp; NLE</a> ·
  <a href="#verified-benchmarks-and-honest-residuals">Benchmarks</a> ·
  <a href="#maturity-license-and-region-policy">License</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## Why `open-koma`

| Axis | Closed Video APIs | Manual 40-Node Graphs | `open-koma` (`v0.6.0a0`) |
| :--- | :--- | :--- | :--- |
| **Cost per 10 takes** | Billed per clip and retry | Electricity plus manual graph wiring | Electricity only; `Apache-2.0` kernel, zero weights bundled |
| **Fixing 1 bad frame, prop, or line** | Re-pay and hope the rest holds | Manual masks, swaps, and rewiring | `19` deterministic repair routes (`surgical_repair.py`) plus `v3/design/` pre-flight |
| **Directing, lighting & prop continuity** | Single-prompt lottery | Spreadsheets detached from the render graph | `ShotGraphV3`, `DramaArchitect`, `PropConservationLedger`, `RefBindingGuard`, `EndingBreathSpec` |
| **Lock-in & portability** | Quota limits and opaque weights | Brittle version-pinned node graphs | Pure-stdlib `stdio` MCP (`8` tools), `--apache-only`, fail-closed `EU/DE/UK/US/KR` guard |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 golden-hour rooftop and passing train" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 backlit over-shoulder turn" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 macro crimson bow and wind-swept hair" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K sunset smile close-up" width="24%"/></a>
</p>
<p align="center">
  <a href="docs/images/gallery-05-local-zap-chain.webp"><img src="docs/images/gallery-05-local-zap-chain.webp" alt="05 pure-local Frame-0-chained static zap (f86)" width="24%"/></a>
  <a href="docs/images/gallery-06-local-chase-rl.webp"><img src="docs/images/gallery-06-local-chase-rl.webp" alt="06 pure-local RIGHT-to-LEFT chase with yellow slipper (f180)" width="24%"/></a>
  <a href="docs/images/gallery-07-local-parry-afro.webp"><img src="docs/images/gallery-07-local-parry-afro.webp" alt="07 pure-local slipper parry cyan starburst afro gag (f262)" width="24%"/></a>
  <a href="docs/images/gallery-08-local-boop-finale.webp"><img src="docs/images/gallery-08-local-boop-finale.webp" alt="08 pure-local sunlit kitchen counter cheek boop smile (f426)" width="24%"/></a>
</p>
<p align="center">
  <sub>Row 1: original golden-hour plates (<code>gallery-01..04</code>). Row 2: pure-local RTX 5060 8 GB cel-comedy cuts (<code>gallery-05..08</code>, non-commercial community mascot fan-art previews, <strong>not</strong> re-licensed under <code>Apache-2.0</code>; see <a href="THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout"><code>THIRD_PARTY_LICENSES.md</code> Section 6</a>).</sub>
</p>

---

## Architecture and 6-Stage Video Design Layer

With `v0.5.9-dev0`, the base `v3` video chassis graduated after closing multi-character prompt-token, identity, and voice-lock bugs across a `28.96s` 1080p duel. `v0.5.10.dev0`–`v0.6.0a0` add the clean-room **Video Design Layer** (`koma_h3/v3/design/`, `koma_h3/v3/satsuei/cel_satsuei_v3.py`), retire all `30` legacy compat facades (`30 -> 0`), and ship real-video provenance & continuity QA gates (`koma_h3/v3/qa/`) with zero top-level heavy imports (`numpy` loaded lazily inside pixel checks).

### `v0.6.0a0` QA, Provenance & Preset Additions

- **`koma_h3/v3/qa/real_video_gate.py` (`2d4d1fb`)**: 6-DOF affine IRLS anti-slideshow gate, dual Gaussian anti-aliasing, provenance validation, and EN/ZH negation-aware anti-stiffness prompt compiler.
- **`koma_h3/v3/qa/continuity_edit_gate.py` (`9814979`)**: Cross-shot timeline, boundary, jump-cut, sharpness-step, and cut-audio continuity audits, calibrated for `on-2s`/`on-3s` held frames (`active_mads` baseline) and `motivated_insert_cuts`.
- **`koma-bench` (`18/18` PASS)**: `scripts/run_koma_bench.py` covers `6` core + `7` extended + `5` v0.6.1 defect detectors (`18/18` caught, `18/18` clean controls, `0` false rejects, `AWE = 0.0`).
- **Declarative presets & standalone QA CLI**: `4` zero-weight presets (`daily_comedy_cel_v1`, `yofukashi_night_v1`, `lofi_real_cel_v1`, `beat_pop_mv_v1`) validated via `scripts/open_koma_qa.py` (`--graph`, `--capsule`, `--preset`, `--provenance`, `--edit-continuity`, `--ledger`, `--audio-mix`, `--bundle`, `--apache-only`, `--json`).
- **Full 6-generation retrospective (Gaps 1–4 + community craft + Phase 5 shipped)**: [`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`](docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md) documents the RTX 5060 8 GB `chibi-static-thor-v2` recipe, calibrated `continuity_edit_gate.py`, `on-2s`-aware `shot_acting` (`audit_cel_ping_pong_vs_limited_cadence`), `ChainedWindowPlanner` (`<Picture 1..N>` + `/free` barrier + `validate_continuity_ledger`), `comedy_mix_spec.py`, localized seam `strip_width_px`/`roi_box` checks, `audit_motion_coupled_sharpness_drop`, `evaluate_cadence_against_plan`, `cel_cas_only=True`, `tome_and_beat_cut.py` (BPM beat-cut, `tome` hold, hitstop & WCAG `<= 3 Hz` flash guard), and `production_preflight.py`.
- **Fused hero & teaser**: `docs/images/hero-live-demo.webp` (`1280x720`, `106f @ 12fps`, `8.80s`, `4.503 MiB`) merges 4 golden-hour cuts (`50f`) + 4 local RTX 5060 cel-comedy cuts (`56f`); `promo_video/dist/open_koma_readme_teaser_12s.gif` (`640x360`, `120f`, `12.0s`, `2.677 MiB`) adds `34f` local comedy cuts while preserving original opening/golden-hour/end-card bytes.

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma end-to-end architecture diagram" width="100%"/>
</p>

1. **Brief & Capsule (`koma_h3/v3/design/capsule_recipe.py`)**: Serializes style, saturation, flatness, rim ratio, rhythm CV, and fade-to-black bounds into strict JSON (`allow_nan=False`) via `VideoDesignCapsule` and the calibrated `YOFUKASHI_NIGHT_CAPSULE` preset (`hsv_sat_p90 <= 0.65`, `flat >= 88%`, `backlit_to_lit_rim <= 0.55`).
2. **Story, Subtext & Prop Conservation (`koma_h3/v3/brain/`, `design/prop_ledger.py`)**: `QDCreativeBrain` and `DramaArchitect` enforce character voice separation (`>= 25 Hz` F0 gap), anti-epigram dialogue lint, and `Ma` silence pockets. `PropConservationLedger` catches count overflows, unacquired props, and exclusive-quantifier contradictions (for example `"last can"` followed by a second matching copy).
3. **Radio Edit & Continuity IR (`koma_h3/v3/ir/`, `engines/h3_adapter.py`)**: Compiles `ShotGraphV3`, `VisualStateHandover`, `VoiceIdentitySpec` (`0` biometric clones), and preserved MiniMax-H3 markers (`<Image 1..N>`, `<d>`, `</d>`, `<|cutoff|>`), with scale-coupled distance acoustics (`EWS/WS`, `OTS/MS`, `CU/ECU`).
4. **Anti-Halo Model Sheets & Directional Satsuei (`design/lighting_and_cel.py`, `satsuei/cel_satsuei_v3.py`)**: `RefSheetAntiHaloSpec` and `DirectionalLightingSpec` require flat diffuse neutral-gray character sheets and single-side motivated key lights. Pure-NumPy `cel_satsuei_v3.py` applies flat-plane speckle scrub, soft-knee HSV saturation capping, subtle colored lineart (`irotresu`), directional shadow falloff (`para`), and cosine fade-to-black.
5. **3-Plane Staging & Acting Guards (`design/composition_and_acting.py`, `continuity/`)**: Audits rule-of-thirds offsets, negative space (`>= 35%`), foreground over-shoulder depth separation, dynamic shot-duration rhythm (`duration_cv >= 0.25`), and bans unmotivated filler objects via Chekhov's Micro-Prop Ban (for example `"tiny pebble"`). `RefBindingGuard`, `IdentityGuard`, and `SceneFloorplanLock` protect multi-character shots alongside `Qwen2.5-Omni-7B` per-shot veto prompts.
6. **Hybrid Engines, Ending Breath & Repair (`engines/`, `critic/`)**: Runs `HyperFrames` native-4K HTML/SVG (`0 MiB VRAM`), MIT `LivePortrait` with `hysts/anime-face-detector-hrnetv2` 28-pt anime ROI (zero `insightface`), opt-in `H3` / `PrefixStream 39f`, and `EndingBreathSpec` (`0.8-1.2s` fade-to-black with `final_luma <= 12.0`).

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Shot graph &amp; 3-plane staging</strong><br/>
      <code>ShotGraphV3</code>, <code>QDCreativeBrain</code>, <code>17k+5</code>/<code>4n+1</code> timing grids, and motivated cuts split by <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Step 01 storyboard planning" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Critics &amp; 19-route repair</strong><br/>
      Pure-NumPy gates catch glare, halos, static freezes, axis flips, and prop leaks (<code>25/25</code> G1-G5 + <code>9/9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Step 02 critic catch and surgical repair" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-bed stems</strong><br/>
      Synthetic-only audition (<code>0</code> clones), scale-coupled acoustics, immutable <code>mx</code>/<code>amx</code> stems, and cosine-faded <em>Ma</em> silence pockets.<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Step 03 Voice-First casting and split-stem ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K upscale &amp; cel satsuei</strong><br/>
      In-process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>2.45x-3.64x</code> sharpness), speckle scrub, saturation cap, and <code>on-2s</code> cadence.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Step 04 Real-CUGAN 4K 1:1 loupe comparison" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 60-Second Offline Quickstart

Runs purely on CPU with zero GPU, zero model downloads, and zero external daemons:

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Verify environment (zero torch required)
open-koma doctor --json

# Plan and pause after draft under strict Apache-only EU policy
open-koma run "古天文台日晷悬案" \
  --profile local-8gb \
  --apache-only \
  --region DE \
  --pause-after-draft \
  --dry-run \
  --json

# Start the pure-stdlib stdio MCP server
open-koma mcp

# Run the offline CPU test suite, koma-bench, preset QA, and clean-room preflight audit
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```

`koma-wish` is an alias for `open-koma`. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full legacy CLI flag reference.

---

## `stdio` MCP Server (8 Tools) and NLE Export

`koma_h3/v3/mcp_server.py` (`448 LOC`, pure stdlib JSON-RPC `2.0`, protocol `2024-11-05`) rejects non-finite numbers, redacts local paths, caps request bytes (`8 MiB`), and enforces a deterministic O(N) JSON nesting guard (`MAX_JSON_DEPTH = 128`) before `json.loads` across Linux and Windows.

| MCP Tool | Purpose |
| :--- | :--- |
| `koma_wish_draft` | Compile a wish into a `ShotGraphV3` draft with license/region gating |
| `koma_inspect_graph` | Validate topology, playability lint, and contract hashes |
| `koma_patch_shot` | Patch whitelisted shot fields without rerolling unaffected shots |
| `koma_render_hero` | Plan or execute hero stage from checkpoint (`dry_run` supported) |
| `koma_job_submit` | Queue an async job inside `AsyncJobStore` |
| `koma_job_status` | Poll job state and PII-redacted `VideoReceipt` |
| `koma_draft_review_packet` | Assemble draft URI, physics report, and floorplan for VLM review |
| `koma_apply_critic_patch` | Apply validated critic JSON patches and emit diff + `VideoReceipt` |

**Timeline & NLE interchange**: `bridge_to_otio_shot_graph()` outputs OpenTimelineIO-compatible graph structures (`Apache-2.0`), and `koma_h3/v3/nle_jianying.py` provides an optional `pyJianYingDraft` (`Apache-2.0`) exporter plus offline JSON draft spec.

---

## Verified Benchmarks and Honest Residuals

| Run / Gate | Hardware / Mode | Verified Result | Honest Limits / Follow-Up |
| :--- | :--- | :--- | :--- |
| **`v0.6.0a0` + unreleased `v0.6.1` CPU suite** | CPU (`CUDA_VISIBLE_DEVICES=-1`) | **`784/784` PASS** (`230.853s`), `zero_trust --phase 3 --strict PASS` (`files=274, configs=6, total_loc=69399, active_errors=0`), `loc_ratchet --strict PASS` (`v3=15,685<=15,750`, `legacy=49,625<=49,645`, `facades=0`, `islands=0`), `koma-bench` **`18/18`** (`18/18` clean, `0` false rejects, `AWE=0.0`), `critic_fuzz AWE=0.0` (`25/25`, `wave_d=9/9`), `oss_preflight PASS` (`error_count=0`, `27` curated binaries, `14.457 MiB <= 18.000 MiB`) | Gaps 1–4 + community craft + Phase 5 shipped (`tome_and_beat_cut.py`, `production_preflight.py`, `--bundle`, `beat_pop_mv_v1`, `koma-bench 18/18`); package tag remains `0.6.0a0` |
| **Pure-local cel-comedy `v2` (`chibi-static-thor-v2`)** | RTX 5060 `8 GB` (`$0`, zero Colab/API) | `1920x1080`, `24fps`, `464f / 19.333s`, `final_luma=0.000`, `0` internal jump cuts, `duration_cv=0.4222`, `1` `0.92s` scene-break card, `S01A->S01B` `Frame-0` chain seam `MAD=8.198`, kitchen `S04->S05` `luma -0.83 / hist 0.989` & `S05->S06` `luma +7.35 / hist 0.976`, `lap_var_ratio 1.04-1.70x`, `pure_black_edge=0.07%`, `6/6` non-affine PASS, `6/6` sharpness PASS, `shot_acting` `3/6 -> 5/6`, `-18.5 LUFS` / `LRA 9.0 LU` / `-1.6 dBTP`, `silence_lt36db=33.68%`, `cut_cliff_fraction=0.0`, `open_koma_qa.py --provenance --edit-continuity` exit `0` | Honest residuals: `on-2s/3s` `hold>=4f=3.9%` (vs reference `30.9%`); `S01_continuous [74, 76]` zap-dash frames still trip `interior_locked_camera_jump_cut` (`30 -> 2` after calibration); `S04` retains `noisy_hold_judder` (`hold_noise=5.7968`); `S04` omits direct fridge impact-contact frame; `gallery-06` hair strand kisses top edge; `gallery-07` puffball covers face (intended gag) |
| **`R32` Wave 5 (`v0.5.9-dev0`)** | Colab L4 `22 GB` (deleted post-run) | `1920x1080`, `695f`, `28.958s`, `-15.5 LUFS / -1.4 dBTP`, `sharpness=0.5022`; `ref_binding 6/6`, `Qwen2.5-Omni-7B` veto `6/6` (headcount `2/2/2/1/2/2`, `trailing=False`), `sleeve_bleed_s06=0.0463`, `cuts 5/5`, `cons 4/4`, `frz=0.0s` all 6 shots, `47.0 Hz` synthetic F0 gap | 6 unrelaxed numeric flags (`on-2s` stutter on `S02/S04A/S04B`, `S06` ambient light-side, `Ma -33.36 dBFS`, `S06` border luma span `28.77`) plus 4 visual design items addressed by `v3/design/` (anti-halo sheet, speckle/sat cap, pebble ban, prop ledger, `0.9s` fade) |
| **`R30` Wave 3 (`0.5.7.dev0`)** | Colab L4 `22 GB` | Same-seed freeze cut **`-95%` (`2.458s -> 0.125s`)**; Draft-480p -> VLM patch -> `1920x1080` `313f`, `13.04s`, `-16.5 LUFS`, `PrefixStream 39f` `seam_mae=3.41` | `on-2s` cadence triggers strict `3.5x` judder warning |
| **`R28` Fusion W1 (`0.5.5.dev0`)** | Colab L4 `22 GB` | `3840x2160` 4K, `266f`, `11.08s`, **`12/12` gates PASS** (`S03 av=+0.624`, `S05 av=+0.727`, `hair_delta_e=0.0`, `hysts` 28-pt ROI) | Follow-up human inspection motivated Wave 2–5 motion/continuity checks |
| **`R21-R23` local 8 GB proofs** | RTX 5060 Laptop `8 GB` (`sm_120`) | `Wan2.2-TI2V-5B` GGUF in-process (`5,558-7,108 MiB`, `2.004x` step cache), `Real-CUGAN 4K` (`3840x2160`), `Qwen3-TTS` (`92.63`, `4/4` intel), `R23` Kuchipaku (`av_corr=0.690-0.778`, `383f` 4K) | `CosyVoice3` blocked on `torch==2.3.1+cu121`; local `ffmpeg` absent on default system PATH |

---

## Maturity, License, and Region Policy

- **Works out of the box (CPU, zero weights)**: `ShotGraphV3`, `QDCreativeBrain`, `DramaArchitect`, all 6 Video Design contracts + `cel_satsuei_v3.py`, `G1-G6` / Wave D critics, `19`-route repair planner, `stdio` MCP (`8` tools), `VIDEO.md` probe, and 4 original `Apache-2.0` templates (`examples/templates/01..04*.json`).
- **Requires user-fetched local/cloud weights & optional extras**: `native` (`torch`, `diffusers`, `spandrel`), `voice` (`voxcpm`, `qwen-tts`, `soundfile`), `audio` (`scipy`), `media` (`opencv-python-headless`, `Pillow`).
- **Zero bundled weights & zero `insightface`**: Core code, configs, schemas, tests, and original CC0 diagram plates (`method.webp`, `step01..04`, `gallery-01..04`) are `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Every `insightface` reference in `koma_h3/` is a runtime ban-guard; anime ROI uses MIT `hysts/anime-face-detector-hrnetv2`.
- **Demo showcase fan-art carveout**: Row-2 stills (`gallery-05..08`) and fused local cel-comedy cuts in `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` are non-commercial community mascot fan-art previews, **not** re-licensed under `Apache-2.0`, and excluded from Python wheels (`pyproject.toml` sets `include = ["koma_h3*"]` and excludes `docs*`). See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) Section 6.
- **Opt-in community backends**: `minimax_h3_*` is excluded under `--apache-only` and blocked fail-closed for `EU/DE/UK/US/KR` and unknown/empty regions. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) before downloading external weights.

---

## Citation

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Local Wish-to-Video and Video Design harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {0.6.0a0},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`ROADMAP.md`](ROADMAP.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
