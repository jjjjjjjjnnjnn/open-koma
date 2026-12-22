# Drafts: Reddit (`r/ComfyUI`, `r/StableDiffusion`, `r/LocalLLaMA`)

> **ANTI-REMOVAL GATES (READ BEFORE POSTING)**:
> 1. **`r/LocalLLaMA` karma gate**: Hold **`>= 5` comment karma earned inside `r/LocalLLaMA`** via helpful technical comments before submitting.
> 2. **Natural-voice check**: Rewrite in your own phrasing, vary sentence length, and drop symmetrical bullet lists.
> 3. **Subreddit pacing**: Check sidebar flair & self-promo rules first; **never** cross-post the same body across two subreddits on the same day; wait `>= 7` days between posts; if filtered (`removed_by_category`), do **not** delete and repost.

---

## Subreddit A: `r/ComfyUI` (8 GB workflow + Protocol Stage 3)

**Title**: `Separated directing/QA from ComfyUI and got zero-daemon Stage 3 (Qwen3-TTS + spandrel 4K) running on an 8 GB laptop (open-koma v0.4.2, Apache-2.0)`

**Body outline (rewrite in personal voice)**:
I split directing, critic checks, and targeted repair out of ComfyUI into an Apache-2.0 Python package (`open-koma v0.4.2`, code only, zero weights): https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2 (static explorer: https://huggingface.co/spaces/JiajunRong/open-koma-demo).

A few concrete findings from testing on an RTX 5060 8 GB laptop (`sm_120`, 32 GB RAM):
- `cmeka/SeedVR2-GGUF` fails in `ComfyUI-GGUF` because `IMG_ARCH_LIST` lacks `seedvr`/NaDiT; native `Comfy-Org/SeedVR2` `seedvr2_3b_int8_convrot.safetensors` loads via `UNETLoader` + `comfy_extras/nodes_seedvr.py` (`SeedVR2TemporalChunk` `4n+1`). On 8 GB it still took `7,837 MiB` and `>420s` per `17f`, so I route 8 GB to `Real-CUGAN 4K` and keep `SeedVR2` for `16-24 GB+`.
- In `v0.4.2`, Stage 3 runs with zero HTTP daemons via typed Protocol executors (`R17-001`, `urlopen=0`, `socket=0`, `LISTEN_8188=0`): `Qwen3-TTS-1.7B-VoiceDesign` (`4` lines, RMS `4.681 -> 0.0 dB`, `-2.5578 dBTP`, `4,095.58 MiB`) and `spandrel` `2xHFA2kReal-CUGAN` (`12f` `3840x2160` in `58.432s`, `2,010.91 MiB`, `2.446x` Laplacian sharpness vs bicubic 4K). Notice the offline `Qwen3-TTS` quirk too: `fix_mistral_regex` pings HF Hub even with `HF_HUB_OFFLINE=1` unless you resolve the snapshot path locally first.
- Two dead ends worth skipping: `--fast-disk` hit `148.2s/it` (`3.7x` slower), and `12-step` base at `CFG=1.0` collapsed audio (`rms=-39.772 dBFS`).

Being upfront about status: `stage_2_av_diffusion` is still `plan_only` in `native` mode (real DiT sampling still runs through opt-in ComfyUI `external_legacy` until `v0.5`). `162/162` offline CPU tests pass (`AWE=0.0`), and `MiniMax-H3` weights stay under their own Community License.

---

## Subreddit B: `r/StableDiffusion` (Anime lineart, motion density & zero-gacha repair)

**Title**: `Why I stopped blind-rerolling anime video clips: 19 surgical repair routes + honest 8 GB motion-density notes (open-koma v0.4.2)`

**Body outline**:
- Lead with concrete failures: flipped hairpins, frozen secondary listener, shadow pops, white-border blowout from negative vignette tokens, and `eff_dps=5.51` stillness on locked woodblock framing (`R15-001`).
- Show how `1.3-2.2s <|cutoff|>` sub-shots, `plan_motion_density_budget` (rejects Ken Burns zoom spoofs), `DepthPlaneParallaxSpec`, and pure-NumPy WCAG `4.5:1` overlay contrast auditing work on CPU (`162/162` pass, zero `torch`).
- Share `PrefixStream 39f` (`5.454 -> 0.810` raw seam luma, `-85.1%`) + `Real-CUGAN 4K` (`618.89s` full `124f`, `3,502 MiB`) + honest `BV1TsUHzjE4g` unseen-style LoRA gap.

---

## Subreddit C: `r/LocalLLaMA` (ONLY AFTER `>= 5` sub comment karma)

**Title**: `Built an Apache-2.0 CPU-only director harness with Protocol DI, conformal stopping, and Cohen's kappa critic calibration (zero top-level torch)`

**Body outline**:
- Systems angle: pure-stdlib `L0 contracts.py` (`StageExecutionReport`, `DefectTrace`, `TemporalGrid`, `DepthPlaneParallaxSpec`), zero upward `critic -> harness` imports, `VRAMStageGuard` 4-stage lifecycle, `eval_flywheel` defect clustering + exact Cohen's kappa, and `25/25` G1-G5 + `9/9` Wave D adversarial fuzzing (`AWE = 0.0`, `0` false rejects).
- Mention `R17-001` zero-daemon Stage 3 proof (`urlopen=0`, `socket=0`), honest `stage_2_av_diffusion: plan_only` boundary, and `162/162` tests (`CUDA_VISIBLE_DEVICES=-1`).
