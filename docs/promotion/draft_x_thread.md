# Draft: X Thread (`x`)

> **Verified media checklist** (attach directly via web composer; all return `HTTP 200 image/webp`):
> - Post 1: `docs/images/hero-live-demo.webp` (`https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/hero-live-demo.webp`)
> - Post 2: `docs/images/method.webp` (`https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/method.webp`)
> - Post 4: `docs/images/step04-4k-loupe.webp` (`https://huggingface.co/JiajunRong/open-koma/resolve/main/docs/images/step04-4k-loupe.webp`)

**1/5 (Root)**
Wish-to-Video, locally. Break closed-model paywalls.

One sentence in, directed shots out on your own 8 GB GPU — `open-koma v0.4.2` (`Apache-2.0`, zero weights bundled, zero per-reroll API rent).
Repo: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2
Live explorer: https://huggingface.co/spaces/JiajunRong/open-koma-demo

**2/5**
Why split directing from pixel sampling?
- Closed APIs charge again when one hairpin flips or a listener freezes
- `open-koma` runs 5-step `StoryRoom`, 3-plane `ShotDirector` (`DepthPlaneParallaxSpec`), 4 prompt dialects, and `19` deterministic repair routes (blind reroll disabled)
- Pure-stdlib `L0` contracts & Protocol DI keep `critic` decoupled from `harness`

**3/5**
Verification runs pure CPU (zero `torch`):
- `162/162` standalone tests pass (`349/349` upstream studio)
- Adversarial critic fuzzer: `25/25` G1-G5 + `9/9` Wave D exploits caught, `AWE = 0.0`, `0` false rejects
- New in `v0.4.2`: pure-NumPy WCAG `4.5:1` overlay contrast audit + `eval_flywheel` defect clustering & exact Cohen's kappa

**4/5**
Real RTX 5060 8 GB numbers (`fast_disk=False`, `LISTEN_8188=0`):
- `R17-001` zero-daemon Stage 3 (`0` HTTP/socket calls): `Qwen3-TTS` `4` lines (RMS `4.681->0.0 dB`, `-2.5578 dBTP`, `4,095.58 MiB`) + `spandrel` `Real-CUGAN 4K` `12f` (`58.432s`, `2,010.91 MiB`, `2.446x` vs bicubic 4K)
- `R12-001` `PrefixStream 39f`: seam luma `5.454 -> 0.810` (`-85.1%`)
- Skipped dead ends: `--fast-disk` (`3.7x` slower), `12-step CFG=1.0` (`-39.772 dBFS`)

**5/5**
Honest limits & licenses:
- `stage_2_av_diffusion` stays `plan_only` in `native` mode until `v0.5` (opt-in ComfyUI `external_legacy` renders DiT today).
- `CosyVoice3` is `BLOCKED_RUNTIME_DEP` (`torch==2.3.1+cu121`); `R15-001` hit `eff_dps=5.51`.
- Code: `Apache-2.0` (0 weights). External `MiniMax-H3` weights: `MiniMax-H3 Community License`.
Try without a GPU: `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v`
