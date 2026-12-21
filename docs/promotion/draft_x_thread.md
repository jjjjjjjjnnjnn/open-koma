# Draft: X Thread (`x`)

> **Posting note**: Attach media (`docs/images/hero-live-demo.webp`, `docs/images/method.webp`, or `docs/images/step04-4k-loupe.webp`) directly to the root post or verify each reply individually via the web composer so media doesn't attach to the wrong tweet. Link Release `v0.1.1`: `https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1`.

**1/5 (Root)**
Closed video APIs charge per roll and give you zero deterministic way to fix a flipped hairpin or a frozen listener.

Open-sourced `open-koma` v0.1.1 (`Apache-2.0`, code only, zero weights): a local wish-to-video director harness built for 8 GB laptops.
Your GPU, your director.
https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1

**2/5**
Instead of blind rerolling, it splits directing from pixel sampling:
- `K=5` divergent treatment planner + anti-cliché scoring
- `17k+5` frame blocks broken into `1.3-2.2s` `<|cutoff|>` sub-shots + listener reaction beats
- Defect-mapped repair router (blind reroll disabled)

**3/5**
Critic gates run pure NumPy (zero `torch`):
- PSNR/SSIM/flat-cel demoted to guardrails (never rank)
- 25 synthetic exploits + 6 benign controls: `AWE = 0.0`, `0` false rejects
- Split-conformal pruner wrapped in a Clopper-Pearson audited stopping gate (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`)

**4/5**
8 GB VRAM ComfyUI numbers (RTX 5060 Laptop, 32 GB RAM, `fast_disk=False`):
- `arm_e_male_adr` (`1024x576x124f @ 24fps`, 8-step Turbo + ADR): `463.78s` prompt / `491.64s` total, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB`, `ADR peak=-4.602 dBFS`
- `Real-CUGAN 4K` (`124f`): `618.89s`, `VRAM 3,502 MiB` (`14.63 MiB` output)
- `SeedVR2-3B INT8` (`17f` chunk): `VRAM 7,837 MiB`, `>420s` (so `16-24 GB+` tier)
- Skipped dead ends: `--fast-disk` (`148.2s/it`, `3.7x` slower), `12-step CFG=1.0` (`rms=-39.772 dBFS`)

**5/5**
Honest limits & licenses:
- `open-koma` code: `Apache-2.0` (0 weights bundled). External `MiniMax-H3` weights: `MiniMax-H3 Community License` (fetch upstream).
- Unfamiliar art styles still need a small few-shot style LoRA (`BV1TsUHzjE4g`).
- Try offline without a GPU: `CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v` (`60/60` pass; `349/349` upstream studio suite).
