# Promo Video Script: Bilibili & YouTube Shorts (`45-60s`)

**Format**: Placeholder-free Obsidian & Antique-Gold scientific cinema release assets (`open_koma_keynote_16x9_{en,zh}.mp4` `1920x1080` `50s` `60 fps`, `open_koma_short_9x16_{en,zh}.mp4` `1080x1920` `42s` `60 fps`, original `113 BPM` ambient electronic score with `--custom-bgm` swap support, peak `-1.012 dBFS`, `clip_ratio=0.0`, silence `-240.0 dBFS`) hosted on GitHub Releases `v0.1.1`; README showcases `docs/images/hero-live-demo.webp`, `docs/images/method.webp`, and `docs/images/step04-4k-loupe.webp`. Keep future live screen captures at `-14 LUFS`, peak `<= -1.0 dBFS`.

**Mandatory AI Disclosure**:
- **Bilibili (`GB 45438-2025`)**: Enable native platform declaration checkbox: **`作者声明：该视频使用人工智能合成技术`**. Also show a clean lower-third tag on AI-generated clip segments (`AI合成演示片段`).
- **YouTube Shorts**: Enable "Altered or synthetic content" in Studio metadata.

---

## Timeline & Beat Sheet (52 s)

| Time | Visual | Voiceover (ZH — Bilibili) | Voiceover (EN — YouTube Shorts) |
| :--- | :--- | :--- | :--- |
| `0.0-4.0s` | Split screen: closed API billing receipt mockup vs terminal running `open-koma` dry-run | 角色发卡歪了、配角站成木头，闭源 API 只能再烧一次钱盲抽。 | One flipped hairpin or frozen listener on a closed video API means paying to roll again. |
| `4.0-12.0s` | Verified Wave 6/6B `arm_e_male_adr` (`1024x576x124f`, `463.78s` prompt / `491.64s` total) + `docs/images/hero-live-demo.webp` | 我把导演编排和底层采样拆开了，开源成 `open-koma`：Apache-2.0，零权重捆绑，针对 8GB 笔记本显卡。 | I split directing from sampling and open-sourced `open-koma`: Apache-2.0, zero bundled weights, built for 8 GB laptops. |
| `12.0-24.0s` | `docs/images/method.webp` + terminal recording: `open-koma --wish ... --dry-run --json` -> `17k+5` blocks & `1.3-2.2s <|cutoff|>` sub-shots | 一句话先编译成 5 套差异化方案，扣掉套路词，再切成 1.3 到 2.2 秒的原子镜头，强行写进听者反应。 | One sentence compiles into five treatments, filters clichés, then cuts `1.3-2.2s` sub-shots with reaction beats. |
| `24.0-36.0s` | Terminal recording: `run_critic_fuzz_gate()` -> `25/25` caught, `AWE = 0.0`, `60/60` CPU tests | 质检门禁不用显卡：25 种作弊模糊、冻结和爆音样本全拦下，误杀为 0。坏哪修哪，禁用盲目重抽。 | Pure-NumPy critic gates catch `25/25` synthetic failure modes with `0` false rejects. Failures route to targeted repair instead of rerolling. |
| `36.0-45.0s` | `docs/images/step04-4k-loupe.webp` (`Real-CUGAN 4K` `618.89s`, `3,502 MiB`, `14.63 MiB`) vs `SeedVR2-3B INT8` (`17f`: `7,837 MiB`, `>420s`, 16-24 GB+) | 导出端 8GB 实测走 `Real-CUGAN 4K`（618.89 秒，显存 3,502 MiB），`SeedVR2-3B INT8` 留给 16-24GB 以上显卡。 | On 8 GB laptops, `Real-CUGAN 4K` finished `124f` in `618.89s` at `3,502 MiB` VRAM. `SeedVR2-3B INT8` is left for `16-24 GB+` GPUs. |
| `45.0-52.0s` | Terminal showing GitHub URL + license split slide (`open-koma`: Apache-2.0; `MiniMax-H3`: Community License) | 说句实在话：冷门画风还是需要少量样本训 LoRA。仓库不附带任何权重，代码协议和模型协议分开写清楚了。 | Honest caveat: unfamiliar art styles still need a few-shot style LoRA. Code is Apache-2.0; external MiniMax-H3 weights stay under their community license. |

## Pinned Comment Template
- **Bilibili**:
  `仓库：github.com/jjjjjjjjnnjnn/open-koma | HF：huggingface.co/JiajunRong/open-koma`。代码 `Apache-2.0`（零权重），外部 `MiniMax-H3` 权重走 `MiniMax-H3 Community License` 请自行查阅上游条款。本视频包含 AI 合成演示片段，已按 GB 45438-2025 开启平台声明。RTX 5060 8GB（32GB RAM，`fast_disk=False`）实测：`arm_e_male_adr` `1024x576x124f` `463.78s` 采样 / `491.64s` 总计（`VRAM 7,570 MiB`、`RAM 31,738.68 MiB`、`ADR peak -4.602 dBFS`）；`Real-CUGAN 4K` `618.89s`（`VRAM 3,502 MiB`、`14.63 MiB`）；离线 CPU 单测 `60/60 PASS`、`AWE=0.0`。`SeedVR2-3B INT8` 建议 `16-24GB+` 显卡。
- **YouTube Shorts**:
  `Repo: https://github.com/jjjjjjjjnnjnn/open-koma | HF: https://huggingface.co/JiajunRong/open-koma`. Code is Apache-2.0 (zero weights bundled); external MiniMax-H3 weights follow the MiniMax-H3 Community License. Verified RTX 5060 8 GB (`32 GB` RAM, `fast_disk=False`): `arm_e_male_adr` `1024x576x124f` `463.78s` prompt / `491.64s` total (`VRAM 7,570 MiB`, `ADR peak -4.602 dBFS`); `Real-CUGAN 4K` `618.89s` (`VRAM 3,502 MiB`, `14.63 MiB`); `60/60` standalone CPU tests, `AWE=0.0`. `SeedVR2-3B INT8` is recommended for `16-24 GB+` GPUs.
