# Promo Video Script: Bilibili & YouTube Shorts (`45-60s`, `v0.4.2`)

**Core hook**: **Wish-to-Video, locally. Break closed-model paywalls.** / **一句话许愿成片。打破闭源高价垄断。**

**Mandatory AI Disclosure**:
- **Bilibili (`GB 45438-2025`)**: Enable native platform label **`作者声明：该视频使用人工智能合成技术`**.
- **YouTube Shorts**: Enable "Altered or synthetic content" in Studio metadata.

---

## Timeline & Beat Sheet (52 s)

| Time | Visual | Voiceover (ZH — Bilibili) | Voiceover (EN — YouTube Shorts) |
| :--- | :--- | :--- | :--- |
| `0.0-4.0s` | Split screen: closed API bill vs `open-koma --wish ... --dry-run` | 发饰翻面、配角僵住，闭源 API 只能再烧一次钱盲抽。 | One flipped hairpin or frozen listener on a closed API means paying to roll again. |
| `4.0-12.0s` | `hero-live-demo.webp` + Release `v0.4.2` | 一句话许愿成片，打破闭源高价垄断：`open-koma` Apache-2.0，零捆绑权重，专为 8GB 笔记本显卡设计。 | Wish-to-Video, locally. Break closed-model paywalls. `open-koma v0.4.2`, Apache-2.0, zero bundled weights, built for 8 GB laptops. |
| `12.0-24.0s` | `method.webp` + static Space explorer | 输入一句话，自动跑 5 步编剧、三层景深、4 种模型方言和 `1.3-2.2s` 原子子镜。 | One sentence compiles into 5-step story craft, 3-plane staging, 4 prompt dialects, and `1.3-2.2s` sub-shots. |
| `24.0-36.0s` | Terminal: `162/162 PASS`, `AWE = 0.0`, WCAG `4.5:1` | 纯 CPU 质检门禁：`162` 项测试全过，对抗样本零漏报零误杀，19 条路由定向修补，禁用盲抽。 | `162/162` CPU tests pass with `AWE = 0.0` across `34` synthetic exploits. Failures route to 19 deterministic repairs. |
| `36.0-45.0s` | `R17-001` zero-daemon Stage 3 + `step04-4k-loupe.webp` | 8GB 真机零后台实测：语音四轨混音压在 `-2.56 dBTP`，`Real-CUGAN 4K` 锐度比双三次高 `2.45` 倍。 | Zero-daemon Stage 3 on RTX 5060: 4-bed Qwen3-TTS at `-2.56 dBTP` and `spandrel` 4K `2.45x` sharper than bicubic. |
| `45.0-52.0s` | GitHub/HF URL + license split | 坦白讲：第 2 阶段进程内 DiT 还在 `v0.5` 路上，目前先接旧版 ComfyUI。协议分开写清楚，欢迎来提 PR。 | Honest caveat: in-process Stage-2 DiT arrives in `v0.5`; ComfyUI handles DiT today. Code is Apache-2.0; external weights keep their own licenses. |

## Pinned Comment Template
- **Bilibili**: `仓库：github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2 | HF：huggingface.co/JiajunRong/open-koma | 体验页：huggingface.co/spaces/JiajunRong/open-koma-demo`。代码 `Apache-2.0`（零权重）；外部 `MiniMax-H3` 权重走 `MiniMax-H3 Community License`。RTX 5060 8GB 实测：`162/162` CPU 单测、`AWE=0.0`、`R17-001` 零守护 Stage 3（`Qwen3-TTS 4,095.58 MiB / -2.5578 dBTP` + `spandrel 4K 2,010.91 MiB / 2.446x`），Stage 2 仍诚实标注 `plan_only`。已按 GB 45438-2025 开启 AI 声明。
- **YouTube Shorts**: `Repo: https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.2 | Space: https://huggingface.co/spaces/JiajunRong/open-koma-demo`. Code is `Apache-2.0` (zero weights); external `MiniMax-H3` weights stay under `MiniMax-H3 Community License`. Verified RTX 5060 8 GB: `162/162` CPU tests, `AWE=0.0`, `R17-001` zero-daemon Stage 3 (`partial_executed`; Stage 2 DiT remains `plan_only` until `v0.5`).
