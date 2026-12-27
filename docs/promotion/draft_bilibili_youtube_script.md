# Promo Video Script: Bilibili & YouTube Shorts (`45-60s`, `v0.6.0a0`)

**Core hook**: **Local Wish-to-Video & Video Design harness for 8 GB GPUs.** / **面向 8 GB 显卡的本地许愿成片与视频设计框架。**

**Mandatory AI Disclosure**:
- **Bilibili (`GB 45438-2025`)**: Enable native platform label **`作者声明：该视频使用人工智能合成技术`**.
- **YouTube Shorts**: Enable "Altered or synthetic content" in Studio metadata.

---

## Timeline & Beat Sheet (54 s)

| Time | Visual | Voiceover (ZH — Bilibili) | Voiceover (EN — YouTube Shorts) |
| :--- | :--- | :--- | :--- |
| `0.0-4.0s` | Split screen: closed API retry bill vs `open_koma_qa.py --preset ... --apache-only` | 道具穿帮、越轴跳切、甚至混入假动态幻灯片，闭源 API 只能重新付费再抽。 | One prop glitch, axis flip, or affine slideshow on a closed API means paying to reroll again. |
| `4.0-12.0s` | Fused `hero-live-demo.webp` (`106f`: 4 golden-hour + 4 local cel-comedy) | `open-koma v0.6.0a0`：Apache-2.0 开源导演与视频设计框架，零捆绑权重，专为 8GB 显卡设计。 | `open-koma v0.6.0a0`: Apache-2.0 director and Video Design harness, zero bundled weights, built for 8 GB GPUs. |
| `12.0-24.0s` | `method.webp` + retired facades (`30 -> 0`) + `koma_h3/v3/qa/` | 30 个旧门面已清退完毕，新增 `real_video_gate.py` 6-DOF 反幻灯片门禁与 `continuity_edit_gate.py` 跨镜连续性审计。 | All 30 legacy facades retired. New `real_video_gate.py` 6-DOF anti-slideshow gate and `continuity_edit_gate.py` cross-shot audit. |
| `24.0-36.0s` | Terminal: `756/756 PASS`, `koma-bench 13/13`, `AWE = 0.0` | 纯 CPU 离线验证：`756` 项单测全过，`koma-bench` `13/13` 缺陷全拦截、零误杀、`AWE = 0.0`。 | Pure CPU check: `756/756` tests pass, `koma-bench` `13/13` caught, `0` false rejects, `AWE = 0.0`. |
| `36.0-46.0s` | `gallery-05..08` + `chibi-static-thor-v2` metrics | 纯本地 RTX 5060 8GB 实测 `19.33s` 1080p 成片（`$0` API）：`0` 时间线跳切、`Frame-0` 续接 `MAD 8.20`、`-18.5 LUFS`、切点悬崖 `0.0`。 | Pure-local RTX 5060 8 GB `19.33s` 1080p master at `$0` API: `0` timeline jump cuts, `Frame-0` seam `MAD 8.20`, `-18.5 LUFS`, `0.0` cut cliffs. |
| `46.0-54.0s` | Honest residuals + GitHub/HF URL + license split | 残余问题也写明白：`hold>=4f` 仅 `3.9%`，电击冲刺还剩 `2` 个跳切尖峰，缺少撞击接触帧。代码 Apache-2.0，同人演示图单独标注不随 wheel 分发。 | Honest residuals: `hold>=4f` is `3.9%`, `2` zap-dash spikes remain, no direct fridge impact frame. Code is Apache-2.0; mascot fan-art previews stay separate and out of the wheel. |

## Pinned Comment Template
- **Bilibili**: `仓库：github.com/jjjjjjjjnnjnn/open-koma | HF：huggingface.co/JiajunRong/open-koma | 体验页：huggingface.co/spaces/JiajunRong/open-koma-demo`。版本 `v0.6.0a0`，代码与原创 CC0 图表为 `Apache-2.0`（零捆绑权重）；`gallery-05..08` 及融合本地喜剧片段为非商业社区吉祥物同人预览，不按 `Apache-2.0` 再授权，详见 `THIRD_PARTY_LICENSES.md` 第 6 节；外部 `MiniMax-H3` 权重遵循 `MiniMax-H3 Community License`。已验证：`756/756` CPU 单测、`koma-bench 13/13`、`AWE=0.0`、纯本地 RTX 5060 8GB `19.333s` `1080p`（`$0`）。已按 GB 45438-2025 开启 AI 声明。
- **YouTube Shorts**: `Repo: https://github.com/jjjjjjjjnnjnn/open-koma | HF: https://huggingface.co/JiajunRong/open-koma | Space: https://huggingface.co/spaces/JiajunRong/open-koma-demo`. `v0.6.0a0` code and CC0 plates are `Apache-2.0` (zero weights). Row-2 mascot fan-art previews (`gallery-05..08` and fused local cuts) are NOT re-licensed under `Apache-2.0` and excluded from wheels (`THIRD_PARTY_LICENSES.md` Sec. 6); external `MiniMax-H3` weights use `MiniMax-H3 Community License`. Verified: `756/756` CPU tests, `koma-bench 13/13`, `AWE=0.0`, pure-local RTX 5060 8 GB `19.333s` `1080p` (`$0`), with honest residuals listed in `README.md`.
