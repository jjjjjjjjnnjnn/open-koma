<h1 align="center">open-koma</h1>

<p align="center">
  <strong>面向 8 GB 显卡的本地许愿成片与视频设计框架。</strong><br/>
  纯标准库分镜图、6 阶段视频设计契约、8 工具 MCP 服务与对抗式质检器。Apache-2.0 开源，不捆绑权重，无 API 租金。
</p>

<p align="center">
  <a href="#实测基准与诚实残余">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 融合 8 镜头实测预览（1280x720，106f @ 12fps，8.80s）：4 镜黄金夕阳（50f）+ 4 镜纯本地 RTX 5060 8 GB 赛璐璐喜剧（56f）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0a0-a65d37?style=flat-square" alt="Release v0.6.0a0"/></a>
  <a href="#实测基准与诚实残余"><img src="https://img.shields.io/badge/CPU%20tests-784%2F784%20PASS-567846?style=flat-square" alt="CPU tests: 784/784 PASS"/></a>
  <a href="#实测基准与诚实残余"><img src="https://img.shields.io/badge/koma--bench-18%2F18%20PASS-2f5d50?style=flat-square" alt="koma-bench: 18/18 PASS"/></a>
  <a href="#实测基准与诚实残余"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="#成熟度协议与地区边界"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
  <a href="#实测基准与诚实残余"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060%20%2F%20L4-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060 / L4"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#为什么选择-open-koma">对比</a> ·
  <a href="#架构与-6-阶段视频设计层">架构</a> ·
  <a href="#60-秒离线快速上手">快速上手</a> ·
  <a href="#stdio-mcp-服务8-工具与-nle-导出">MCP 与剪辑</a> ·
  <a href="#实测基准与诚实残余">实测数据</a> ·
  <a href="#成熟度协议与地区边界">协议边界</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 为什么选择 `open-koma`

| 维度 | 闭源视频 API | 手搭 40 节点工作流 | `open-koma`（`v0.6.0a0`） |
| :--- | :--- | :--- | :--- |
| **抽 10 条候选成本** | 按条与按重试计费 | 仅电费，但需手动连线排查 | 仅电费；`Apache-2.0` 内核，零捆绑权重 |
| **修 1 帧穿帮、道具或台词** | 整段重付钱再抽 | 手动抠像、切帧与改连线 | `19` 条定向修补路由（`surgical_repair.py`）+ `v3/design/` 预检 |
| **导演、打光与道具连续性** | 单句提示词碰运气 | 文档表格与渲染图脱节 | `ShotGraphV3`、`DramaArchitect`、`PropConservationLedger`、`RefBindingGuard`、`EndingBreathSpec` |
| **可移植与合规控制** | 配额限制与闭源权重 | 节点强绑单一服务端版本 | 纯标准库 `stdio` MCP（`8` 工具）、`--apache-only`、`EU/DE/UK/US/KR` 闭锁门禁 |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 黄金夕阳屋顶与列车" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 逆光过肩回眸" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 红绸与风吹发丝特写" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 夕阳微笑" width="24%"/></a>
</p>
<p align="center">
  <a href="docs/images/gallery-05-local-zap-chain.webp"><img src="docs/images/gallery-05-local-zap-chain.webp" alt="05 纯本地 Frame-0 续接静电劈击（f86）" width="24%"/></a>
  <a href="docs/images/gallery-06-local-chase-rl.webp"><img src="docs/images/gallery-06-local-chase-rl.webp" alt="06 纯本地右向左黄拖鞋追逐（f180）" width="24%"/></a>
  <a href="docs/images/gallery-07-local-parry-afro.webp"><img src="docs/images/gallery-07-local-parry-afro.webp" alt="07 纯本地拖鞋格挡青色爆炸头（f262）" width="24%"/></a>
  <a href="docs/images/gallery-08-local-boop-finale.webp"><img src="docs/images/gallery-08-local-boop-finale.webp" alt="08 纯本地厨房台面戳脸微笑收尾（f426）" width="24%"/></a>
</p>
<p align="center">
  <sub>第一行：原创黄金夕阳静帧（<code>gallery-01..04</code>）。第二行：纯本地 RTX 5060 8 GB 赛璐璐喜剧镜头（<code>gallery-05..08</code>，非商业开源社区吉祥物同人演示图，<strong>不</strong>按 <code>Apache-2.0</code> 再授权，详见 <a href="THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout"><code>THIRD_PARTY_LICENSES.md</code> 第 6 节</a>）。</sub>
</p>

---

## 架构与 6 阶段视频设计层

在 `v0.5.9-dev0` 完成 28.96 秒 1080p 双人对手戏验证并毕业 `v3` 基础底座后，`v0.5.10.dev0`–`v0.6.0a0` 新增净室 **视频设计层**（`koma_h3/v3/design/` 与 `koma_h3/v3/satsuei/cel_satsuei_v3.py`），清退全部 `30` 个旧版兼容门面（`30 -> 0`），并落地真视频溯源与剪辑连续性质检门禁（`koma_h3/v3/qa/`），保持零顶层重依赖（`numpy` 仅在像素审计函数内部按需导入）。

### `v0.6.0a0` 质检、溯源与预设新增项

- **`koma_h3/v3/qa/real_video_gate.py`（`2d4d1fb`）**：6-DOF 仿射 IRLS 反幻灯片门禁、双高斯抗混叠、视频溯源校验，以及中英否定感知的反僵硬提示词编译器。
- **`koma_h3/v3/qa/continuity_edit_gate.py`（`9814979`）**：跨镜时间线、边界、跳切、锐度阶跃与切点音频连续性审计，已完成 `on-2s`/`on-3s` 保持帧（`active_mads` 基线）与 `motivated_insert_cuts` 校准。
- **`koma-bench`（`18/18` PASS）**：`scripts/run_koma_bench.py` 覆盖 `6` 项核心 + `7` 项扩展 + `5` 项 v0.6.1 缺陷检测（`18/18` 命中，`18/18` 阴性样本通过，`0` 误拒，`AWE = 0.0`）。
- **声明式预设与独立 QA CLI**：`4` 个零权重预设（`daily_comedy_cel_v1`、`yofukashi_night_v1`、`lofi_real_cel_v1`、`beat_pop_mv_v1`），通过 `scripts/open_koma_qa.py`（`--graph`、`--capsule`、`--preset`、`--provenance`、`--edit-continuity`、`--ledger`、`--audio-mix`、`--bundle`、`--apache-only`、`--json`）离线校验。
- **六代实测复盘文档（缺口 1–4、社区验证项与 Phase 5 已落地）**：[`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`](docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md) 记录纯本地 RTX 5060 8 GB `chibi-static-thor-v2` 固化配方、`continuity_edit_gate.py` 校准、`on-2s` 感知 `shot_acting`、`ChainedWindowPlanner`（`<Picture 1..N>`、`/free` 屏障与 `validate_continuity_ledger`）、`comedy_mix_spec.py`、接缝带状/ROI 锐度检查、`audit_motion_coupled_sharpness_drop`、`evaluate_cadence_against_plan`、`cel_cas_only=True`、`tome_and_beat_cut.py`（BPM 节拍剪辑、`tome` 停帧、撞击 hitstop 与 WCAG `<= 3 Hz` 闪帧安全检查）与 `production_preflight.py`。
- **融合主图与预览 GIF**：`docs/images/hero-live-demo.webp`（`1280x720`，`106f @ 12fps`，`8.80s`，`4.503 MiB`）融合 4 镜黄金夕阳（`50f`）+ 4 镜纯本地 RTX 5060 赛璐璐喜剧（`56f`）；`promo_video/dist/open_koma_readme_teaser_12s.gif`（`640x360`，`120f`，`12.0s`，`2.677 MiB`）保留原片头/黄金段/片尾字节并插入 `34f` 本地喜剧镜头。

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma 端到端架构图" width="100%"/>
</p>

1. **Brief 与配方胶囊（`koma_h3/v3/design/capsule_recipe.py`）**：用 `VideoDesignCapsule`（严格 JSON `allow_nan=False`）固化风格饱和度、平坦率、光边比、节奏 CV 与尾帧渐黑阈值，内置实测标定的 `YOFUKASHI_NIGHT_CAPSULE`（`hsv_sat_p90 <= 0.65`、`flat >= 88%`、`backlit_to_lit_rim <= 0.55`）。
2. **剧本、潜台词与道具守恒（`koma_h3/v3/brain/`、`design/prop_ledger.py`）**：`QDCreativeBrain` 与 `DramaArchitect` 校验声线基频差（`>= 25 Hz`）、去套话检查及 `Ma` 留白。`PropConservationLedger` 拦截道具数量溢出、凭空持有及排他量词矛盾（如台词说`"最后一罐"`后又出现第二罐）。
3. **先声后画与连续性 IR（`koma_h3/v3/ir/`、`engines/h3_adapter.py`）**：编译 `ShotGraphV3`、`VisualStateHandover`、`VoiceIdentitySpec`（`0` 真人克隆），保留官方 `<Image 1..N>`、`<d>`、`</d>` 与 `<|cutoff|>` 标记，并按景别耦合空间混响与音量衰减（`EWS/WS`、`OTS/MS`、`CU/ECU`）。
4. **反光环定妆与定向摄影（`design/lighting_and_cel.py`、`satsuei/cel_satsuei_v3.py`）**：`RefSheetAntiHaloSpec` 与 `DirectionalLightingSpec` 强制中性平涂无霓虹描边定妆卡和单侧主光。纯 NumPy `cel_satsuei_v3.py` 执行平涂去斑、柔和 HSV 饱和度封顶、色トレス（`irotresu`）、背光压暗融入夜色（`para`）与余弦渐黑。
5. **三平面构图与表演约束（`design/composition_and_acting.py`、`continuity/`）**：检查三分法焦点偏移、负空间（`>= 35%`）、前景过肩深度分层与镜头时长变异系数（`duration_cv >= 0.25`），并用契诃夫微道具禁令拦截无关碎物提示词（如 `"tiny pebble"`）。`RefBindingGuard`、`IdentityGuard`、`SceneFloorplanLock` 与 `Qwen2.5-Omni-7B` 逐镜否决协同守护多角色一致性。
6. **混合引擎、尾韵与定向修补（`engines/`、`critic/`）**：支持 `HyperFrames` 原生 4K HTML/SVG（`0 MiB VRAM`）、MIT `LivePortrait` + `hysts/anime-face-detector-hrnetv2` 28 点动漫 ROI（零 `insightface`）、可选 `H3` / `PrefixStream 39f`，以及 `EndingBreathSpec`（`0.8-1.2s` 渐黑，`final_luma <= 12.0`）。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · 分镜图与三平面调度</strong><br/>
      <code>ShotGraphV3</code>、<code>QDCreativeBrain</code>、<code>17k+5</code>/<code>4n+1</code> 时间网格，以及由 <code>&lt;|cutoff|&gt;</code> 切分的镜头节拍。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="步骤 01 分镜规划" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · 质检与 19 路由修补</strong><br/>
      纯 NumPy 审计拦截眩光、描边光环、静止冻帧、越轴与道具穿帮（<code>25/25</code> G1-G5 + <code>9/9</code> Wave D，<code>AWE = 0.0</code>）。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="步骤 02 缺陷检测与定向修补" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · 声先导与 4 轨干声</strong><br/>
      纯合成音色选角（<code>0</code> 克隆）、景别距离声学、不可变 <code>mx</code>/<code>amx</code> 背景轨与余弦淡出 <em>Ma</em> 静默口袋。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="步骤 03 声先导选角与分轨混音" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K 超分与净色摄影</strong><br/>
      进程内 <code>spandrel</code> <code>Real-CUGAN 4K</code>（<code>MIT</code>，锐度 <code>2.45x-3.64x</code>），结合去斑、饱和封顶与 <code>on-2s</code> 节奏控制。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="步骤 04 Real-CUGAN 4K 细节对比" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 60 秒离线快速上手

仅需 CPU 即可运行，零 GPU、零权重下载、零外部守护进程：

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# 环境自检（无需 torch）
open-koma doctor --json

# 严格 Apache-only + EU 策略下的草稿规划与断点暂停
open-koma run "古天文台日晷悬案" \
  --profile local-8gb \
  --apache-only \
  --region DE \
  --pause-after-draft \
  --dry-run \
  --json

# 启动纯标准库 stdio MCP 服务
open-koma mcp

# 执行离线单测、koma-bench、预设 QA 与净室预检
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```

`koma-wish` 为 `open-koma` 等价命令。完整旧版 CLI 参数见 [`ARCHITECTURE.md`](ARCHITECTURE.md)。

---

## `stdio` MCP 服务（8 工具）与 NLE 导出

`koma_h3/v3/mcp_server.py`（`448 LOC`，纯标准库 JSON-RPC `2.0`，协议 `2024-11-05`）拒绝 NaN/Inf、脱敏本地路径、限制请求体（`8 MiB`），并在跨平台 `json.loads` 前执行 O(N) 去字面量 JSON 嵌套深度校验（`MAX_JSON_DEPTH = 128`）。

| MCP 工具 | 用途 |
| :--- | :--- |
| `koma_wish_draft` | 将一句话创意编译为带协议与地区门禁的 `ShotGraphV3` 草稿 |
| `koma_inspect_graph` | 校验拓扑结构、可演性检查与契约哈希 |
| `koma_patch_shot` | 按白名单局部修改单镜，不动其余镜头 |
| `koma_render_hero` | 从断点规划或渲染成片阶段（支持 `dry_run`） |
| `koma_job_submit` | 向 `AsyncJobStore` 提交异步任务 |
| `koma_job_status` | 查询任务状态与脱敏 `VideoReceipt` |
| `koma_draft_review_packet` | 打包草稿 URI、物理报告与平面锁供 VLM 审片 |
| `koma_apply_critic_patch` | 应用审片 JSON 补丁并返回差异与回执 |

**时间线互通**：`bridge_to_otio_shot_graph()` 输出兼容 OpenTimelineIO（`Apache-2.0`）的结构；`koma_h3/v3/nle_jianying.py` 提供可选 `pyJianYingDraft`（`Apache-2.0`）导出器与离线 JSON 草稿规格。

---

## 实测基准与诚实残余

| 实测项 / 门禁 | 硬件 / 模式 | 已验证结果 | 已知限制 / 下一步 |
| :--- | :--- | :--- | :--- |
| **`v0.6.0a0` + 未发布 `v0.6.1` CPU 门禁** | CPU（`CUDA_VISIBLE_DEVICES=-1`） | **`784/784` PASS**（`230.853s`）、`zero_trust --phase 3 --strict PASS`（`files=274, configs=6, total_loc=69399, active_errors=0`）、`loc_ratchet --strict PASS`（`v3=15,685<=15,750`、`legacy=49,625<=49,645`、`facades=0`、`islands=0`）、`koma-bench` **`18/18`**（`18/18` 阴性通过、`0` 误拒、`AWE=0.0`）、`critic_fuzz AWE=0.0`（`25/25`、`wave_d=9/9`）、`oss_preflight PASS`（`error_count=0`、`27` 个精选二进制、`14.457 MiB <= 18.000 MiB`） | 缺口 1–4、社区验证项与 Phase 5 已落地（`tome_and_beat_cut.py`、`production_preflight.py`、`--bundle`、`beat_pop_mv_v1`、`koma-bench 18/18`）；包版本标签保持 `0.6.0a0` |
| **纯本地赛璐璐喜剧 `v2`（`chibi-static-thor-v2`）** | RTX 5060 `8 GB`（`$0`，零 Colab/API） | `1920x1080`、`24fps`、`464f / 19.333s`、`final_luma=0.000`、`0` 个内部跳切、`duration_cv=0.4222`、`1` 张 `0.92s` 转场黑卡、`S01A->S01B` `Frame-0` 续接 `MAD=8.198`、厨房 `S04->S05` `luma -0.83 / hist 0.989` 与 `S05->S06` `luma +7.35 / hist 0.976`、`lap_var_ratio 1.04-1.70x`、`pure_black_edge=0.07%`、`6/6` 非仿射 PASS、`6/6` 锐度 PASS、`shot_acting` `3/6 -> 5/6`、`-18.5 LUFS` / `LRA 9.0 LU` / `-1.6 dBTP`、`silence_lt36db=33.68%`、`cut_cliff_fraction=0.0`、`open_koma_qa.py --provenance --edit-continuity` 退出 `0` | 诚实残余：`on-2s/3s` `hold>=4f=3.9%`（参考片 `30.9%`）；`S01_continuous [74, 76]` 雷击冲刺帧仍触发 `interior_locked_camera_jump_cut`（校准后 `30 -> 2`）；`S04` 保留 `noisy_hold_judder`（`hold_noise=5.7968`）；`S04` 缺少冰箱直接撞击接触帧；`gallery-06` 顶部发丝贴边；`gallery-07` 爆炸头遮脸（预设笑点） |
| **`R32` Wave 5（`v0.5.9-dev0`）** | Colab L4 `22 GB`（完结已删） | `1920x1080`、`695f`、`28.958s`、`-15.5 LUFS / -1.4 dBTP`、`sharpness=0.5022`；`ref_binding 6/6`、`Qwen2.5-Omni-7B` 逐镜否决 `6/6`（人数 `2/2/2/1/2/2`、`trailing=False`）、`sleeve_bleed_s06=0.0463`、`cuts 5/5`、`cons 4/4`、全 6 镜 `frz=0.0s`、合成声线差 `47.0 Hz` | 6 项未放宽数值告警（`S02/S04A/S04B` `on-2s` stutter、`S06` 光向、`-33.36 dBFS` `Ma`、`S06` 上缘亮度跨度 `28.77`）及 4 项设计缺陷已由 `v3/design/` 离线拦截（反光环定妆、去斑/饱和封顶、微道具禁令、道具守恒、`0.9s` 渐黑） |
| **`R30` Wave 3（`0.5.7.dev0`）** | Colab L4 `22 GB` | 同种子冻帧下降 **`-95%`（`2.458s -> 0.125s`）**；草稿→VLM 修复→`1920x1080` `313f` `13.04s` `-16.5 LUFS`，`PrefixStream 39f` `seam_mae=3.41` | 日漫 `on-2s` 节奏会触发严格 `3.5x` judder 提示 |
| **`R28` Fusion W1（`0.5.5.dev0`）** | Colab L4 `22 GB` | `3840x2160` 4K、`266f`、`11.08s`、**`12/12` 门禁 PASS**（`S03 av=+0.624`、`S05 av=+0.727`、`hair_delta_e=0.0`、`hysts` 28 点 ROI） | 人工复核推动了 Wave 2–5 动态与连续性升级 |
| **`R21-R23` 本地 8 GB 实测** | RTX 5060 笔记本 `8 GB`（`sm_120`） | `Wan2.2-TI2V-5B` GGUF 进程内运行（`5,558-7,108 MiB`、步缓存 `2.004x`）、`Real-CUGAN 4K`（`3840x2160`）、`Qwen3-TTS`（`92.63`，可懂度 `4/4`）、`R23` 口型（`av_corr=0.690-0.778`，`383f` 4K） | `CosyVoice3` 受阻于 `torch==2.3.1+cu121`；默认系统 PATH 未装 `ffmpeg` |

---

## 成熟度、协议与地区边界

- **开箱即用（纯 CPU，零权重）**：`ShotGraphV3`、`QDCreativeBrain`、`DramaArchitect`、6 项视频设计契约与 `cel_satsuei_v3.py`、`G1-G6`/Wave D 质检、`19` 路由修补规划、`stdio` MCP（`8` 工具）、`VIDEO.md` 探针与 4 份原创 `Apache-2.0` 模板（`examples/templates/01..04*.json`）。
- **需用户自行拉取的权重与可选依赖**：`native`（`torch`、`diffusers`、`spandrel`）、`voice`（`voxcpm`、`qwen-tts`、`soundfile`）、`audio`（`scipy`）、`media`（`opencv-python-headless`、`Pillow`）。
- **零捆绑权重与零 `insightface`**：源码、配置、Schema、测试与原创 CC0 图表（`method.webp`、`step01..04`、`gallery-01..04`）均为 `Apache-2.0`（见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)）。`koma_h3/` 内所有 `insightface` 字样均为运行期禁用守卫；动漫 ROI 使用 MIT `hysts/anime-face-detector-hrnetv2`。
- **演示预览同人例外**：第二行静帧（`gallery-05..08`）以及 `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` 中融合的本地赛璐璐喜剧片段为非商业社区吉祥物同人预览图，**不**按 `Apache-2.0` 再授权，且不打入 Python wheel（`pyproject.toml` 设置 `include = ["koma_h3*"]` 并排除 `docs*`）。详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) 第 6 节。
- **可选社区后端门禁**：`minimax_h3_*` 在 `--apache-only` 下排除，且对 `EU/DE/UK/US/KR` 及未知/空地区默认闭锁拒绝。下载任何外部权重前请阅读 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。

---

## 引用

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
