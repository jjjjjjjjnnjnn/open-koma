<h1 align="center">open-koma</h1>

<p align="center">
  <strong>一句话许愿成片。打破闭源高价垄断。</strong><br/>
  输入一句想法，在自己的 8GB 显卡上跑完编剧、分镜、质检与定向修补；Apache-2.0 开源，拒绝按次抽卡交租。
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4 镜头黄金夕阳日漫实测预览（1280x720 @ 12fps on-2s，下采样自 Real-CUGAN 4K）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2"><img src="https://img.shields.io/badge/release-v1.0.0--rc2-a65d37?style=flat-square" alt="Release v1.0.0-rc2"/></a>
  <a href="#实测基准rtx-5060-笔记本-8-gb"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#5-分钟快速上手"><img src="https://img.shields.io/badge/CPU%20tests-365%2F365%20PASS-567846?style=flat-square" alt="CPU tests: 365/365 PASS"/></a>
  <a href="#实测基准rtx-5060-笔记本-8-gb"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#为什么做本地许愿成片">对比</a> ·
  <a href="#一句话如何变成成片5-步拆解">流程拆解</a> ·
  <a href="#当前开箱即用边界诚实说明">成熟度</a> ·
  <a href="#5-分钟快速上手">快速上手</a> ·
  <a href="#实测基准rtx-5060-笔记本-8-gb">实测数据</a> ·
  <a href="#已知证伪与限制">限制</a> ·
  <a href="#更新记录">更新</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 为什么做本地许愿成片

| 维度 | 闭源视频 API（按次抽卡收租） | 手动搭 40 节点本地工作流 | `open-koma`（本地许愿成片） |
| :--- | :--- | :--- | :--- |
| **抽 10 条候选的成本** | 每次生成和重试都要付钱，失败成本随抽卡次数线性上涨 | 仅付电费，但要手动连节点、排查兼容报错 | 仅付电费；`Apache-2.0` 开源内核，不捆绑权重，无 API 租金 |
| **修 1 帧穿帮或 1 句台词** | 整段重付钱重抽，还得赌其余画面不崩 | 手动重画遮罩、切片段、改连线参数 | `19` 条缺陷定向修补路由（`surgical_repair.py`），禁止盲目换种子重抽 |
| **导演与剧本能力** | 单句提示词碰运气，缺反转、调度与潜台词控制 | 剧本和表格散在工作流外，与出片脱节 | 内置 5 步 `StoryRoom`、3 层景深 `ShotDirector`、`ColorScript`、`Axis180` 与 `G6` 审稿 |
| **平台锁定风险** | 黑盒配额与闭源权重，随时改价或下架 | 节点强绑某个服务端版本，升级易断 | `Apache-2.0` 调度层、4 种模型提示词方言、可插拔开源后端（支持 `--apache-only`） |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 黄金夕阳屋顶与列车" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 逆光过肩回眸" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 红绸与风吹发丝特写" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 夕阳微笑" width="24%"/></a>
</p>

---

## 一句话如何变成成片（5 步拆解）

以上方 4 镜头、`7.75s` 黄金夕阳短片背后的非雨景愿望为例：`"黄金夕阳的屋顶，通勤列车驶过，她回眸，安静地笑。"`

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma 5 阶段端到端架构图" width="100%"/>
</p>

1. **`StoryRoom` 5 步编剧 + `G6` 审稿（`koma_h3/wish_brain/story_room.py`, `critic/story_critic.py`）**
   从 6 种愿望自适应原型中选定其一，只提取用户真实关键词（`屋顶`、`通勤列车`、`回眸`、`微笑`），以高创造力自由文本模式（`temp=0.90`, `top_p=0.92`，不强绑 JSON schema）写出单高潮与因果闭环（`value_turn`、`subtext_layers`：`said`/`unsaid`/`unsayable`、`echo_prop`、`open_loop_hook`），过 `script_anti_ai` 与中文口语检查，并将约束密度压至 `<= 30%`。`G6` 在内部自动重写最多 `3` 轮，无需人工介入。
2. **`ShotDirector` 3 层调度、`ColorScript`、`Axis180` 与 4 方言 `DirectorIR`（`shot_director.py`, `director_ir.py`）**
   规划景别推进（`WS -> MCU -> ECU -> CU`，`28/50/85/85 mm`）、三层景深（前景栏杆、中景人物、背景落日云层）、统一的黄金时刻 `ColorScript` 主光、`FLAT_2D_UNSAFE_MOVES` 自动改写及 `validate_axis_180_continuity`。输出 `17k+5`（`minimax_h3`）或 `4n+1`（`wan22_apache`）时间网格，合并同场 `G1`/`G2` `generation_units`，并编译 4 种提示词方言（`minimax_h3`、`<=100` 词静音 `wan22_apache`、正向词 `seedance_style`、`kling_style`）。
3. **声先导配音与 4 轨 `DX/MX/FX/AMX` + *Ma* 留白（`koma_h3/audio_acting/`）**
   强制 `require_synthetic_or_cc0_anchor=True`（禁止克隆真人生物声纹），打分筛选音色并分配持续 `(S1)`/`(S2)` 角色标记，把人声与 `dBFS` 指标彻底移出 `overall_soundscape`；用 `FourBedStemManifest` 锁住不可变背景轨（`mx`/`amx`），拦截非接触拟音，并用余弦淡入淡出切出无爆音 *Ma* 静默口袋（`R16-001` 实测下降 `72.0 dB`），预留 `-2.5 dBFS` 编码余量。
4. **续接消缝、4K 超分与 `on-2s` 抽帧节奏（`koma_h3/runtime/`）**
   `PrefixStream 39f` 余弦羽化音画续接把跨块接缝亮度跳变从 `5.454` 压到 `0.810`（`R12-001` 降幅 `-85.1%`）；进程内 `spandrel` `2xHFA2kReal-CUGAN`（`MIT`）直出 `3840x2160`；`anime_cadence_engine.py` 按真实日漫 `on-2s`/`on-3s` 目标区间（`10.9-13.4 eff_dps`）重采样。
5. **`G1–G6` 质检、19 路由修补与分层 `VIDEO.md`（`critic/`, `harness/`, `reverse/`）**
   检测曝光过冲（`<= 215.0`）、假运镜静止（`dead_freeze_motion`）、有意黑场白名单、画面字幕堆叠、VBench-2.0 内在一致性与 `axis_180_flip`。命中缺陷后走 `19` 条确定性修补路由（`DEFECT_TO_REPAIR_ACTION`）并做单调不退化校验；同时导出精简 `VIDEO.md` 与按需加载的 `video/*.md` 结构报告。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · 规划分镜与三层调度</strong><br/>
      <code>StoryRoom</code>、<code>K=5</code> 差异化提案、<code>17k+5</code>/<code>4n+1</code> 帧对齐，以及由 <code>&lt;|cutoff|&gt;</code> 切开的四个屋顶镜头（<code>1.25s</code> / <code>1.75s</code> / <code>1.67s</code> / <code>3.08s</code>）。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="步骤 01 分镜规划" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · 抓错与 19 路由定向修补</strong><br/>
      纯 NumPy 质检器拦截眩光、色散边、白边过曝、纸片人听者与越轴（<code>34/34</code> 对抗用例：<code>25</code> 条 G1-G5 + <code>9</code> 条 Wave D，<code>AWE = 0.0</code>）。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="步骤 02 缺陷检测与定向修补" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · 声先导与 4 轨分干声</strong><br/>
      合成音色试音锁定 <code>110-185 Hz</code> 温区（优胜 <code>129.3 Hz</code> / <code>85.03</code>）、冻结 <code>mx</code>/<code>amx</code> 背景轨、仅允许接触拟音，切出 <code>-72.0 dB</code> 无爆音 <em>Ma</em> 静默。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="步骤 03 声先导选角与分轨混音" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K 超分与 on-2s 节奏</strong><br/>
      进程内 <code>spandrel</code> <code>Real-CUGAN 4K</code>（<code>MIT</code>）在 8GB 卡直出 <code>3840x2160</code>（锐度 <code>2.45x</code>-<code>3.64x</code>；<code>SeedVR2-3B INT8</code> 面向 <code>16-24GB+</code>），控制 <code>on-2s</code> 抽帧。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="步骤 04 Real-CUGAN 4K 细节对比" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 当前开箱即用边界（诚实说明）

以下状态对应 **`v0.5.0`** 在 **RTX 5060 笔记本 8 GB / 32 GB Windows 内存** 上的真实代码路径：

| 模块阶段 | 当前成熟度 | 是否脱离 ComfyUI 服务 | 真实限制说明 |
| :--- | :--- | :--- | :--- |
| 许愿 -> `StoryRoom` -> `ShotDirector` -> 4 方言 `DirectorIR` -> `G6` | **真实本地 GGUF（`R19-001` / `R20-001`）+ 模板默认** | 是（`0` HTTP/socket 调用） | `Qwen3.5-9B-Q4_K_M.gguf` 对齐主角 `speaker_id`（`修表匠`），执行台词层改写、情绪弧平滑并输出 `SceneAudioBlueprint`（`4` 拟音、`3` *Ma* 口袋）；`StoryRoom` JSON 异常时回退确定性模板 |
| `G1-G6` 质检、Wave D/H 审计、`19` 路由 `BoundedRepairExecutor`、`VIDEO.md` | **真实 CPU（纯 NumPy/stdlib）** | 是 | 零顶层 `torch`；`AWE = 0.0`、`0` 误杀；含 kappa 95% CI、10% PASS 抽检、相关评委去重 |
| 多音区 SSR 配音（`Qwen3-TTS`）+ 4 轨 + *Ma* + RMS 齐平 | **真实本地 Protocol 执行器（`R17-001` / `R20-001`）** | 是（`0` 守护进程） | 试音 WAV 全 ASCII（`spk_1e450418_take_01..03.wav`），优胜 **`94.78`**，自然度 **`87.71/100`**（`R19-001`：`96.24`），`4,202.19 MiB`，`0` 真人克隆 |
| `Real-CUGAN 4K`（`spandrel` + 可选 Lanczos 混合）与 `comfy_kitchen` | **真实进程内 / 子进程 RTX 5060 GPU** | 是 | `12f` 4K `58.432s`（较 bicubic 4K `2.446x`）、帧对齐检查、WCAG `11.361`/`7.254` |
| `NativeDiffusersAVExecutor`（`Wan2.2-TI2V-5B` GGUF / 可选 `LTX-2`） | **进程内执行器（`R20-001`：`blocked_dependency`）** | 是（`local_files_only=True`） | 三段式 8GB 分阶段卸载 + CPU 驻留分块 VAE + CFG 双分支步缓存隔离；本地未缓存权重时诚实报 `no_local_video_model_found`（`0` 下载） |
| 表现力 TTS 合成（`CosyVoice3` / `Qwen3-TTS`） | **本地子进程 / 依赖阻塞** | 是 | `Qwen3-TTS-1.7B` 经 `.venv_tts` 跑通；`CosyVoice3` 锁死 `torch==2.3.1+cu121`（记 `BLOCKED_RUNTIME_DEP`） |

---

## 5 分钟快速上手

### 离线 CPU 模式（零 GPU、零权重、零后台服务）

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# 禁用 CUDA 跑全量离线单测（零顶层 torch）
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v

# Clean-room 卫生检查、二进制体积门禁与 AWE == 0.0 审计
python -X utf8 -B scripts/oss_preflight_audit.py

# 用默认零守护 native 模式编译一条愿望
open-koma \
  --wish "做一个 30 秒木版水墨讽刺短片：黄鼠狼暮色提灯讨封" \
  --backend wan22_apache \
  --apache-only \
  --dry-run \
  --json
```

`koma-wish` 为 `open-koma` 等价命令。全部 26 个 CLI 参数见 [`ARCHITECTURE.md`](ARCHITECTURE.md)。

### 核心 CLI 参数表（`scripts/wish.py`）

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--wish` | 必填 | 自然语言创意愿望（支持 `EN`/`ZH`/`DE`/`JA`） |
| `--execution-mode` | `native` | `native`（零守护规划器）或显式 `--execution-mode external_legacy` |
| `--backend` | `auto` | `minimax_h3`、`pi_h3_dwd`、`h3_prefix_stream`、`wan22_apache`、`longlive_v2_apache`、`code_render_spec` |
| `--apache-only` | `false` | 仅允许 `Apache-2.0` 权重后端 |
| `--resolution` / `--upscaler` | `auto` / `auto` | `480p`/`720p`/`768p`/`1080p`/`4k`；`real_cugan` 或 `seedvr2` |
| `--blocks` / `--steps` | `auto` / `auto` | 段落数（`1-6`）与采样步数（`4`/`8`/`12`） |
| `--native-llm-gguf` | `None` | 可选本地 `.gguf` 创意写作权重路径 |
| `--offline-story` | `false` | 强制使用离线 `StoryRoom` 编剧器 |
| `--dry-run` / `--autonomous` / `--json` | `false` | 离线 CPU 演练、全程自治不暂停、严格 JSON 输出 |

### 输出目录结构

```text
open-koma_run/
├── hero_package.json     # 完整结果：Director IR、StoryScript、ColorScript、G6、NativeFilmEngine 计划与轨迹
├── wish_spec.json        # 语言识别、意图标签、光学约束与 MotionLexicon 命中词
├── director_ir.json      # 网格对齐段落、active_dialect_prompts、generation_units、planned_holds
└── （可选 legacy 渲染目录）
    └── block_XX/         # 单块片段、_cadence.mp4 与超分 MP4
```

### 可选本地权重下载（用户主动执行）

下载前请先阅读 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)，尤其是 **`MiniMax-H3 Community License`** 条款。

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 实测基准（RTX 5060 笔记本 8 GB）

测试机：**RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM**（`fast_disk=False`，结束时 `LISTEN_8188=0`）：

| 实测项 | 验证数据 | 备注 |
| :--- | :--- | :--- |
| 独立仓 `open-koma` CPU 单测 | **`281/281` 通过**（`CUDA_VISIBLE_DEVICES=-1`，`74.349s`，零顶层 `torch`） | 精选二进制 `14.352 MiB`（`< 18.0 MiB`） |
| Critic 对抗 Fuzz | **`AWE = 0.0`**，`0` 误杀（`25/25` G1-G5 + `9/9` Wave D） | `koma_h3.critic.run_critic_fuzz_gate()` |
| **`R20-001` Wave H 离线硬件实证** | **`0` 网络/`0` 下载/`0` 真人克隆**，纯 ASCII 试音（`spk_1e450418_take_01..03.wav`），`C: 154.29 GiB`：Stage 0 `Qwen3.5-9B`（`offline_story=False`，`538.866s`，`修表匠`，`10/10` 韵律矩阵，`4` 拟音/`3` *Ma*）+ Stage 3 优胜 **`94.78`**、自然度 **`87.71/100`**（`speaker_f0_cv=0.076`, `4,202.19 MiB`）+ Stage 2 `blocked_dependency`（`no_local_video_model_found`，RSS `8,312.41 -> 300.75 MiB`） | 诚实检出 `b01` 轻声起音 `2/5=0.40`；PATH 无 `ffmpeg` 故 `post_aac=null`；系统 Python 为 `torch 2.12.0+cpu` 故 `device_used_peak_mib=null` |
| **`R19-001` Stage 0 GGUF + 音色锁定** | `Qwen3.5-9B-Q4_K_M.gguf` + `Qwen3-TTS` `VoiceDesign K=3` → `Base`（`44.636s`, `4,162.92 MiB`），**`naturalness=96.24/100`**，`speaker_f0_cv=0.0566`，`RMS 2.4176->0.0 dB` | `0` 网络调用、`0` 真人克隆 |
| **`R18-001` 零守护 2.5D ONNX 光学** | `depth=0.842s`, `matte=10.173s`, `12.0 eff_dps`；`dolly_in` `86.32 px` PASS vs `zoom_in` `0.0221 px`；`120.0 BPM` (`0.999`) | `3.2 px` 分辨率相对阈值复检通过（`1.304 px`） |
| **`R17-001` 零守护 Stage-3 原子执行器** | **`0` 次 HTTP/socket 调用**、`0` 字节下载、`partial_executed`：`Qwen3-TTS` `4` 句（`4,095.58 MiB`, `-2.5578 dBTP`, RMS `4.681->0.0 dB`, 4 轨冻结 + *Ma*）+ `spandrel` 4K `12f`（`58.432s`, `2,010.91 MiB`, 较 bicubic 4K 锐度 **`2.446x`**, WCAG `11.361`/`7.254`） | `stage_0/1/2` 诚实保持 `plan_only` |
| **`R16-001` 零守护 + `spandrel` 4K** | 宿主 `:11434` 在线时 **`0` 次 socket/`urlopen` 调用**；**`2xHFA2kReal-CUGAN`** 4K 单帧 **`1.182s`**（`2,048.68 MiB`），`LapVar 3.62 -> 13.19`（**`3.642x`**） | `5/5` `comfy_kitchen` 内核（`sol_attn 3.764 ms`, `nvfp4 4.947 ms`, `MAE=0.0716`） |
| **`R16-001` 4 轨音频 + *Ma* 留白** | 口袋 RMS 下降 **`72.0 dB`**，`mx`/`amx` 哈希不变，AAC 后 **`-5.8206 dBTP`** | 使用 `R14-001` 合成 WAV；`0` 生物声纹克隆 |
| **`R16-001` D3.1 非雨景泄漏消融** | 雨/天气/冷青泄漏 **`48 -> 0`**、声景语音/dBFS **`54 -> 0`**、光照锁 **`3 -> 0`** | 3 条非雨景愿望（`b4f4f51 -> 8b7cefe`）；`all_g6_passed=true` |
| **`R15-001` 非雨景民俗双块 E2E** | B1 `84.53`、B2 **`92.98`**，RMS 齐平 **`5.941 -> 0.000 dB`**，AAC 后 `-7.7927 dBTP` | 每块 `~5s` 耗时 `472-528s`，`VRAM 7,380 MiB`，`eff_dps=5.51` |
| **`R14-001` 合成音色试听** | `Qwen3-TTS-1.7B-VoiceDesign`：`4` 句 **`47s`**（`VRAM 4,276 MiB`），AAC 后 `-2.8436 dBTP` | `CosyVoice3`（`5.0543 GiB`）记 `BLOCKED_RUNTIME_DEP` |
| **`R12-001` `PrefixStream 39f` 消缝** | 原始接缝亮度跳变 **`5.454 -> 0.810`（`-85.1%`）**，6f **`5.925 -> 1.021`** | `MAE 5.922 -> 2.939`，`0` 崩溃/OOM |
| **`Real-CUGAN 4K` 124f 全片**（`v0.1.1`） | **`618.89s`**，`VRAM 3,502 MiB`，产物 `14.63 MiB` | `peak=-1.461 dBFS`，`clip=0.0` |

### 硬件档位（`config/h3_profiles.json` v1.1）

| 档位 | GPU / 内存 | 默认 DiT 加载器 | 草稿 / 精修 / 导出 | Offload | 默认超分 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8 GB (`sm_120`), 31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3 阶段，`fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090 (`sm_89`), 24 GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3 阶段（`FP8` DiT） | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+ (`sm_90`/`sm_120`), 96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | 常驻 | `seedvr2` |

---

## 已知证伪与限制

| 已测方案 | 实测失败现象 | 处理结论 |
| :--- | :--- | :--- |
| Windows NVMe + 32 GB 内存开 `--fast-disk` | `148.2s/it`（慢 `3.7x`），内存冲到 `32,227.1 MiB` | 锁定 `fast_disk=False` |
| `12-step` 基模配 `CFG=1.0` | 音频塌陷（`rms=-39.772 dBFS`） | 音画联合保持 Turbo `8-step` |
| `pi-H3 1.5` 挂在 `ref2va Q4_K` 上（`R11-001`） | 强依赖 `fl2va` 底座；`25-49` 块分歧 `>rank 1024` | 标记 `NO-GO_BLOCKED_BASE_VARIANT` |
| 8GB 卡开 `Spark-Attn` 提速（`R11-001b`） | 综合分 `80.53 -> 82.79`，但受 PCIe 限制仅 `0.947x` | 8GB 默认不开启 |
| `CosyVoice3` 在 `sm_120` / Py3.13 运行（`R14-001`） | 依赖钉死 `torch==2.3.1+cu121` | 标记 `BLOCKED_RUNTIME_DEP`，不降级 torch |
| `R15-001` 木版静止构图动作密度 | 实测 `eff_dps=5.51`（低于 `[10.9, 13.4]` 目标带） | 诚实记录；两枚动作 LoRA 未赢原版 `8step_v1.1` |
| `native` 模式实时视频 DiT（`v0.6.0`） | 已在 RTX 5060 8GB 上完成 `Wan2.2-TI2V-5B-Q4_K_M.gguf` `executed_in_process` 实测（驱动峰值 `6,724.77–7,108.77 MiB`，CPU UMT5 `~286–372s`，`host_rss=20.6–21.4 GiB`，`PrivateUsage=39.1–40.2 GiB`）；5 步冒烟偏暖黄欠去噪 | 出片请用 30–50 步或蒸馏 Turbo；`stream=True` 可提速 `2.13x` |
| Python 环境依赖拆分 | `spandrel`/`comfy_kitchen` 在 `comfy_python`；`soundfile`/`qwen_tts` 与 CUDA `torch` 在 `.venv_tts`；系统 Python 为 `torch 2.12.0+cpu` 且 PATH 无 `ffmpeg` | 文档明示；`R20-001` 如实记录 `device_used_peak_mib=null` 与 `post_aac=null` |

---

## 更新记录

- **2026-12-23（`v1.0.0-rc2`，预发布候选版）**：上线 **Wave K**：原子化 `anime_kuchipaku.py`（3 态赛璐璐口型+眨眼+`on-2s` 驱动+头部微动跟踪）、`lip_and_freshness_audit.py`（防闭嘴不动与防复用/清晰度门禁）、`acting_dynamics.py`（分句演技、吸气杂音裁切、反平读考核）、情绪解耦 `VoxCPM2`（`K=3`）与 `Qwen3-TTS` 多情绪锚点库，以及 `NativeFilmEngine.evaluate_multishot_release_gates`。**`R23-001`《深夜偷吃布丁被抓包》**（`15.96s`、`383f`、`3840x2160`、`0` 复用旧图、`0` 裸 T2V、`4/4` 锚定 I2V、`3/3` 口型 `av_corr=0.690–0.778` / `sil_twitch=0.0`、`qwen3_tts` 胜出 `f0_span=6.587 st`、`Ma -114.98 dBFS`、`-4.5 dBTP`、**`365/365` 单测**；剧情开灯突变触发 `palette_l1_jump=0.6829`）。
- **2026-12-23（`v1.0.0-rc1`，预发布候选版）**：上线 **Wave J**：打包 `open-koma` / `koma-wish` CLI（`koma_h3/cli.py`、`--version`、离线 `doctor [--json]`、干净 wheel 不含 `scripts/`，暂未上传 PyPI）；修复 4 项真机 bug（`_StepCacheTransformerProxy` + `_PinnedExecDevicePipe`、`step_cache.py` 跨设备对齐、I2V CPU 驻留 VAE 临时上卡编码、`VoxCPM2._generate` seed 检测），并新增原子 `.pt` 提示词缓存（`404.87s -> 0.52s`）、静止帧偏移平局优先 `0` 及 9B JSON 别名/静音节拍解析（`live_local_writer`, `50.312s`）。**`R22-001`（15/15 门控，RTX 5060 8GB，`0` 下载、`0` 克隆）**：20 步 `Wan2.2-TI2V-5B` `t2v_off`（`40` 次调用 / `0` 复用，DiT `109.233s`，增量 `6,438 MiB`）对比 `t2v_on`（`40` / **`16` 复用**，DiT **`54.504s`**，**`2.004x` 提速**，SSIM `0.77529`，增量 `6,101 MiB`）+ 真 `WanImageToVideoPipeline` `i2v_on`（`47.327s`，峰值 **`5,558 MiB`**）；`VoxCPM2` 48 kHz（`62.313s`，自然度 `78.4`，明瞭 `3/4`）对比 **`Qwen3-TTS`** 24 kHz（`153.422s`，自然度 **`92.63`**，可懂度 **`4/4`**）；`15.0s` 4K `Real-CUGAN` 旗舰成片（`3840x2160`，`360f`，`post_aac_dbtp=-2.4 dBTP`，`mean_corr=0.999306`，无黑边，**`345/345` 单测**）。
- **2026-12-23（`v0.6.1`）**：上线 **Wave I.5**：可插拔 Apache-2.0 **`OpenBMB/VoxCPM2`** 48 kHz 设计即锁声双后端与 9 种汉语方言（`biometric_clones=0`、零下载、缺失时自动回退 `qwen3_tts`）；`N20D3` 潜空间两阶段超分规划器（`1.42x–1.5x`，无中间 VAE 往返）+ `CodecOPSD` 参考 token 剪枝（`70%–80%`）；`PropTurnaroundSpec`、一镜一意图、`<=0.12` 巨物比例、互动镜头语法、后合成去电子化光学 HUD、WCAG 安全 `2..4f` 图形闪切、`1.65s` 真空爆破转场（`-14.0 LUFS / -1.5 dBTP`）、隐藏黑边像素审计、静帧漏斗、3 秒定位修补路由及无损 `avcC` 首帧海报拼接（`321/321` 单测 PASS，`AWE=0.0`）。
- **2026-12-23（`v0.6.0`）**：上线 **Wave I** 并完成首轮 RTX 5060 8GB 进程内 **`Wan2.2-TI2V-5B-Q4_K_M.gguf`** 全流程实测（**`R21-001`**，`0` 下载、`0` 真人克隆）：`512x288 x 17f` `stream=False`（`6,929.56 MiB`, `8.49 s/step`）对比 `stream=True`（`7,108.77 MiB`, **`3.98 s/step`**, `2.13x` 提速、字节一致 `201,446 B` MP4）及 `832x480 x 17f`（`6,724.77 MiB`, `8.34 s/step`）；修复 `listener_id="迷路的黑猫"` 与冷启动 `_ensure_loaded()`；新增 `manju` 4 算子、`Act2Cut` 三层隔离、动能动作切片、`VIDEO.md` 导出、驱动显存守卫、`LowRankModulationCache`、口型互相关偏移检测、分歧抽检切片及 CI 下界门控；Stage 3 SSR **`98.05/100`**、自然度 **`93.99/100`**、可懂度 **`4/4`**、`ffmpeg` AAC **`-23.9 dBTP`**、4K `Real-CUGAN`（`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`；`306/306` 单测，`AWE=0.0`，本地 wheel 构建通过）。
- **2026-12-23（`v0.5.0`）**：上线 **Wave H**：台词层口语改写（`rewrite_line_for_spoken_delivery`）、`smooth_emotion_arc`、3 音区合成锚点池（`dna_hash`）、`10/10` 韵律回归矩阵、`audit_speech_intelligibility`、纯 ASCII 试音文件名、主角 `speaker_id` 对齐（`修表匠`）与 `offline_story=False` 实时场景音频设计（`foley_count=4`, `ma_pocket_count=3`）；新增 **`NativeDiffusersAVExecutor`**（三段式 8GB 分阶段卸载、`z_dim==48`、`low_cpu_mem_usage=True`、CPU 驻留分块 VAE、可选 `LTX-2`）、`FixedScheduleStepCache` MoE `expert_switch_step` 重置与 CFG 分支隔离、`VRAMStageGuard` `record_planner_decision`/RSS/`PrivateUsage`/`cudaMemGetInfo`、Lanczos 防塑料感混合、`BoundedRepairExecutor`、clean-room 音乐能量/静音与超分帧对齐检查、`studio_clean` 模式、`RationalCutFramePlan`（`Fraction`）以及 `eval_flywheel` kappa 95% CI / PASS 抽检 / 相关评委去重（`281/281` 单测，`AWE=0.0`；`R20-001` 离线实证 `0` 下载、`0` 克隆，Stage 2 诚实报 `blocked_dependency: no_local_video_model_found`）。
- **2026-12-22（`v0.4.4`）**：上线自主 **Design-Then-Lock 合成音色与场景音频设计器**（`CharacterVoiceBible`、`SceneAudioBlueprint`、`voice_designer.py`、BPM/调性自适应 4 轨底床、两阶段 `Qwen3-TTS-VoiceDesign` K=3 选角 → `Base` 锁定跨句音色，`0` 真人克隆；`R19-001` 实测本地进程内 `Qwen3.5-9B-Q4_K_M.gguf` + **`naturalness=96.24/100`**、`speaker_f0_cv=0.0566`、`stiff=[]`、`4,162.92 MiB`、零网络）；新增 `NativeDiffusersKeyframeExecutor`（Stage 1 进程内 `diffusers` 可选执行器）、分辨率相对光学缩放阈值（`1600px -> 3.2 px`）并同步 `ROADMAP.md`（`233/233` 单测）。
- **2026-12-22（`v0.4.3`）**：完成 `discuss.huggingface.co t/194294` `@John6666` 全部 5 项审计修复（`wan_graph.py` 5B 48ch 与 A14B 16ch 预设隔离、`Fraction` `plan_cuts`、纯 CPU 可测 `ltx_graph.py` `8n+1` 适配器、`style_lora_recipe.py` 空白帧与有限色板提醒拆分、`native_vram_stage.py` 峰值算子/清理前内存遥测与 `intermediate_canvas`）；新增整栈单残差 `step_cache.py`（致敬 `@bennylabs`）、零守护 `native_depth_parallax.py`（本地 `Depth-Anything-V2-Small` + `BiRefNet-Lite`）、`CameraOpticsSpec` Dolly vs Zoom 视差判据、`BeatGridSpec`/`plan_bpm_cuts`/`estimate_wav_bpm_pure_numpy`、`compile_reference_sheet_guard` 与 `compile_op_blueprint_timeline`（`212/212` 单测，`R18-001` 零网络实证 `12.0 eff_dps` 并检出 `DEFECT_FAKE_DOLLY_ZOOM_COLLAPSE`）。
- **2026-12-22（`v0.4.2`）**：修复 HF 主页 10 张 `resolve/main/docs/images/*.webp` 绝对路径（新增根路径回归测试）；上线 Protocol 原子化阶段执行器（`StageExecutionReport`、`NativeVoiceSynthesisExecutor`、`NativeVideoFinishExecutor`、`ctransformers` 懒加载，`R17-001` RTX 5060 零守护实测 `partial_executed`）；将 `DefectTrace` 下沉至 `L0 contracts.py` 消除 `critic -> harness` 反向依赖；融合 `DepthPlaneParallaxSpec`、纯 NumPy WCAG `4.5:1` 像素对比度审计、`eval_flywheel` 缺陷聚类与 Cohen's kappa 及 `plan_motion_density_budget`（`162/162` 单测）。
- **2026-12-22（`v0.4.1`）**：重写 4 语种 README、`HF_README.md` 与 `ARCHITECTURE.md`（诚实标注规划器与真实推理边界）；将 `NativeFilmEngine` 接入 `AnytimeDirector`（显式 `plan_only`），`DirectorIR` 接入活跃提示词方言与 `generation_units`，`story_critic.py` 接入 `audit_chinese_spoken_craft`，`run_critic_fuzz_gate()` 接入 Wave D 对抗 Fuzz（`9/9`），修复 `story_room.py` 德/日标题与原型识别、`flywheel_exporter.py` 失败封闭与多处 `allow_nan=False`。
- **2026-12-22（`v0.4.0`）**：上线零守护原生骨架（Wave C1）、5 层开源技能融合（Wave D0-D2）、`R16-001` RTX 5060 实测（`0` 守护调用、`spandrel` 4K `3.642x`、4 轨 + `-72.0 dB` *Ma* 留白）及 Wave D3.1 清零非雨景泄漏（`48->0`、`54->0`）。
- **2026-12-21（`v0.3.0`）**：原子契约（`TemporalGrid`/`MasterClock`/`StyleContract`）、自治 `StoryRoom`/`ShotDirector`/`G6`、MIT `motion-prompt` 词表（`168` 词）、`WorldMem` 道具守卫、`VIDEO.md` 探针与 `R12-001` 消缝及 RMS 修复。
- **2026-12-21（`v0.2.0`）**：`BackendRegistry`、`wan22_apache`（`4n+1`）、纯 NumPy `compositor_fx`、`style_lora_recipe`、中英德日意图解析与共形校准器。
- **2026-12-21（`v0.1.1`）**：原创 CC0 4 镜头黄金夕阳日漫实测短片（`7.75s`、`Real-CUGAN 4K`）与首版高分图版（`v0.4.2` 起统一重绘）。
- **2026-12-20（`v0.1.0`）**：首次 clean-room `Apache-2.0` 发布（`60/60` 单测、`AWE = 0.0`）。

---

## 引用

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Wish-to-Video local director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {1.0.0rc2},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

---

## 许可与上游声明

- **代码、配置、Schema、测试**：`Apache-2.0`（见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)）。
- **预览图与架构图**：为 `open-koma` 原创生成的 CC0 图像；仓库不包含任何模型权重或非可再分发上游切片。
- **外部模型权重**（`MiniMax-H3` 与 Turbo LoRA 属 **`MiniMax-H3 Community License`**，非 Apache-2.0；可选 `SeedVR2-3B`、`Qwen3-TTS-VoiceDesign`、`CosyVoice3` 为 `Apache-2.0`；`Real-CUGAN` 与 `TAEH3` 为 `MIT`）：请用户直接从上游拉取。详情见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。

[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
