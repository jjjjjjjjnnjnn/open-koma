<h1 align="center">open-koma</h1>

<p align="center">
  <strong>你的显卡，你的导演。</strong><br/>
  Apache-2.0 开源、零抽卡本地视频导演框架：在 8GB 消费级显卡上把一句话编译成可控日漫分镜，打破闭源 API 高收费垄断。
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4镜头黄金夕阳日漫实测演示（1280x720 @ 12fps on-2s，源自 Real-CUGAN 4K 超分母版）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-a65d37?style=flat-square" alt="Release v0.1.1"/></a>
  <a href="#实测数据"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#-快速上手"><img src="https://img.shields.io/badge/CPU%20tests-60%2F60%20PASS-567846?style=flat-square" alt="CPU tests: 60/60 PASS"/></a>
  <a href="#实测数据"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#-更新动态">更新</a> ·
  <a href="#-流程拆解">流程</a> ·
  <a href="#-快速上手">快速上手</a> ·
  <a href="#-输出产物">输出产物</a> ·
  <a href="#实测数据">实测数据</a> ·
  <a href="#踩坑证伪与已知边界">局限</a> ·
  <a href="#-引用">引用</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 🔥 更新动态

- **2026-12-21（`v0.1.1`）**：全部占位图替换为原创 CC0 **4 镜头黄金夕阳日漫实测短片**（`7.75s`、`93` 张唯一 `on-2s` 画格 @ `12.0 eff_dps`，双 DiT + `Qwen-Image-Edit` 锁角色 + `MiniMax-H3` + `Real-CUGAN 4K 3840x2160` + `Satsuei` 后期；主页 `1280x720` 动态展示，Release 附完整 `4K`/`1080p` MP4），重渲 **`v3.1` 融合玄黑鎏金版** 60fps 发布片（7 幕功能结构 + `BV1dwad6cEH8` 图谱细线 + 原创 `113 BPM` 配乐与 `--custom-bgm`），第二层测试标牌更新为 `60/60`，并升级全部 10 张高分辨率玄黑鎏金 `docs/images/*.webp` 图版。
- **2026-12-20（`v0.1.0`）**：首次 clean-room `Apache-2.0` 发布（仅含源码，零模型权重），离线 CPU 单测 `60/60`（上游工作室全量 `349/349`）、对抗 Critic Fuzz `AWE = 0.0` 及 RTX 5060 笔记本 8GB Wave 6/6B 实机测通。

---

**一句话，一张图，你的硬件。**
闭源视频 API 按次收费、返回不可编辑的黑盒成片：发卡歪了、配角僵成木头、或者一句台词爆音，只能再交钱盲抽。`open-koma` 把导演编排、选角混音、质检和定向修补拆出像素采样器，让 8GB 笔记本也能在本地把控分镜与音画。

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 天台夕阳与驶过电车" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 过肩逆光回眸" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 绯红领结与微风飘发" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 夕阳微笑特写" width="24%"/></a>
</p>

---

## 🧭 流程拆解

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma 端到端架构图" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · 规划 6 格分镜</strong><br/>
      Wish-Brain 把一句话编译成 <code>17k+5</code> 帧对齐分块与 <code>K=5</code> 套差异化方案，扣罚陈词，并切出带听者反应接力（<code>受けの芝居</code>）的 <code>1.3-2.2s</code> <code>&lt;|cutoff|&gt;</code> 子镜头。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="步骤 01 分镜规划" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · 质检与定向修补</strong><br/>
      纯 NumPy 五轴 Critic 拦截曝光跳变、色差紫边、白边过曝与人物冻结（<code>25/25</code> 对抗样本全抓，<code>AWE = 0.0</code>），按缺陷码路由到局部修补，禁用盲抽。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="步骤 02 质检与定向修补" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First 分轨 ADR</strong><br/>
      自动选角把青年男声锁进 <code>110-185 Hz</code>（冠军 <code>129.3 Hz</code>，得分 <code>85.03</code>，空气感 <code>2.78%</code>），拦截 <code>93.5 Hz</code> 播音腔参考音；用 <code>25ms</code> RMS 掩码提取干净雨声底噪，侧链闪避 <code>-4.5 dB</code>、峰值限幅 <code>-1.0 dBFS</code>。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="步骤 03 Voice-First 选角与分轨 ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K 与二拍节奏</strong><br/>
      流式 <code>Real-CUGAN 4K</code>（<code>MIT</code>）在 8GB 显卡上用 <code>618.89s</code> / <code>3,502 MiB</code> 显存将 <code>1024x576</code> 放大至 <code>3840x2160</code>（<code>SeedVR2-3B INT8</code> 面向 <code>16-24GB+</code>）；节奏重采样锁定 <code>on-2s</code>（<code>12.0 eff_dps</code>）。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="步骤 04 Real-CUGAN 4K 1:1 放大对比" width="100%"/></a>
    </td>
  </tr>
</table>

<p align="center">
  顶部动态预览（<code>1280x720 @ 12fps on-2s</code>，4 镜头）下采样自本机 RTX 5060 实测的 <code>Real-CUGAN 4K</code>（<code>3840x2160</code>）日漫母版（<code>open_koma_anime_showcase_4k.mp4</code> 与 <code>1080p</code>），与 <code>v3.1</code> 融合玄黑鎏金 60fps 发布片一并发布于 <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">GitHub Releases v0.1.1</a>。
</p>

---

## ⚡ 快速上手

### 5 分钟离线 CPU 模式（零显卡、零权重）

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Linux / macOS（Windows PowerShell 先执行 $env:CUDA_VISIBLE_DEVICES='-1'）
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py

open-koma \
  --wish "做一个像世界渲染大赛一样有创新性、零AI味的40秒日漫雨夜短片" \
  --resolution 4k \
  --upscaler auto \
  --blocks 1 \
  --steps 8 \
  --dry-run \
  --json
```

`koma-wish` 是 `open-koma` 的等效命令。无需权重校验 ComfyUI 工作流拓扑：

```bash
python -X utf8 -B scripts/bench_h3_roofline.py --dry-run
```

### 按需下载外部权重（用户本地触发）

请先阅读 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)，确认 **MiniMax-H3 Community License** 条款及地域限制。

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 📦 输出产物

```text
open-koma_run/
├── hero_package.json          # Director IR、17k+5 分块、K=5 方案与去套路评分
├── workflow_api.json          # UnetLoaderGGUFDynamicVRAM 工作流（三段卸载）
├── critic_report.json         # 五轴硬门禁、Conformal 状态机与 AWE Fuzz 记录
├── voice_cast_audit.json      # F0 音域 / 4-10kHz 空气感 / 播音腔拦截日志
├── audio_adr_master.wav       # 分轨电容麦 ADR + -4.5 dB 雨声闪避（-1.0 dBFS 限幅）
├── shots_1024x576/            # 单镜头切片与 Frame-0 AddGuide 光照锚点
└── final_4k_on2s.mp4          # Real-CUGAN 4K（3840x2160）+ on-2s 节奏（12.0 eff_dps）
```

---

## 实测数据

以下数据来自 **RTX 5060 笔记本 8GB（`sm_120`）/ 32GB Windows 内存** 实机运行（`fast_disk=False`，结束确认 `LISTEN_8188=0`）。主机内存峰值 **`31.7-32.3 GiB`**。

| 项目 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| 独立仓 `open-koma` 离线 CPU 单测 | **60/60 通过**（`CUDA_VISIBLE_DEVICES=-1`，零顶层 `torch`） | 上游工作室全量：`349/349` 通过 |
| Critic 对抗 Fuzz | **`AWE = 0.0`**，`0` 误杀（拦截 `25/25`，放行 `6/6`） | `run_critic_fuzz_gate()` |
| 模型清单 schema `1.2`（`10` 文件，`35.7458 GiB`） | 文件头与 SHA-256 已核验（本仓 `0` 权重） | `config/h3_model_manifest.json` |
| 主推方案 `arm_e_male_adr`（`1024x576x124f @ 24fps`，`8-step`） | **提示 `463.78s` / 总计 `491.64s`**，`VRAM 7,570 MiB`，`RAM 31,738.68 MiB` | `frozen=0.0`，`luma_jump=0.639`，ADR `peak=-4.602 dBFS`，`clip=0.0` |
| 联合音视频基线 `arm_b_native_youth_voice` | 提示 `497.58s` / 总计 `534.16s`，`VRAM 7,540 MiB` | `peak=-1.411 dBFS`，`clip=0.0` |
| Voice-First 选角（`Qwen3-TTS-12Hz-1.7B-VoiceDesign`，Apache-2.0） | `63s` 跑 5 条正向试音；冠军 **`85.03 / 129.3 Hz`** | `air 2.78%`，`tts_risk=0.0` |
| **`Real-CUGAN 4K`**（`3840x2160 @ 24fps`，`124f`，8GB 胜出） | **`618.89s`**，`VRAM 3,502 MiB`，成片 `14.63 MiB` | `peak=-1.461 dBFS`，`clip=0.0` |
| `SeedVR2-3B INT8` 4K（8GB `17f` 分块） | `VRAM 7,837 MiB`，每 `17f` 分块 `>420s` | 建议 **`16-24GB+` 显卡** |
| 动画节奏重采样（`on-2s`） | **`16.26 -> 12.0 eff_dps`**（独立画面 `84 -> 62`） | `on_2s_pct: 100.0%` |

### 硬件档位（`config/h3_profiles.json` v1.1）

| 档位 | GPU / 内存 | 默认 DiT 加载器 | Draft / Hero / 导出 | 卸载策略 | 默认超分 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8GB（`sm_120`），31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 三段卸载，`fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090（`sm_89`），24GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 三段卸载（优先 `FP8`） | `seedvr2` |
| **`tier_48gb_plus`** | 48GB+（`sm_90`/`sm_120`），96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | 常驻 | `seedvr2` |

---

## 踩坑证伪与已知边界

| 尝试方案 | 实际结果 | 处理 |
| :--- | :--- | :--- |
| Windows NVMe + 32GB 内存开 `--fast-disk` | `148.2s/it`（慢 `3.7x`），`RAM 32,227.1 MiB` | 固定 `fast_disk=False` |
| `12-step` 基座模型 `CFG=1.0`（`arm_c`） | 音频几乎静音失真（`rms=-39.772 dBFS`） | 联合 AV 保持 `8-step` Turbo |
| 把 `93.5 Hz` 老气播音腔 TTS 塞进 `<Audio 1>` | 污染角色年龄音域 | 增加音域守卫 + Voice-First 选角 |
| VoiceDesign 里写否定词 / Hz 数字 / 术语 | 青年男声跳变到 `210.6-403.0 Hz` | 改用正向自然口语描述 |
| 8GB 笔记本跑 `SeedVR2-3B INT8` 4K | `VRAM 7,837 MiB`，每 `17f` `>420s` | 8GB 走 `Real-CUGAN`；`SeedVR2` 留给 `16-24GB+` |
| 冷门画风零样本直出（`BV1TsUHzjE4g`） | 画风漂移 | 标明 `unseen_style_requires_few_shot_lora: true` |

其余边界：仓库不附带任何权重与素材（`bench_h3_roofline.py --dry-run` 如实返回 `anchors_present: false`）；32GB 笔记本跑 Ref2VA 时内存峰值逼近 `31.7-32.3 GiB`，阶段间需调用 `/free`；节奏门禁面向 `on-2s`/`on-3s` 日漫有限动画（`10.9-13.4 eff_dps`），而非 60fps 实拍视频。

---

## 📝 引用

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Apache-2.0, zero-gacha local video director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {0.1.1},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

---

## 协议与上游声明

- **源码、配置、Schema、测试**：`Apache-2.0`（[`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)）。
- **文档配图与预览**：为 `open-koma` 原创生成的 CC0 雨夜站台日漫静帧与实测图，不包含任何 `MiniMax-H3` 权重或不可再分发上游演示视频。
- **外部模型**（`MiniMax-H3` 与 LightX2V Turbo LoRA 走 **`MiniMax-H3 Community License`**，非 Apache-2.0；`SeedVR2-3B`、`Qwen3-TTS-VoiceDesign`、`CosyVoice3` 为 `Apache-2.0`；`Real-CUGAN`、`TAEH3` 为 `MIT`）：均由用户自行从上游获取，详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。

[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
