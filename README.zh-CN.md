# open-koma

[English](README.md) | [Deutsch](README.de.md) | [中文](README.zh-CN.md) | [日本語](README.ja.md)

**你的显卡，你的导演。**
Apache-2.0 开源、零抽卡本地视频导演框架：在 8GB 消费级显卡上把一句话编译成可控日漫分镜，打破闭源 API 高收费垄断。

![open-koma 12 秒预览](promo_video/dist/open_koma_readme_teaser_12s.gif)

[![open-koma Keynote 封面](promo_video/dist/cover_16x9.png)](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)

完整 60fps 中英双语 `16:9`（`1920x1080`，50s）与 `9:16`（`1080x1920`，42s）发布片位于 [GitHub Releases v0.1.0](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)。

- **开源协议**：本仓库源码、配置 Schema、文档与测试全部采用 `Apache-2.0`。**不包含任何模型权重或媒体二进制文件**。外部模型（`MiniMax-H3`、`SeedVR2`、`Qwen3-TTS-VoiceDesign`、`CosyVoice3`、`Real-CUGAN`、`TAEH3`）由用户按各自上游协议自行下载（详见 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)）。
- **当前状态**：`v0.1.0` alpha。离线 CPU 测试（独立仓 `60/60`；上游工作室全量 `349/349`）、对抗 Fuzzer（`AWE = 0.0`）以及 RTX 5060 8GB 笔记本 Wave 6/6B 实机测试均已完成。
- **链接**：[GitHub](https://github.com/jjjjjjjjnnjnn/open-koma) | [Hugging Face](https://huggingface.co/JiajunRong/open-koma)

---

## 解决什么问题

闭源视频 API 按次计费、返回不可编辑的黑盒成片。发卡歪了、配角僵成纸片人、参考音是老气播音腔、或者边缘过曝，只能继续盲抽重跑，既烧额度又没有确定性修复路径。

`open-koma` 把“导演编排”和“底层像素采样”拆开：

1. **Wish-Brain（`koma_h3/wish_brain/`）**：把一句话解析成 `17k+5` 帧网格分块，并行发散 `K=5` 套差异化方案，自动扣罚老套视觉/文案陈词，输出带 `1.3-2.2s` `<|cutoff|>` 子镜头与听者反应接力（`受けの芝居`）的六段式提示词。
2. **Voice-First 选角与分轨 ADR（`koma_h3/audio_acting/`）**：按音高区间与 `4–10kHz` 空气感筛选配音试音（`voice_caster.py`）；拦截年龄音域不符或播音腔参考音防止污染 `<Audio 1>`（`acting_router.py`）；用 `25ms` RMS 静音掩码提取干净环境雨声底噪，防止尾音泄露形成重影回声，再用分轨电容麦 ADR 链 + 侧链闪避 + `-1.0 dBFS` 真峰值限幅合成（`scene_acoustic_mixer.py`）。
3. **Harness（`koma_h3/harness/`）**：规范哈希 Pareto DAG；Split-Conformal 双阈值裁剪 + Clopper-Pearson 审计状态机（`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`）；CRC32 mmap Engram 库；按 `defect_code` 路由到定向修补动作（禁用盲目 reroll）。
4. **Critic 与对抗 Fuzzer（`koma_h3/critic/`）**：5 轴硬门禁，内置对抗 Fuzz 保证 `AWE == 0.0`、`false_rejects == 0`。
5. **Runtime 与双档 4K（`koma_h3/runtime/`）**：输出 `UnetLoaderGGUFDynamicVRAM` ComfyUI API 工作流，支持三段式卸载、Frame-0 `AddGuide` 锁光与音频锚点，以及双档 4K 超分（8GB 实测优选 `Real-CUGAN 2x` MIT；16–24GB+ 可用 `SeedVR2-3B INT8` Apache-2.0）。

---

## 架构图

```mermaid
flowchart LR
    W["一句话需求 (CLI)"] --> WB["Wish-Brain: K=5 发散 + 去套路"]
    WB --> IR["Director IR (17k+5 分块, 1.3-2.2s 子镜头)"]
    IR --> VC["Voice-First 选角 + 分轨 ADR (-1.0 dBFS)"]
    IR --> RT["ComfyUI 工作流 (三段式卸载)"]
    VC --> RT
    RT --> CP["Conformal 早停 + 审计门禁"]
    CP --> CG["5 轴硬 Critic (AWE = 0.0)"]
    CG -->|"defect_code"| SR["定向修补路由 (禁用盲抽)"]
    SR --> RT
    CG -->|"pass"| UP["双档 4K (Real-CUGAN 8GB / SeedVR2 16-24GB+)"]
    UP --> OUT["Hero Package + MP4 (-1.0 dBFS)"]
```

---

## 硬件档位表（`config/h3_profiles.json` v1.1）

| 档位 | GPU / 内存 | 默认 DiT 加载器 | Draft / Hero / 导出 | 卸载策略 | 默认超分 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`**（默认） | RTX 5060 8GB 笔记本（`sm_120`），31.64 GiB 内存 | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 三段卸载，`fast_disk=False` | `real_cugan`（8GB 实测通过） |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090（`sm_89`），24GB 显存，48 GiB 内存 | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 三段卸载（优先 `FP8` DiT） | `seedvr2` |
| **`tier_48gb_plus`** | 48GB+ 工作站（`sm_90`/`sm_120`），96 GiB 内存 | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | 常驻管线 | `seedvr2` |

---

## 实测数据（RTX 5060 笔记本 8GB / 32GB Windows 内存）

所有实机运行均关闭 `--fast-disk`（`fast_disk=False`），结束后确认 `LISTEN_8188=0`。32GB 笔记本主机内存峰值达到 **`31.7–32.3 GiB`**，跑大图前建议关掉重型浏览器。

| 项目 | 实测结果 | 备注 |
| :--- | :--- | :--- |
| 独立仓 `open-koma` 离线 CPU 单测 | **60/60 通过**（`CUDA_VISIBLE_DEVICES=-1`，零顶层 `torch`） | 上游工作室全量：`349/349` 通过 |
| Critic 对抗 Fuzz | **`AWE = 0.0`**，`0` 误杀（拦截 `25/25`，放行 `6/6`） | `run_critic_fuzz_gate()` |
| 模型清单 schema `1.2`（`10` 文件，`35.7458 GiB`） | 文件头与 SHA-256 已核验（本仓 `0` 权重） | `config/h3_model_manifest.json` |
| 主推方案 `arm_e_male_adr`（`1024x576x124f @ 24fps`，`8-step`） | **提示 `463.78s` / 总计 `491.64s`**，`VRAM 7,570 MiB`，`RAM 31,738.68 MiB` | `frozen=0.0`，`luma_jump=0.639`，ADR `peak=-4.602 dBFS`，`clip=0.0` |
| 联合音视频基线 `arm_b_native_youth_voice`（`1024x576x124f`） | 提示 `497.58s` / 总计 `534.16s`，`VRAM 7,540 MiB` | `peak=-1.411 dBFS`，`clip=0.0` |
| Voice-First 选角（`Qwen3-TTS-12Hz-1.7B-VoiceDesign`，Apache-2.0） | `63s` 批量跑 5 条正向描述试音；冠军 **`85.03 / 129.3 Hz`** | `air 2.78%`，`tts_risk=0.0`，自动拒掉播音腔与翻车高音 |
| **`Real-CUGAN 4K`**（`3840x2160 @ 24fps`，`124f`，8GB 胜出） | **`618.89s`**，`VRAM 3,502 MiB`，成片 `14.63 MiB` | `peak=-1.461 dBFS`，`clip=0.0` |
| `SeedVR2-3B INT8` 4K（8GB 上 `17f` 分块） | `VRAM 7,837 MiB`，每 `17f` 分块 `>420s` | 超出 8GB 实用预算，建议 **`16–24GB+` 显卡** |
| 动画节奏抽帧（`on-2s`） | **`16.26 -> 12.0 eff_dps`**（独立画面 `84 -> 62`） | `on_2s_pct: 100.0%`，落入商业动画基准带 |

### 实测证伪清单（踩过的坑）

| 尝试方案 | 实际结果 | 处理 |
| :--- | :--- | :--- |
| Windows NVMe + 32GB 内存开 `--fast-disk` | `148.2s/it`（慢 `3.7x`），内存未降（`32,227.1 MiB`） | 固定 `fast_disk=False` |
| `12-step` 基座模型 `CFG=1.0`（`arm_c`） | 音频几乎失真静音（`rms=-39.772 dBFS`） | 联合 AV 保持 `8-step` Turbo |
| 把 `93.5 Hz` 老气播音腔 TTS 塞进 `<Audio 1>` | 污染角色年龄与音色 | 增加音域守卫 + Voice-First 选角 |
| VoiceDesign 里写否定词 / Hz 数字 / 声学术语 | 青年男声跳变至 `210.6–403.0 Hz` | 改用正向自然口语描述 |
| 冷门画风零样本直出（`BV1TsUHzjE4g`） | 画面风格漂移 | 标明 `unseen_style_requires_few_shot_lora: true` |

---

## 快速上手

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

按需下载外部权重（先看 [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) 里的协议边界）：

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 已知边界与局限

- **冷门画风 LoRA 缺口（`BV1TsUHzjE4g`）**：`v0.1.0` 尚未自动化少样本风格 LoRA 训练。
- **8GB 笔记本边界**：`Real-CUGAN 4K` 可稳跑；`SeedVR2-3B INT8` 更适合 `16–24GB+` 显存。主机内存峰值逼近 `32GB`，阶段间必须调用 `/free`。
- **协议分离**：本仓库代码是 `Apache-2.0`；外部 `MiniMax-H3` 与 LightX2V Turbo LoRA 走 **MiniMax-H3 Community License**。
- **仓库不附带素材与权重**：`bench_h3_roofline.py --dry-run` 会如实返回 `anchors_present: false`。

## 参与贡献与安全

[`CONTRIBUTING.md`](CONTRIBUTING.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`SECURITY.md`](SECURITY.md) | [`ROADMAP.md`](ROADMAP.md) | [`NOTICE`](NOTICE) | [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
