<h1 align="center">open-koma</h1>

<p align="center">
  <strong>一言で映像化。高額なクローズド独占を打破。</strong><br/>
  願いを一行入力するだけで、自分の 8GB GPU が脚本・コンテ・検査・局所修復まで完結。Apache-2.0、ガチャ課金ゼロ。
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4 カット夕景アニメ実測プレビュー（1280x720 @ 12fps on-2s、Real-CUGAN 4K 由来）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v1.0.0-rc2"><img src="https://img.shields.io/badge/release-v1.0.0--rc2-a65d37?style=flat-square" alt="Release v1.0.0-rc2"/></a>
  <a href="#実測ベンチマークrtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#5-分クイックスタート"><img src="https://img.shields.io/badge/CPU%20tests-365%2F365%20PASS-567846?style=flat-square" alt="CPU tests: 365/365 PASS"/></a>
  <a href="#実測ベンチマークrtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#なぜローカルの wish-to-video なのか">比較</a> ·
  <a href="#一言が映像になるまでの-5-段階">流れ</a> ·
  <a href="#今そのまま動く範囲正直な成熟度表">成熟度</a> ·
  <a href="#5-分クイックスタート">クイックスタート</a> ·
  <a href="#実測ベンチマークrtx-5060-laptop-8-gb">ベンチマーク</a> ·
  <a href="#既知の反証と制限">制限</a> ·
  <a href="#更新履歴">更新</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## なぜローカルの Wish-to-Video なのか

| 比較項目 | クローズド動画 API（ガチャ課金独占） | 手動 40 ノードのローカル構成 | `open-koma`（ローカル Wish-to-Video） |
| :--- | :--- | :--- | :--- |
| **10 テイクのコスト** | 生成と再試行ごとに課金。失敗分も積み上がる | 電気代のみ。ただしノード修正と手作業に数時間 | 電気代のみ。`Apache-2.0`、重み同梱なし、API 利用料ゼロ |
| **1 フレーム・1 セリフの修正** | 全尺を再課金して引き直し、他が崩れないよう祈る | マスク手作業とノードの再配線 | `19` 種の局所修復ルート（`surgical_repair.py`）。盲目リロール禁止 |
| **演出と脚本設計** | 単発プロンプト運任せ。反転やサブテキスト制御なし | 外部シートとレンダーグラフが分断 | 5 段階 `StoryRoom`、3 層 `ShotDirector`、`ColorScript`、`Axis180`、`G6` 検査 |
| **ロックイン** | ブラックボックスの制限とクローズド重み | サーバー版に強く依存する脆弱なノード網 | `Apache-2.0` ハーネス、4 プロンプト方言、オープン重み差し替え可（`--apache-only`） |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 夕景の屋上と通過列車" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 逆光の肩越しターン" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 赤いリボンと揺れる髪" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 笑顔カット" width="24%"/></a>
</p>

---

## 一言が映像になるまでの 5 段階

上の 4 カット・`7.75s` 作品の元になった非雨景の願い：`"夕暮れの屋上、通勤列車が通り過ぎ、静かに振り向いて微笑む。"`

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma 5 段階パイプライン図" width="100%"/>
</p>

1. **`StoryRoom` 5 段階脚本 + `G6`（`story_room.py`, `story_critic.py`）**
   願い適応型 6 種のアーキタイプから 1 つを選び、願いの固有名詞（`屋上`、`通勤列車`、`振り向き`、`微笑み`）だけを抽出。自由文生成（`temp=0.90`, `top_p=0.92`、JSON 縛りなし）で単一クライマックスと伏線回収（`value_turn`, `subtext_layers`, `echo_prop`, `open_loop_hook`）を組み、`script_anti_ai` を通して制約密度を `<= 30%` に圧縮します。`G6` は最大 `3` 回まで自動で書き直します。
2. **`ShotDirector` 3 層演出、`ColorScript`、`Axis180`、4 方言 `DirectorIR`（`shot_director.py`, `director_ir.py`）**
   サイズ設計（`WS -> MCU -> ECU -> CU`、`28/50/85/85 mm`）、3 層配置（手前に手すり、中景に人物、奥に夕日と雲）、黄金色 1 本の `ColorScript`、`FLAT_2D_UNSAFE_MOVES` の安全な置き換え、`validate_axis_180_continuity` を計画。`17k+5`（`minimax_h3`）または `4n+1`（`wan22_apache`）に揃え、`G1`/`G2` の `generation_units` と 4 方言プロンプト（`minimax_h3`, 100 語以下無音の `wan22_apache`, 肯定形 `seedance_style`, `kling_style`）を出力します。
3. **音声先行キャスティング + 4 ステム `DX/MX/FX/AMX` + *間*（`koma_h3/audio_acting/`）**
   `require_synthetic_or_cc0_anchor=True`（実在個人の声クローン禁止）を徹底し、`(S1)`/`(S2)` 割り当て、環境音欄からのセリフ指標除去、不変 `FourBedStemManifest`（`mx`/`amx`）、接触音限定フォーリー、コサインフェードの *間* ポケット（`R16-001` で `72.0 dB` 減衰）、`-2.5 dBFS` プリ AAC ヘッドルームを実行します。
4. **接続補間、4K アップスケール、`on-2s` リズム（`koma_h3/runtime/`）**
   `PrefixStream 39f` によりブロック境界の輝度差を `5.454 -> 0.810`（`R12-001` `-85.1%`）へ抑制。インプロセス `spandrel` `2xHFA2kReal-CUGAN`（`MIT`）で `3840x2160` 化し、`anime_cadence_engine.py` で `10.9-13.4 eff_dps` のアニメ調リズムに合わせます。
5. **`G1–G6` 検査、19 ルート局所修復、階層 `VIDEO.md`（`critic/`, `harness/`, `reverse/`）**
   白飛び（`<= 215.0`）、擬似静止（`dead_freeze_motion`）、意図的黒フレーム除外、文字ごちゃつき、VBench-2.0 一貫性、`axis_180_flip` を検査。`19` 種の修復ルート（`DEFECT_TO_REPAIR_ACTION`）で局所修正し、軽量 `VIDEO.md` + `video/*.md` を生成します。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · カット設計と 3 層配置</strong><br/>
      <code>StoryRoom</code>、<code>K=5</code> 案比較、<code>17k+5</code>/<code>4n+1</code> 整列、<code>&lt;|cutoff|&gt;</code> で区切る 4 つの屋上カット（<code>1.25s</code> / <code>1.75s</code> / <code>1.67s</code> / <code>3.08s</code>）。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="ステップ 01 コンテ設計" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · 検出と 19 ルート修復</strong><br/>
      純 NumPy 検査器がグレア・色収差・白縁・静止人物・イマジナリーライン違反を捕捉（<code>34/34</code> エクスプロイト：<code>25</code> G1-G5 + <code>9</code> Wave D、<code>AWE = 0.0</code>）。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="ステップ 02 品質検査と修復" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · 音声先行と 4 ステム</strong><br/>
      合成音声のオーディション（<code>110-185 Hz</code> 帯、<code>129.3 Hz</code> / <code>85.03</code>）、<code>mx</code>/<code>amx</code> 固定、接触フォーリー限定、クリックなし <em>間</em> ポケット（<code>-72.0 dB</code>）。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="ステップ 03 音声先行キャスティング" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K と on-2s</strong><br/>
      インプロセス <code>spandrel</code> <code>Real-CUGAN 4K</code>（<code>MIT</code>）で 8GB 上に <code>3840x2160</code>（シャープネス <code>2.45x</code>-<code>3.64x</code>、<code>SeedVR2-3B INT8</code> は <code>16-24GB+</code> 向け）。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="ステップ 04 Real-CUGAN 4K 比較" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 今そのまま動く範囲（正直な成熟度表）

| 工程 | 現状（`v0.5.0`） | ComfyUI サーバー不要？ | 補足 |
| :--- | :--- | :--- | :--- |
| 願い -> `StoryRoom` -> `ShotDirector` -> 4 方言 `DirectorIR` -> `G6` | **実ローカル GGUF（`R19-001` / `R20-001`）+ テンプレート** | はい（通信 `0`） | `Qwen3.5-9B-Q4_K_M.gguf` で話者整合（`修表匠`）、台詞層リライト、感情アーク平滑、`SceneAudioBlueprint`（フォーリー `4`・*間* `3`） |
| `G1-G6`、Wave D/H 監査、`BoundedRepairExecutor`、`VIDEO.md` | **実 CPU（NumPy/stdlib）** | はい | トップレベル `torch` なし、`AWE = 0.0`、`0` 誤検出、kappa 95% CI・10% PASS 抽出 |
| 3 レジスタ SSR 音声（`Qwen3-TTS`）+ 4 ステム + *間* | **実ローカル実行器（`R17-001` / `R20-001`）** | はい（デーモン `0`） | ASCII ファイル名（`spk_1e450418_take_01..03.wav`）、優勝 **`94.78`**、自然さ **`87.71/100`**（`R19-001`：`96.24`）、クローン `0` |
| `Real-CUGAN 4K`（`spandrel` + Lanczos ブレンド）・`comfy_kitchen` | **実 RTX 5060 GPU** | はい | `12f` 4K `58.432s`（`2.446x`）、フレーム整合チェック、WCAG `11.361`/`7.254` |
| `NativeDiffusersAVExecutor`（`Wan2.2-TI2V-5B` / 任意 `LTX-2`） | **インプロセス実行器（`R20-001`：`blocked_dependency`）** | はい（`local_files_only=True`） | 3 段階 8GB ステージング・CPU 退避タイル VAE・CFG キャッシュ分離。未キャッシュ時は正直に `no_local_video_model_found`（DL `0`） |
| 表現力 TTS 合成（`CosyVoice3` / `Qwen3-TTS`） | **サブプロセス / 依存ブロック** | はい | `Qwen3-TTS-1.7B` は `.venv_tts` で動作、`CosyVoice3` は `torch==2.3.1+cu121` 固定で `BLOCKED_RUNTIME_DEP` |

---

## 5 分クイックスタート

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py

open-koma \
  --wish "黒猫とマイクの20秒アニメ短編、机の近くで可愛い微表情" \
  --backend wan22_apache \
  --apache-only \
  --dry-run \
  --json
```

`koma-wish` は `open-koma` の別名です。全 26 フラグは [`ARCHITECTURE.md`](ARCHITECTURE.md) に記載しています。

### 主な CLI フラグ（`scripts/wish.py`）

| フラグ | 既定値 | 用途 |
| :--- | :--- | :--- |
| `--wish` | 必須 | 願い文（`EN` / `ZH` / `DE` / `JA`） |
| `--execution-mode` | `native` | `native`（ゼロデーモン計画）または `external_legacy` |
| `--backend` | `auto` | `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream`, `wan22_apache`, `longlive_v2_apache`, `code_render_spec` |
| `--apache-only` | `false` | `Apache-2.0` 重みバックエンドのみに制限 |
| `--resolution` / `--upscaler` | `auto` / `auto` | `480p`..`4k`、`real_cugan` / `seedvr2` |
| `--blocks` / `--steps` | `auto` / `auto` | ブロック数（`1-6`）とステップ数（`4`, `8`, `12`） |
| `--native-llm-gguf` | `None` | Stage 0 執筆用の任意ローカル `.gguf` パス |
| `--offline-story` / `--dry-run` / `--json` | `false` | 完全オフライン執筆、GPU なし検証、JSON 出力 |

### 出力ディレクトリ

```text
open-koma_run/
├── hero_package.json     # Director IR, StoryScript, ColorScript, G6, NativeFilmEngine 計画, トレース
├── wish_spec.json        # 言語判定, 意図フラグ, 光学制約, MotionLexicon 語彙
└── director_ir.json      # 時間グリッド整列ブロック, active_dialect_prompts, generation_units, planned_holds
```

---

## 実測ベンチマーク（RTX 5060 Laptop 8 GB）

測定環境：**RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM**（`fast_disk=False`、終了時 `LISTEN_8188=0`）：

| 検証項目 | 実測結果 | 補足 |
| :--- | :--- | :--- |
| `open-koma` 単体 CPU テスト | **`281/281` PASS**（`74.349s`、トップレベル `torch` なし） | バイナリ合計 `14.352 MiB`（`< 18.0 MiB`） |
| Critic 敵対的ファズ | **`AWE = 0.0`**, 誤検出 `0`（`25/25` G1-G5 + `9/9` Wave D） | `run_critic_fuzz_gate()` |
| **`R20-001` Wave H オフライン実測** | 通信 `0`・DL `0`・クローン `0`・ASCII のみ（`spk_1e450418_take_01..03.wav`）、`C: 154.29 GiB`：Stage 0 `Qwen3.5-9B`（`offline_story=False`, `538.866s`, `10/10` 韻律, フォーリー `4`/ *間* `3`）+ Stage 3 優勝 **`94.78`**・自然さ **`87.71/100`**（`4,202.19 MiB`）+ Stage 2 `blocked_dependency`（`no_local_video_model_found`, RSS `8,312.41 -> 300.75 MiB`） | `b01` 息多め `2/5=0.40` 検出、`post_aac=null`（PATH に `ffmpeg` なし）、`device_used_peak_mib=null`（`torch 2.12.0+cpu`） |
| **`R19-001` Stage 0 GGUF + 音声ロック** | `Qwen3.5-9B-Q4_K_M.gguf` + `Qwen3-TTS` `VoiceDesign K=3` → `Base`（`44.636s`, `4,162.92 MiB`）、**`96.24/100`**, `speaker_f0_cv=0.0566` | 通信 `0`・クローン `0` |
| **`R17-001` ゼロデーモン Stage 3 実行** | **HTTP/socket `0` 回**, DL `0`, `partial_executed`: `Qwen3-TTS` `4` 文（`4,095.58 MiB`, `-2.5578 dBTP`, RMS `4.681->0.0 dB`, 4 ステム不変 + *間*）+ `spandrel` 4K `12f`（`58.432s`, `2,010.91 MiB`, bicubic 4K 比 **`2.446x`**, WCAG `11.361`/`7.254`） | `stage_0/1/2` は `plan_only` のまま明示 |
| **`R16-001` ゼロデーモン + `spandrel` 4K** | `:11434` 稼働下で **socket/`urlopen` `0` 回**；**`2xHFA2kReal-CUGAN`** 4K **`1.182s`**（`2,048.68 MiB`）、`LapVar 3.62 -> 13.19`（**`3.642x`**） | `5/5` `comfy_kitchen` カーネル（`sol_attn 3.764 ms`, `nvfp4 4.947 ms`, `MAE=0.0716`） |
| **`R16-001` 4 ステム + *間*** | **`72.0 dB`** 減衰、`mx`/`amx` 不変、AAC 後 **`-5.8206 dBTP`** | `R14-001` 合成 WAV（実在声クローン `0`） |
| **`R16-001` D3.1 非雨景リーク削減** | 雨/天候/寒色リーク **`48 -> 0`**、環境音 **`54 -> 0`**、照明ロック **`3 -> 0`** | 非雨景 3 件（`b4f4f51 -> 8b7cefe`） |
| **`R15-001` 非雨景 2 ブロック E2E** | B1 `84.53`, B2 **`92.98`**、RMS **`5.941 -> 0.000 dB`**、`-7.7927 dBTP` | `~5s` あたり `472-528s`、`VRAM 7,380 MiB`、`eff_dps=5.51` |
| **`R14-001` Qwen3-TTS-1.7B** | `4` 文 **`47s`**（`VRAM 4,276 MiB`）、`-2.8436 dBTP` | `CosyVoice3`（`5.0543 GiB`）`BLOCKED_RUNTIME_DEP` |
| **`R12-001` `PrefixStream 39f`** | 境界輝度差 **`5.454 -> 0.810`（`-85.1%`）**、6f **`5.925 -> 1.021`** | `MAE 5.922 -> 2.939`、クラッシュ `0` |
| **`Real-CUGAN 4K`（124f 全尺）** | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` 出力 | `peak=-1.461 dBFS`, `clip=0.0` |

### ハードウェア構成（`config/h3_profiles.json` v1.1）

| プロファイル | GPU / RAM | 標準 DiT ローダー | Draft / Hero / Export | Offload | 標準アップスケーラー |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8 GB, 31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3 段階、`fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090, 24 GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3 段階（`FP8`） | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+, 96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | 常駐 | `seedvr2` |

---

## 既知の反証と制限

| 検証案 | 観測された問題 | 対応 |
| :--- | :--- | :--- |
| Windows NVMe + 32 GB で `--fast-disk` | `148.2s/it`（`3.7x` 遅い）、RAM `32,227.1 MiB` | `fast_disk=False` 固定 |
| `12-step` ベース + `CFG=1.0` | 音声崩壊（`rms=-39.772 dBFS`） | Turbo `8-step` を維持 |
| `pi-H3 1.5` を `ref2va Q4_K` に適用（`R11-001`） | `fl2va` 必須、ブロック `25-49` が `>rank 1024` 乖離 | `NO-GO_BLOCKED_BASE_VARIANT` |
| 8GB 環境の `Spark-Attn` 高速化（`R11-001b`） | `80.53 -> 82.79` だが `0.947x` PCIe 律速 | 8GB では既定オフ |
| `CosyVoice3` と `sm_120` / Py3.13 | `torch==2.3.1+cu121` 固定 | `BLOCKED_RUNTIME_DEP`、ダウングレードなし |
| `R15-001` 動作密度 | `eff_dps=5.51`（目標 `[10.9, 13.4]` 未満） | 正直に公開 |
| `native` モード実動画 DiT（`v0.6.0`） | RTX 5060 8GB で `Wan2.2-TI2V-5B-Q4_K_M.gguf` を `executed_in_process` 実証（ドライバピーク `6,724.77–7,108.77 MiB`、CPU UMT5 `~286–372s`、`host_rss=20.6–21.4 GiB`）；5 ステップ試作は暖色気味 | 本番は 30–50 ステップまたは Turbo、`stream=True` は `2.13x` 高速 |
| Python 環境の分割 | `spandrel`/`comfy_kitchen` は `comfy_python`、`soundfile`/CUDA `torch` は `.venv_tts`、システムは `torch 2.12.0+cpu`・PATH に `ffmpeg` なし | 正直に `device_used_peak_mib=null` / `post_aac=null` と記録 |

---

## 更新履歴

- **2026-12-23（`v1.0.0-rc2`、プレリリース RC）**：**Wave K**。`anime_kuchipaku.py`（3 段階口パク＋瞬き＋追従）、`lip_and_freshness_audit.py`、`acting_dynamics.py`、感情分離 `VoxCPM2`（`K=3`）＆ `Qwen3-TTS` マルチアンカー、`NativeFilmEngine.evaluate_multishot_release_gates`。**`R23-001`『深夜プリン窃盗』**（`15.96s`, `383f`, `3840x2160`, 再利用 `0`, I2V `4/4`, 口パク `3/3` `av_corr=0.690–0.778`, `qwen3_tts` `f0_span=6.587 st`, `Ma -114.98 dBFS`, `-4.5 dBTP`, **`365/365` テスト**）。
- **2026-12-23（`v1.0.0-rc1`、プレリリース RC）**：**Wave J**。CLI パッケージ化（`koma_h3/cli.py`、`open-koma`/`koma-wish`、`--version`、オフライン `doctor [--json]`、`scripts/` 非混入 wheel、PyPI 未公開）、実機バグ 4 件修正（`_StepCacheTransformerProxy` + `_PinnedExecDevicePipe`、デバイス跨ぎ `step_cache.py`、I2V VAE encode 借用、`VoxCPM2._generate` seed 判定）、`.pt` プロンプトキャッシュ（`404.87s -> 0.52s`）、静止フレーム offset=`0` 修正、9B エイリアス/無音ビート対応（`live_local_writer`）。**`R22-001`（15/15 ゲート）**：20-step `t2v_off`（`109.233s`, `40/0`）対 `t2v_on`（**`54.504s`**, **`2.004x`**, `40/16`, SSIM `0.77529`）+ `i2v_on`（`47.327s`, **`5,558 MiB`**）、**`Qwen3-TTS`**（`92.63`, `4/4`）対 `VoxCPM2`（`78.4`, `3/4`, `2.5x` 高速 / `48 kHz`）、`15.0s` 4K `Real-CUGAN`（`3840x2160`, `360f`, `-2.4 dBTP`, `mean_corr=0.999306`, **`345/345` テスト**）。
- **2026-12-23（`v0.6.1`）**：**Wave I.5** を公開。差し替え可能な Apache-2.0 **`OpenBMB/VoxCPM2`**（48 kHz Design-Then-Controllable-Lock、中国語 9 方言、`biometric_clones=0`、未キャッシュ時は `qwen3_tts` へ自動フォールバック）、`N20D3` 潜在空間 2 段階 SR プランナー + `CodecOPSD` トークン削減、`PropTurnaroundSpec`、`<=0.12` スケール比、Interactive-Lens カメラ、光学 HUD オーバーレイ、WCAG 対応 `2..4f` フラッシュ、`1.65s` 真空ブラスト遷移（`-14.0 LUFS / -1.5 dBTP`）、黒帯監査、静止画ファネル、3 秒診断ルーター、無劣化 `avcC` ポスター連結（`321/321` テスト PASS、`AWE=0.0`）。
- **2026-12-23（`v0.6.0`）**：**Wave I** と RTX 5060 8GB 初のプロセス内 **`Wan2.2-TI2V-5B-Q4_K_M.gguf`** E2E 実証（**`R21-001`**、DL `0`、クローン `0`）を公開。`512x288 x 17f` `stream=False`（`6,929.56 MiB`, `8.49 s/step`）対 `stream=True`（`7,108.77 MiB`, **`3.98 s/step`**, `2.13x` 高速、MP4 バイト一致）および `832x480 x 17f`（`6,724.77 MiB`, `8.34 s/step`）。`listener_id="迷路的黑猫"`、`_ensure_loaded()` 修正、`manju` 4 演算子、`Act2Cut` 3 層分離、`VIDEO.md` 出力、ドライバ VRAM ガード、`LowRankModulationCache`、リップシンク遅延検出、不一致スライス、CI 下限ゲートを実装。Stage 3 SSR **`98.05/100`**、自然度 **`93.99/100`**、明瞭度 **`4/4`**、`ffmpeg` AAC **`-23.9 dBTP`**、4K `Real-CUGAN`（`lanczos_detail_blend=0.15`, `frame_delta=0`, `mean_corr=0.9466`；`306/306` テスト、`AWE=0.0`、ローカル wheel 検証済み）。
- **2026-12-23（`v0.5.0`）**：**Wave H** を公開。テキスト層発話リライト（`rewrite_line_for_spoken_delivery`）、`smooth_emotion_arc`、3 レジスタ合成アンカー（`dna_hash`）、`10/10` 韻律回帰マトリクス、`audit_speech_intelligibility`、ASCII 試聴ファイル名、話者整合（`修表匠`）、`offline_story=False` シーン音響（フォーリー `4`・*間* `3`）を追加。さらに **`NativeDiffusersAVExecutor`**（3 段階 8GB ステージング、`z_dim==48`、`low_cpu_mem_usage=True`、CPU 退避タイル VAE、任意 `LTX-2`）、`FixedScheduleStepCache` MoE リセットと CFG 分離、`VRAMStageGuard` 拡張計測、Lanczos ブレンド、`BoundedRepairExecutor`、音楽エネルギー/無音・アップスケール整合検査、`studio_clean`、`RationalCutFramePlan`、kappa 95% CI / PASS 抽出 / 相関ジャッジ統合を実装（`281/281` テスト、`AWE=0.0`、`R20-001` オフライン実証、Stage 2 は `blocked_dependency`）。
- **2026-12-22（`v0.4.4`）**：自律型 **Design-Then-Lock 合成音声・シーン音響デザイナー**（`CharacterVoiceBible`、`SceneAudioBlueprint`、`voice_designer.py`、適応 4 ベッド、`Qwen3-TTS-VoiceDesign` K=3 選別 → `Base` ロック、生体クローン `0`；`R19-001` でローカル `Qwen3.5-9B-Q4_K_M.gguf` + **`naturalness=96.24/100`**、`speaker_f0_cv=0.0566`、`4,162.92 MiB`、通信 `0`）を追加。さらに `NativeDiffusersKeyframeExecutor`、解像度相対ズーム閾値（`1600px -> 3.2 px`）、`ROADMAP.md` 更新（`233/233` テスト）。
- **2026-12-22（`v0.4.3`）**：`discuss.huggingface.co t/194294` の `@John6666` 指摘 5 点をすべて反映（`wan_graph.py` 5B 48ch / A14B 16ch プリセット分離、`Fraction` `plan_cuts`、CPU テスト可能な `ltx_graph.py` `8n+1` アダプタ、ブランク/限定色パレット分離、ピーク操作・RAM テレメトリと `intermediate_canvas`）。さらに `step_cache.py`（`@bennylabs` 参考）、ゼロデーモン `native_depth_parallax.py`、`CameraOpticsSpec` Dolly/Zoom 検査、`BeatGridSpec`/`plan_bpm_cuts`/`estimate_wav_bpm_pure_numpy`、`compile_reference_sheet_guard`、`compile_op_blueprint_timeline` を追加（`212/212` テスト、`R18-001` 通信 0、`12.0 eff_dps`）。
- **2026-12-22（`v0.4.2`）**：HF Hub 画像 10 枚を `resolve/main/docs/images/*.webp` へ修正（回帰テスト追加）。Protocol ステージ実行器（`StageExecutionReport`、`NativeVoiceSynthesisExecutor`、`NativeVideoFinishExecutor`、`ctransformers`、`R17-001` `partial_executed` 実証）、`DefectTrace` の `L0 contracts.py` 移設、`DepthPlaneParallaxSpec`、WCAG `4.5:1` コントラスト監査、`eval_flywheel`（Cohen's kappa）、`plan_motion_density_budget`（`162/162` テスト）。
- **2026-12-22（`v0.4.1`）**：4 言語 README・`HF_README.md`・`ARCHITECTURE.md` を刷新（成熟度表を明示）。`NativeFilmEngine` の `AnytimeDirector` 接続（`plan_only`）、`DirectorIR` 方言・`generation_units`、`audit_chinese_spoken_craft`、Wave D ファズ（`9/9`）、DE/JA タイトルと分類修正、Fail-Closed ブロックリスト、`allow_nan=False` 強化。
- **2026-12-22（`v0.4.0`）**：ゼロデーモン基盤（Wave C1）、5 層スキル統合（Wave D0-D2）、`R16-001` 実証、Wave D3.1 非雨景リーク除去（`48->0`, `54->0`）。
- **2026-12-21（`v0.3.0`）**：原子契約、自律 `StoryRoom`/`ShotDirector`/`G6`、`motion-prompt`（`168` 語）、`WorldMem`、`VIDEO.md`、`R12-001` 修正。
- **2026-12-21（`v0.2.0`）**：`BackendRegistry`、`wan22_apache`（`4n+1`）、`compositor_fx`、`style_lora_recipe`、多言語解析と較正器。
- **2026-12-21（`v0.1.1`）**：オリジナル CC0 4 カット夕景プレビュー（`7.75s`、`Real-CUGAN 4K`）。
- **2026-12-20（`v0.1.0`）**：初回クリーンルーム `Apache-2.0` 公開（`60/60`, `AWE = 0.0`）。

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

## ライセンスと上流表示

- **コード・設定・スキーマ・テスト**：`Apache-2.0`（[`LICENSE`](LICENSE), [`NOTICE`](NOTICE)）。
- **プレビュー画像**：`open-koma` 用に生成した CC0 画像のみ。重みファイルは同梱していません。
- **外部モデル重み**（`MiniMax-H3` と Turbo LoRA は **`MiniMax-H3 Community License`** であり Apache-2.0 ではありません。`SeedVR2-3B` / `Qwen3-TTS-VoiceDesign` / `CosyVoice3` は `Apache-2.0`、`Real-CUGAN` / `TAEH3` は `MIT`）：各自で上流から取得してください。[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) を参照。

[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
