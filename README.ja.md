<h1 align="center">open-koma</h1>

<p align="center">
  <strong>あなたのGPUが、あなたの監督になる。</strong><br/>
  Apache-2.0・ガチャなしのローカル動画ディレクターハーネス：クローズドAPI課金に頼らず、8GB GPU上で一文から制御可能なアニメカットを組み立てる。
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4カット夕景アニメ実測デモ（1280x720 @ 12fps on-2s、Real-CUGAN 4K由来）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-a65d37?style=flat-square" alt="Release v0.1.1"/></a>
  <a href="#実測ベンチマーク"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#-クイックスタート"><img src="https://img.shields.io/badge/CPU%20tests-60%2F60%20PASS-567846?style=flat-square" alt="CPU tests: 60/60 PASS"/></a>
  <a href="#実測ベンチマーク"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#-更新情報">更新</a> ·
  <a href="#-パイプライン">パイプライン</a> ·
  <a href="#-クイックスタート">クイックスタート</a> ·
  <a href="#-出力構成">出力</a> ·
  <a href="#実測ベンチマーク">ベンチマーク</a> ·
  <a href="#棄却した手法と制約">制約</a> ·
  <a href="#-引用">引用</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 🔥 更新情報

- **2026-12-21（`v0.1.1`）**：全プレースホルダーをオリジナル CC0 **4 カット夕景アニメ実測映像**（`7.75s`・`93` 枚のユニーク `on-2s` 原画 @ `12.0 eff_dps`、Dual-DiT + `Qwen-Image-Edit` + `MiniMax-H3` + `Real-CUGAN 4K 3840x2160` + `Satsuei` 仕上げ；`1280x720` ヒーロー・Release に `4K`/`1080p` MP4 同梱）へ差し替え、**`v3.1` 統合・黒曜×アンティークゴールド** 60fps 動画（7 幕構成 + `113 BPM` 音源 + `--custom-bgm`）を再出力し、テスト表示を `60/60` へ更新、`docs/images/*.webp` 全 10 点を高精細化しました。
- **2026-12-20（`v0.1.0`）**：初回クリーンルーム `Apache-2.0` 公開（コードのみ・重み同梱なし）。単体 CPU テスト `60/60`（上流 `349/349`）、敵対的ファズ `AWE = 0.0`、RTX 5060 8 GB 実機計測 Wave 6/6B 完了。

---

**一文、ひとつのグラフ、あなたのハードウェア。**
クローズド動画 API は生成ごとに課金され、ヘアピン反転や聞き手の硬直、音割れが起きてもガチャを回し直すしかありません。`open-koma` は演出計画・キャスティング・検査・局所修復を画素サンプリングから分離し、8 GB ノート GPU 上でローカル制御を実現します。

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 夕景の屋上と電車" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 逆光の振り返り" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 深紅のリボンと風になびく髪" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 夕暮れの微笑み" width="24%"/></a>
</p>

---

## 🧭 パイプライン

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma アーキテクチャ図" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · 6カットを計画</strong><br/>
      Wish-Brain が一文を <code>17k+5</code> フレーム単位と <code>K=5</code> 案へ展開し、クリシェを除外。受けの芝居リレー付き <code>1.3-2.2s</code> <code>&lt;|cutoff|&gt;</code> サブショットを生成します。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="ステップ01 絵コンテ計画" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · 検知と局所修復</strong><br/>
      純 NumPy の 5軸ゲートが露出飛び・色収差・白縁・静止を検知（<code>25/25</code>、<code>AWE = 0.0</code>）し、欠陥コード別に局所修復へ送ります。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="ステップ02 検査と修復" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First ADR</strong><br/>
      試音を <code>110-185 Hz</code> 帯域へ選別（1位 <code>129.3 Hz</code>、スコア <code>85.03</code>、エア感 <code>2.78%</code>）し、<code>93.5 Hz</code> の硬い参照音を拒否。<code>25ms</code> RMS マスク雨音を <code>-4.5 dB</code> ダッキングし <code>-1.0 dBFS</code> でリミットします。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="ステップ03 Voice-First キャスティングと ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K と 2コマ打ち</strong><br/>
      <code>Real-CUGAN 4K</code>（<code>MIT</code>）で 8 GB 上 <code>618.89s</code> / <code>3,502 MiB</code> VRAM にて <code>3840x2160</code> 化（<code>SeedVR2-3B INT8</code> は <code>16-24 GB+</code> 向け）。ケイデンスは <code>on-2s</code>（<code>12.0 eff_dps</code>）。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="ステップ04 Real-CUGAN 4K ルーペ比較" width="100%"/></a>
    </td>
  </tr>
</table>

<p align="center">
  上部プレビュー（<code>1280x720 @ 12fps on-2s</code>・4 カット）は RTX 5060 実測 <code>Real-CUGAN 4K</code>（<code>3840x2160</code>）マスター（<code>open_koma_anime_showcase_4k.mp4</code>・<code>1080p</code>）から生成。<code>v3.1</code> 黒曜×アンティークゴールド動画とあわせて <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">GitHub Releases v0.1.1</a> で配布しています。
</p>

---

## ⚡ クイックスタート

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py

open-koma \
  --wish "Create a 40s cel-shaded rain station mystery short with zero AI slop" \
  --resolution 4k \
  --upscaler auto \
  --blocks 1 \
  --steps 8 \
  --dry-run \
  --json
```

外部重みの取得前には [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) を確認してください。

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 📦 出力構成

```text
open-koma_run/
├── hero_package.json          # Director IR・17k+5 ブロック・K=5 案・クリシェ評価
├── workflow_api.json          # UnetLoaderGGUFDynamicVRAM ComfyUI グラフ（3段階オフロード）
├── critic_report.json         # 5軸ゲート・Conformal 状態・AWE ファズ証跡
├── voice_cast_audit.json      # F0 帯域・4-10 kHz・硬質 TTS 拒否ログ
├── audio_adr_master.wav       # 分離 ADR＋-4.5 dB 雨音ダッキング（-1.0 dBFS 上限）
├── shots_1024x576/            # 個別カット・Frame-0 AddGuide 照明アンカー
└── final_4k_on2s.mp4          # Real-CUGAN 4K（3840x2160）＋ on-2s（12.0 eff_dps）
```

---

## 実測ベンチマーク

**RTX 5060 Laptop 8 GB（`sm_120`）/ 32 GB Windows RAM** 実機計測（`fast_disk=False`、終了後 `LISTEN_8188=0`）。ホスト RAM ピーク **`31.7-32.3 GiB`**。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| `open-koma` 単体 CPU テスト | **60/60 PASS**（トップレベル `torch` なし） | 上流スイート：`349/349` PASS |
| Critic 敵対的ファズ | **`AWE = 0.0`**、`0` 誤拒否（`25/25` 検知、`6/6` 通過） | `run_critic_fuzz_gate()` |
| マニフェスト `1.2`（`10` ファイル、`35.7458 GiB`） | ヘッダー・SHA-256 検証済み（同梱重み `0`） | `config/h3_model_manifest.json` |
| 主力 `arm_e_male_adr`（`1024x576x124f @ 24fps`, `8-step`） | **プロンプト `463.78s` / 全体 `491.64s`**、`VRAM 7,570 MiB`、`RAM 31,738.68 MiB` | `frozen=0.0`、`luma_jump=0.639`、ADR `peak=-4.602 dBFS`、`clip=0.0` |
| Joint-AV 基準 `arm_b_native_youth_voice` | `497.58s` / `534.16s`、`VRAM 7,540 MiB` | `peak=-1.411 dBFS`、`clip=0.0` |
| Voice-First 選別（`Qwen3-TTS-12Hz-1.7B-VoiceDesign`） | 5テイク `63s`、1位 **`85.03 / 129.3 Hz`** | `air 2.78%`、`tts_risk=0.0` |
| **`Real-CUGAN 4K`**（`3840x2160 @ 24fps`, `124f`） | **`618.89s`**、`VRAM 3,502 MiB`、`14.63 MiB` | `peak=-1.461 dBFS`、`clip=0.0`（8 GB 採用） |
| `SeedVR2-3B INT8` 4K（8 GB `17f` チャンク） | `VRAM 7,837 MiB`、`>420s / 17f` | **`16-24 GB+` GPU** 推奨 |
| ケイデンス（`on-2s`） | **`16.26 -> 12.0 eff_dps`**（`84 -> 62` 枚） | `on_2s_pct: 100.0%` |

---

## 棄却した手法と制約

| 手法 | 観測された問題 | 対処 |
| :--- | :--- | :--- |
| `--fast-disk`（Windows NVMe / 32 GB RAM） | `148.2s/it`（`3.7x` 低速）、RAM `32,227.1 MiB` | `fast_disk=False` 固定 |
| `12-step` ベース `CFG=1.0`（`arm_c`） | 音声がほぼ無音化（`rms=-39.772 dBFS`） | `8-step` Turbo 維持 |
| `93.5 Hz` 低音 TTS 参照の `<Audio 1>` 投入 | キャラクター年齢感の崩壊 | ガード＋Voice-First 選別 |
| VoiceDesign への否定語・Hz数値・専門語 | 青年男声が `210.6-403.0 Hz` に反転 | 肯定的な自然表現へ変更 |
| 8 GB 上での `SeedVR2-3B INT8` 4K | `VRAM 7,837 MiB`、`>420s / 17f` | 8 GB は `Real-CUGAN`、`SeedVR2` は `16-24 GB+` |
| 未知画風のゼロショット生成（`BV1TsUHzjE4g`） | 画風ドリフト | `unseen_style_requires_few_shot_lora: true` |

その他：重み・素材ファイルは非同梱（`bench_h3_roofline.py --dry-run` は `anchors_present: false` を返します）。32 GB 環境では Ref2VA 時に RAM ピークが `31.7-32.3 GiB` に達します。対象リズムは `on-2s`/`on-3s`（`10.9-13.4 eff_dps`）です。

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

## ライセンスと上流通知

- **コード・設定・スキーマ・テスト**：`Apache-2.0`（[`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)）。
- **プレビュー画像**：`open-koma` 向けに制作されたオリジナル CC0 静止画。`MiniMax-H3` 重みおよび再配布不可の上流デモ映像は含まれていません。
- **外部モデル**：`MiniMax-H3` / LightX2V Turbo LoRA は **`MiniMax-H3 Community License`**（Apache-2.0 ではありません）。`SeedVR2-3B` / `Qwen3-TTS-VoiceDesign` / `CosyVoice3` は `Apache-2.0`、`Real-CUGAN` / `TAEH3` は `MIT`。詳細は [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)。

[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
