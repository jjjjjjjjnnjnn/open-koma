# open-koma

[English](README.md) | [Deutsch](README.de.md) | [中文](README.zh-CN.md) | [日本語](README.ja.md)

**あなたのGPUが、あなたの監督になる。**
Apache-2.0・ガチャなしのローカル動画ディレクターハーネス：クローズドAPI課金に頼らず、8GB GPU上で一文から制御可能なアニメカットを組み立てる。

![open-koma 12s プレビュー](promo_video/dist/open_koma_readme_teaser_12s.gif)

[![open-koma Keynote カバー](promo_video/dist/cover_16x9.png)](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)

フル 60fps の EN/ZH `16:9`（50s）および `9:16`（42s）MP4 は [GitHub Releases v0.1.0](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0) で配布します。

- **ライセンス**：本リポジトリのコード、設定スキーマ、テスト、ドキュメントは `Apache-2.0` です。**モデル重みは同梱していません。** 外部モデル（`MiniMax-H3`、`SeedVR2`、`Qwen3-TTS-VoiceDesign`、`CosyVoice3`、`Real-CUGAN`、`TAEH3`）は各上流ライセンスの下でユーザー自身が取得します（[`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)）。
- **ステータス**：`v0.1.0` alpha。オフライン CPU テスト（単体 `60/60`・上流 `349/349`）、敵対的ファズ（`AWE = 0.0`）、RTX 5060 8 GB 実機 Wave 6/6B 計測を完了しています。
- **リンク**：[GitHub](https://github.com/jjjjjjjjnnjnn/open-koma) | [Hugging Face](https://huggingface.co/JiajunRong/open-koma)

---

## 解決する課題

クローズド動画 API は生成ごとに課金され、ヘアピン反転や聞き手の硬直、声質の違和感、白縁飛びが起きてもガチャを回し直すしかありません。

`open-koma` は演出計画と画素サンプリングを分離します。

1. **Wish-Brain（`koma_h3/wish_brain/`）**：一文を `17k+5` フレーム単位へ分解し、`K=5` 案から定型クリシェを除外。`1.3-2.2s` `<|cutoff|>` サブショットと受けの芝居リレーを含む6セクションプロンプトを生成します。
2. **Voice-First キャスティング & ADR（`koma_h3/audio_acting/`）**：音高帯と `4–10kHz` エア感で試音を選別（`voice_caster.py`）、不適切な TTS 参照の `<Audio 1>` 混入を防ぎ（`acting_router.py`）、`25ms` RMS マスクで環境音を分離して U87 風 ADR チェーン＋サイドチェインダッキング＋`-1.0 dBFS` リミッターを通します。
3. **Harness（`koma_h3/harness/`）**：正規化ハッシュ Pareto DAG、Split-Conformal 枝刈り＋Clopper-Pearson 監査ゲート（`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`）、CRC32 mmap Engram Vault、欠陥コード別の局所修復（再抽選禁止）。
4. **Critic & Fuzzer（`koma_h3/critic/`）**：5軸ゲートと敵対的ファズ検証（`AWE == 0.0`、`false_rejects == 0`）。
5. **Runtime & Dual 4K（`koma_h3/runtime/`）**：`UnetLoaderGGUFDynamicVRAM`、3段階オフロード、Frame-0 `AddGuide`、`Real-CUGAN 2x`（8 GB 検証済み）および `SeedVR2-3B INT8`（16–24 GB+ 推奨）。

---

## アーキテクチャ

```mermaid
flowchart LR
    W["一文の指示 (CLI)"] --> WB["Wish-Brain: K=5 発散 + クリシェ除去"]
    WB --> IR["Director IR (17k+5 ブロック, 1.3-2.2s カット)"]
    IR --> VC["Voice-First 選別 + ADR ミキサー (-1.0 dBFS)"]
    IR --> RT["ComfyUI グラフ (3段階オフロード)"]
    VC --> RT
    RT --> CP["Conformal 枝刈り + 監査ゲート"]
    CP --> CG["5軸 Critic ゲート (AWE = 0.0)"]
    CG -->|"defect_code"| SR["局所修復ルーター (再抽選禁止)"]
    SR --> RT
    CG -->|"pass"| UP["Dual 4K (Real-CUGAN 8 GB / SeedVR2 16-24 GB+)"]
    UP --> OUT["検証済み Hero Package + MP4 (-1.0 dBFS)"]
```

---

## 実測ベンチマーク（RTX 5060 Laptop 8 GB / 32 GB Windows RAM）

すべて `fast_disk=False`、終了後 `LISTEN_8188=0`。ホスト RAM ピークは **`31.7–32.3 GiB`** です。

| 項目 | 実測値 | 備考 |
| :--- | :--- | :--- |
| `open-koma` 単体 CPU テスト | **60/60 PASS**（トップレベル `torch` なし） | 上流フルスイート：`349/349` PASS |
| Critic 敵対的ファズ | **`AWE = 0.0`**、`0` 誤拒否（`25/25` 検知、`6/6` 通過） | `run_critic_fuzz_gate()` |
| マニフェスト `1.2`（`10` ファイル、`35.7458 GiB`） | ヘッダー・SHA-256 検証済み（同梱重み `0`） | `config/h3_model_manifest.json` |
| 主力 `arm_e_male_adr`（`1024x576x124f @ 24fps`, `8-step`） | **プロンプト `463.78s` / 全体 `491.64s`**、`VRAM 7,570 MiB`、`RAM 31,738.68 MiB` | `frozen=0.0`、`luma_jump=0.639`、ADR `peak=-4.602 dBFS`、`clip=0.0` |
| Joint-AV 基準 `arm_b_native_youth_voice` | `497.58s` / `534.16s`、`VRAM 7,540 MiB` | `peak=-1.411 dBFS`、`clip=0.0` |
| Voice-First 選別（`Qwen3-TTS-12Hz-1.7B-VoiceDesign`） | 5テイク `63s`、1位 **`85.03 / 129.3 Hz`** | `air 2.78%`、`tts_risk=0.0` |
| **`Real-CUGAN 4K`**（`3840x2160 @ 24fps`, `124f`） | **`618.89s`**、`VRAM 3,502 MiB`、`14.63 MiB` | `peak=-1.461 dBFS`、`clip=0.0`（8 GB 採用） |
| `SeedVR2-3B INT8` 4K（8 GB `17f` チャンク） | `VRAM 7,837 MiB`、`>420s / 17f` | **`16–24 GB+` GPU** 推奨 |
| ケイデンス（`on-2s`） | **`16.26 -> 12.0 eff_dps`**（`84 -> 62` 枚） | `on_2s_pct: 100.0%` |

### 棄却したアプローチ

| 手法 | 観測された問題 | 対処 |
| :--- | :--- | :--- |
| `--fast-disk`（Windows NVMe / 32 GB RAM） | `148.2s/it`（`3.7x` 低速）、RAM `32,227.1 MiB` | `fast_disk=False` 固定 |
| `12-step` ベース `CFG=1.0`（`arm_c`） | 音声がほぼ無音化（`rms=-39.772 dBFS`） | `8-step` Turbo を維持 |
| `93.5 Hz` 低音 TTS 参照の `<Audio 1>` 投入 | キャラクターの年齢感が崩壊 | ガード＋Voice-First 選別 |
| VoiceDesign への否定語・Hz数値・専門語 | 青年男声が `210.6–403.0 Hz` に反転 | 肯定的な自然表現へ変更 |
| 未知画風のゼロショット生成（`BV1TsUHzjE4g`） | 画風ドリフト | `unseen_style_requires_few_shot_lora: true` |

---

## クイックスタート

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

## 制約事項とライセンス

- 未知画風には少数のスタイル LoRA が必要です（`v0.1.0` では自動学習未実装）。
- 8 GB GPU では `Real-CUGAN 4K` を推奨します。`SeedVR2-3B INT8` は `16–24 GB+` 向けです。
- 本コードは `Apache-2.0`、外部 `MiniMax-H3` 重みは **MiniMax-H3 Community License** です。

[`CONTRIBUTING.md`](CONTRIBUTING.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`SECURITY.md`](SECURITY.md) | [`ROADMAP.md`](ROADMAP.md) | [`NOTICE`](NOTICE) | [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
