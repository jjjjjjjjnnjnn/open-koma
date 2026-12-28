<h1 align="center">open-koma</h1>

<p align="center">
  <strong>8 GB GPU 向けローカル Wish-to-Video &amp; 映像設計ハーネス。</strong><br/>
  標準ライブラリのみのショットグラフ、6 段階の映像設計契約、8 ツール MCP サーバー、敵対的クリティックを搭載。Apache-2.0、重み同梱なし、API 課金なし。
</p>

<p align="center">
  <a href="#検証済みベンチマークと残課題">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 統合 8 カット実測プレビュー（1280x720、106f @ 12fps、8.80s）：夕景 4 カット（50f）+ ローカル RTX 5060 8 GB セルコメディ 4 カット（56f）" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0a0-a65d37?style=flat-square" alt="Release v0.6.0a0"/></a>
  <a href="#検証済みベンチマークと残課題"><img src="https://img.shields.io/badge/CPU%20tests-784%2F784%20PASS-567846?style=flat-square" alt="CPU tests: 784/784 PASS"/></a>
  <a href="#検証済みベンチマークと残課題"><img src="https://img.shields.io/badge/koma--bench-18%2F18%20PASS-2f5d50?style=flat-square" alt="koma-bench: 18/18 PASS"/></a>
  <a href="#検証済みベンチマークと残課題"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="#成熟度ライセンス地域ポリシー"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
  <a href="#検証済みベンチマークと残課題"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060%20%2F%20L4-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060 / L4"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#なぜ-open-koma-か">比較</a> ·
  <a href="#アーキテクチャと-6-段階の映像設計レイヤー">設計</a> ·
  <a href="#60-秒オフラインクイックスタート">クイックスタート</a> ·
  <a href="#stdio-mcp-サーバー8-ツールと-nle-出力">MCP &amp; NLE</a> ·
  <a href="#検証済みベンチマークと残課題">実測値</a> ·
  <a href="#成熟度ライセンス地域ポリシー">ライセンス</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## なぜ `open-koma` か

| 比較軸 | クローズド動画 API | 手組み 40 ノードグラフ | `open-koma`（`v0.6.0a0`） |
| :--- | :--- | :--- | :--- |
| **10 回試作のコスト** | 生成・再試行ごとに課金 | 電気代のみだが配線・修正が手作業 | 電気代のみ。`Apache-2.0` カーネル、重み同梱なし |
| **1 フレームの破綻・小道具矛盾の修正** | 再課金してガチャを引き直し | マスクや配線を都度手直し | `19` 経路の決定論的修復（`surgical_repair.py`）+ `v3/design/` 事前検査 |
| **演出・照明・小道具の整合性** | 単一プロンプト任せ | 管理表とレンダーグラフが分断 | `ShotGraphV3`、`DramaArchitect`、`PropConservationLedger`、`RefBindingGuard`、`EndingBreathSpec` |
| **ロックインと準拠性** | クォータ制限と非公開重み | バージョン固定で壊れやすいノード | 標準ライブラリ `stdio` MCP（`8` ツール）、`--apache-only`、`EU/DE/UK/US/KR` 閉鎖ガード |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 夕暮れの屋上と電車" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 逆光の肩越し振り返り" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 赤いリボンと風のマクロ" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K 夕景クローズアップ" width="24%"/></a>
</p>
<p align="center">
  <a href="docs/images/gallery-05-local-zap-chain.webp"><img src="docs/images/gallery-05-local-zap-chain.webp" alt="05 ローカル Frame-0 連結の静電ザップ（f86）" width="24%"/></a>
  <a href="docs/images/gallery-06-local-chase-rl.webp"><img src="docs/images/gallery-06-local-chase-rl.webp" alt="06 ローカル右→左スリッパ追跡（f180）" width="24%"/></a>
  <a href="docs/images/gallery-07-local-parry-afro.webp"><img src="docs/images/gallery-07-local-parry-afro.webp" alt="07 ローカルスリッパ受け流しアフロ演出（f262）" width="24%"/></a>
  <a href="docs/images/gallery-08-local-boop-finale.webp"><img src="docs/images/gallery-08-local-boop-finale.webp" alt="08 ローカルキッチン頬つつき笑顔（f426）" width="24%"/></a>
</p>
<p align="center">
  <sub>1 行目：元の夕景プレート（<code>gallery-01..04</code>）。2 行目：ローカル RTX 5060 8 GB セルコメディカット（<code>gallery-05..08</code>、非営利コミュニティマスコット二次創作プレビュー。<code>Apache-2.0</code> 再ライセンス対象外。詳細は <a href="THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout"><code>THIRD_PARTY_LICENSES.md</code> 第 6 節</a>）。</sub>
</p>

---

## アーキテクチャと 6 段階の映像設計レイヤー

`v0.5.9-dev0` で 28.96 秒 1080p の二人芝居検証を終え `v3` 基盤が安定した後、`v0.5.10.dev0`–`v0.6.0a0` ではクリーンルームの **映像設計レイヤー**（`koma_h3/v3/design/`、`koma_h3/v3/satsuei/cel_satsuei_v3.py`）を追加し、旧互換ファサード `30` 個を全廃（`30 -> 0`）、実動画来歴・連続性 QA ゲート（`koma_h3/v3/qa/`）を導入しました。トップレベルの重い依存はゼロです（`numpy` は画素検査内で遅延ロード）。

### `v0.6.0a0` QA・来歴・プリセット追加

- **`koma_h3/v3/qa/real_video_gate.py`（`2d4d1fb`）**：6-DOF アフィン IRLS スライドショー検出、二重ガウシアンアンチエイリアス、動画来歴監査、英中否定認識型アンチ硬直プロンプトコンパイラ。
- **`koma_h3/v3/qa/continuity_edit_gate.py`（`9814979`）**：カット間タイムライン・境界・ジャンプカット・鮮鋭度段差・音声段差の連続性検査。`on-2s`/`on-3s` 保持フレーム（`active_mads` 基準）と `motivated_insert_cuts` を校正済。
- **`koma-bench`（`18/18` PASS）**：`scripts/run_koma_bench.py` でコア `6` + 拡張 `7` + v0.6.1 `5` の計 `18` 検出器を検証（`18/18` 捕捉、`18/18` 正常通過、誤検出 `0`、`AWE = 0.0`）。
- **宣言的プリセットと独立 QA CLI**：`4` 個のゼロ重みプリセット（`daily_comedy_cel_v1`、`yofukashi_night_v1`、`lofi_real_cel_v1`、`beat_pop_mv_v1`）を `scripts/open_koma_qa.py`（`--graph`、`--capsule`、`--preset`、`--provenance`、`--edit-continuity`、`--ledger`、`--audio-mix`、`--bundle`、`--apache-only`、`--json`）でオフライン検証。
- **6 世代実測の振り返り（ギャップ 1–4・コミュニティ検証項目・Phase 5 実装済）**：[`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`](docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md) に RTX 5060 8 GB `chibi-static-thor-v2` 手順、`continuity_edit_gate.py` 校正、`on-2s` 対応 `shot_acting`、`ChainedWindowPlanner`（`<Picture 1..N>`・`/free` バリア・`validate_continuity_ledger`）、`comedy_mix_spec.py`、帯/ROI 継ぎ目鮮鋭度検査、`audit_motion_coupled_sharpness_drop`、`evaluate_cadence_against_plan`、`cel_cas_only=True`、`tome_and_beat_cut.py`（BPM カット・`tome` 止め・ヒットストップ・WCAG `<= 3 Hz`）、`production_preflight.py` を記録。
- **統合ヒーロー & ティーザー**：`docs/images/hero-live-demo.webp`（`1280x720`、`106f @ 12fps`、`8.80s`、`4.503 MiB`）は夕景 4 カット（`50f`）+ ローカル RTX 5060 セルコメディ 4 カット（`56f`）を統合。`promo_video/dist/open_koma_readme_teaser_12s.gif`（`640x360`、`120f`、`12.0s`、`2.677 MiB`）は冒頭・夕景・エンドカードの元バイトを保持しつつローカルコメディ `34f` を挿入。

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma エンドツーエンド構成図" width="100%"/>
</p>

1. **ブリーフ & カプセル（`koma_h3/v3/design/capsule_recipe.py`）**：彩度・フラット率・リム比・カット長 CV・フェード規定を `VideoDesignCapsule`（厳格 JSON `allow_nan=False`）として保存。実測校正済みの `YOFUKASHI_NIGHT_CAPSULE`（`hsv_sat_p90 <= 0.65`, `flat >= 88%`, `backlit_to_lit_rim <= 0.55`）を同梱。
2. **脚本・サブテキスト & 小道具保存則（`brain/`, `design/prop_ledger.py`）**：`QDCreativeBrain` と `DramaArchitect` が声域差（`>= 25 Hz` F0）・定型句排除・`Ma` の間を検証。`PropConservationLedger` が個数超過や排他表現の矛盾（`"last can"` 宣言後の 2 缶目など）を遮断。
3. **ラジオ編集 & 連続性 IR（`ir/`, `engines/h3_adapter.py`）**：`ShotGraphV3`、`VisualStateHandover`、`VoiceIdentitySpec`（生体クローン `0`）をコンパイルし、公式トークン（`<Image 1..N>`, `<d>`, `</d>`, `<|cutoff|>`）を保持。サイズに応じた距離音響（`EWS/WS`, `OTS/MS`, `CU/ECU`）を適用。
4. **アンチハロー設定画 & 方向性撮影（`design/lighting_and_cel.py`, `satsuei/cel_satsuei_v3.py`）**：`RefSheetAntiHaloSpec` と `DirectionalLightingSpec` でフラット拡散光の設定画と片側キーライトを規定。純 NumPy の `cel_satsuei_v3.py` がノイズ除去・HSV 彩度上限・色トレス・パラ（暗部統合）・コサイン黒フェードを実行。
5. **3 層構図 & 芝居ガード（`design/composition_and_acting.py`, `continuity/`）**：三分割オフセット・ネガティブスペース（`>= 35%`）・前景舐め奥行き・カット長変動（`duration_cv >= 0.25`）を監査し、無関係な小物混入（`"tiny pebble"` など）を禁止。`RefBindingGuard`・`IdentityGuard`・`SceneFloorplanLock`・`Qwen2.5-Omni-7B` 逐次拒否を連携。
6. **ハイブリッドエンジン・余韻 & 修復（`engines/`, `critic/`）**：`HyperFrames` ネイティブ 4K HTML/SVG（`0 MiB VRAM`）、MIT `LivePortrait` + `hysts/anime-face-detector-hrnetv2` 28 点アニメ ROI（`insightface` 不使用）、任意 `H3` / `PrefixStream 39f`、`EndingBreathSpec`（`0.8-1.2s` フェードアウト、`final_luma <= 12.0`）。

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · ショットグラフ &amp; 3 層配置</strong><br/>
      <code>ShotGraphV3</code>、<code>QDCreativeBrain</code>、<code>17k+5</code>/<code>4n+1</code> グリッドと <code>&lt;|cutoff|&gt;</code> によるカット設計。<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="ステップ 01 絵コンテ設計" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · クリティック &amp; 19 経路修復</strong><br/>
      純 NumPy 検査が白飛び・ハロー・静止・軸反転・小道具破綻を検出（<code>25/25</code> G1-G5 + <code>9/9</code> Wave D、<code>AWE = 0.0</code>）。<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="ステップ 02 検出と修復" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · 声先導 &amp; 4 系統ステム</strong><br/>
      合成音声オーディション（クローン <code>0</code>）、距離音響、不変 <code>mx</code>/<code>amx</code> ステム、<em>Ma</em> の無音余白。<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="ステップ 03 音声とステム管理" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K 拡大 &amp; セル撮影</strong><br/>
      インプロセス <code>spandrel</code> <code>Real-CUGAN 4K</code>（<code>MIT</code>、鮮鋭度 <code>2.45x-3.64x</code>）、ノイズ除去、彩度上限、<code>on-2s</code> 制御。<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="ステップ 04 Real-CUGAN 4K 比較" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 60 秒オフラインクイックスタート

CPU のみで動作します（GPU・重みダウンロード・外部常駐プロセス不要）：

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# 環境確認（torch 不要）
open-koma doctor --json

# Apache-only かつ EU ポリシーでドラフト計画を作成
open-koma run "古天文台日晷悬案" \
  --profile local-8gb \
  --apache-only \
  --region DE \
  --pause-after-draft \
  --dry-run \
  --json

# 標準ライブラリのみの stdio MCP サーバーを起動
open-koma mcp

# オフラインテスト、koma-bench、プリセット QA、クリーンルーム監査
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```

`koma-wish` は `open-koma` の別名です。旧 CLI オプション一覧は [`ARCHITECTURE.md`](ARCHITECTURE.md) を参照してください。

---

## `stdio` MCP サーバー（8 ツール）と NLE 出力

`koma_h3/v3/mcp_server.py`（`448 LOC`、純標準ライブラリ JSON-RPC `2.0`、プロトコル `2024-11-05`）は非有限数を拒否し、ローカルパスをマスクし、`8 MiB` 制限および `json.loads` 前の O(N) JSON ネスト深度制限（`MAX_JSON_DEPTH = 128`）を Linux / Windows 共通で適用します。

| MCP ツール | 役割 |
| :--- | :--- |
| `koma_wish_draft` | ライセンス・地域制限付きの `ShotGraphV3` ドラフトを生成 |
| `koma_inspect_graph` | トポロジー・演技可能性リント・契約ハッシュを検証 |
| `koma_patch_shot` | 他ショットを壊さず許可フィールドのみ部分修正 |
| `koma_render_hero` | チェックポイントから本番段を計画/実行（`dry_run` 対応） |
| `koma_job_submit` | `AsyncJobStore` に非同期ジョブを登録 |
| `koma_job_status` | ジョブ状態と PII マスク済み `VideoReceipt` を取得 |
| `koma_draft_review_packet` | VLM 審査用にドラフト URI・物理レポート・平面図を梱包 |
| `koma_apply_critic_patch` | 検証済みクリティックパッチを適用し差分と領収書を返却 |

**タイムライン連携**：`bridge_to_otio_shot_graph()` が OpenTimelineIO（`Apache-2.0`）互換構造を出力し、`koma_h3/v3/nle_jianying.py` が任意の `pyJianYingDraft`（`Apache-2.0`）出力を提供します。

---

## 検証済みベンチマークと残課題

| 実行 / ゲート | 環境 / モード | 結果 | 残課題 / 注記 |
| :--- | :--- | :--- | :--- |
| **`v0.6.0a0` + 未公開 `v0.6.1` CPU 全ゲート** | CPU（`CUDA_VISIBLE_DEVICES=-1`） | **`784/784` PASS**（`230.853s`）、`zero_trust --phase 3 --strict PASS`（`files=274, configs=6, total_loc=69399, active_errors=0`）、`loc_ratchet --strict PASS`（`v3=15,685<=15,750`、`legacy=49,625<=49,645`、`facades=0`、`islands=0`）、`koma-bench` **`18/18`**（`18/18` 正常通過、`0` 誤検出、`AWE=0.0`）、`critic_fuzz AWE=0.0`（`25/25`、`wave_d=9/9`）、`oss_preflight PASS`（`error_count=0`、`27` 厳選バイナリ、`14.457 MiB <= 18.000 MiB`） | ギャップ 1–4・コミュニティ検証項目・Phase 5 を実装済（`tome_and_beat_cut.py`、`production_preflight.py`、`--bundle`、`beat_pop_mv_v1`、`koma-bench 18/18`）；パッケージ版数は `0.6.0a0` を維持 |
| **ローカル セルコメディ `v2`（`chibi-static-thor-v2`）** | RTX 5060 `8 GB`（`$0`、Colab/API なし） | `1920x1080`、`24fps`、`464f / 19.333s`、`final_luma=0.000`、内部ジャンプカット `0`、`duration_cv=0.4222`、`0.92s` 転換カード `1` 枚、`S01A->S01B` `Frame-0` 接続 `MAD=8.198`、キッチン `S04->S05` `luma -0.83 / hist 0.989`・`S05->S06` `luma +7.35 / hist 0.976`、`lap_var_ratio 1.04-1.70x`、`pure_black_edge=0.07%`、非アフィン `6/6` PASS、鮮鋭度 `6/6` PASS、`shot_acting` `3/6 -> 5/6`、`-18.5 LUFS` / `LRA 9.0 LU` / `-1.6 dBTP`、`silence_lt36db=33.68%`、`cut_cliff_fraction=0.0`、`open_koma_qa.py --provenance --edit-continuity` 終了 `0` | 既知の残課題：`on-2s/3s` `hold>=4f=3.9%`（参考動画 `30.9%`）；`S01_continuous [74, 76]` 電撃ダッシュが引き続き `interior_locked_camera_jump_cut` を検出（校正後 `30 -> 2`）；`S04` は `noisy_hold_judder`（`hold_noise=5.7968`）を保持；`S04` に冷蔵庫直接衝突フレームなし；`gallery-06` 毛先が上端に接触；`gallery-07` アフロが顔を覆う（意図した演出） |
| **`R32` Wave 5（`v0.5.9-dev0`）** | Colab L4 `22 GB`（完了後削除） | `1920x1080`, `695f`, `28.958s`, `-15.5 LUFS / -1.4 dBTP`, `sharpness=0.5022`; `ref_binding 6/6`, `Qwen2.5-Omni-7B` `6/6`（人数 `2/2/2/1/2/2`, `trailing=False`）, `sleeve_bleed_s06=0.0463`, `cuts 5/5`, `cons 4/4`, `frz=0.0s`, `47.0 Hz` F0 差 | 6 件の厳格数値警告および 4 件の設計課題を `v3/design/` でオフライン再現・遮断済 |
| **`R30` Wave 3（`0.5.7.dev0`）** | Colab L4 `22 GB` | 静止時間 **`-95%`（`2.458s -> 0.125s`）**、`1920x1080`, `313f`, `13.04s`, `-16.5 LUFS`, `PrefixStream 39f` `seam_mae=3.41` | `on-2s` リズムは厳格な `3.5x` judder 警告を発報 |
| **`R28` Fusion W1（`0.5.5.dev0`）** | Colab L4 `22 GB` | `3840x2160` 4K, `266f`, `11.08s`, **`12/12` PASS**（`S03 av=+0.624`, `S05 av=+0.727`, `hair_delta_e=0.0`） | 目視検証の結果を Wave 2–5 へ反映 |
| **`R21-R23` ローカル 8 GB** | RTX 5060 Laptop `8 GB`（`sm_120`） | `Wan2.2-TI2V-5B` GGUF（`5,558-7,108 MiB`, `2.004x` キャッシュ）, `Real-CUGAN 4K`, `Qwen3-TTS`（`92.63`, `4/4`）, `R23` 口パク（`av_corr=0.690-0.778`） | `CosyVoice3` は `torch==2.3.1+cu121` 固定のため未稼働、標準 PATH に `ffmpeg` なし |

---

## 成熟度・ライセンス・地域ポリシー

- **標準で利用可能（CPU、重み不要）**：`ShotGraphV3`、`QDCreativeBrain`、`DramaArchitect`、6 種の映像設計契約 + `cel_satsuei_v3.py`、`G1-G6`/Wave D 検査、`19` 修復ルート、`stdio` MCP（`8` ツール）、`VIDEO.md`、`Apache-2.0` テンプレート 4 本（`examples/templates/01..04*.json`）。
- **任意の追加依存と外部重み**：`native`（`torch`, `diffusers`, `spandrel`）、`voice`（`voxcpm`, `qwen-tts`, `soundfile`）、`audio`（`scipy`）、`media`（`opencv-python-headless`, `Pillow`）。
- **重み同梱なし・`insightface` ゼロ**：コード・スキーマ・テスト・CC0 図版（`method.webp`、`step01..04`、`gallery-01..04`）は `Apache-2.0`（[`LICENSE`](LICENSE), [`NOTICE`](NOTICE)）。`koma_h3/` 内の `insightface` 言及は禁止ガードのみ。アニメ ROI は MIT `hysts/anime-face-detector-hrnetv2` を使用。
- **デモ二次創作プレビュー除外規定**：2 行目（`gallery-05..08`）および `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` に統合されたローカルセルコメディカットは非営利コミュニティマスコット二次創作プレビューであり、`Apache-2.0` 再ライセンス対象外です。Python wheel にも含まれません（`pyproject.toml`: `include = ["koma_h3*"]`、`docs*` 除外）。詳細は [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) 第 6 節を参照してください。
- **地域制限**：`minimax_h3_*` は `--apache-only` で除外され、`EU/DE/UK/US/KR` および未指定/不明地域ではフェイルクローズで拒否されます。詳細は [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) をご確認ください。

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
