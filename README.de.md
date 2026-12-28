<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Lokales Wish-to-Video- und Video-Design-Harness für 8-GB-GPUs.</strong><br/>
  Reiner stdlib-Shot-Graph, 6-stufige Video-Design-Verträge, 8-Tool-MCP-Server und adversariale Kritiker. Apache-2.0, keine gebündelten Gewichte, keine API-Miete.
</p>

<p align="center">
  <a href="#verifizierte-benchmarks-und-offene-grenzen">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma kombinierte 8-Schnitt-Vorschau (1280x720, 106f @ 12fps, 8.80s): 4 Szenen Abendlicht (50f) + 4 lokale RTX 5060 8-GB Cel-Comedy-Szenen (56f)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/release-v0.6.0a0-a65d37?style=flat-square" alt="Release v0.6.0a0"/></a>
  <a href="#verifizierte-benchmarks-und-offene-grenzen"><img src="https://img.shields.io/badge/CPU%20tests-784%2F784%20PASS-567846?style=flat-square" alt="CPU tests: 784/784 PASS"/></a>
  <a href="#verifizierte-benchmarks-und-offene-grenzen"><img src="https://img.shields.io/badge/koma--bench-18%2F18%20PASS-2f5d50?style=flat-square" alt="koma-bench: 18/18 PASS"/></a>
  <a href="#verifizierte-benchmarks-und-offene-grenzen"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
  <a href="#reifegrad-lizenz--und-regionsrichtlinie"><img src="https://img.shields.io/badge/insightface-zero-2f5d50?style=flat-square" alt="Zero InsightFace"/></a>
  <a href="#verifizierte-benchmarks-und-offene-grenzen"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060%20%2F%20L4-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060 / L4"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#warum-open-koma">Vergleich</a> ·
  <a href="#architektur-und-6-stufiger-video-design-layer">Architektur</a> ·
  <a href="#60-sekunden-offline-schnellstart">Schnellstart</a> ·
  <a href="#stdio-mcp-server-8-tools-und-nle-export">MCP &amp; NLE</a> ·
  <a href="#verifizierte-benchmarks-und-offene-grenzen">Benchmarks</a> ·
  <a href="#reifegrad-lizenz--und-regionsrichtlinie">Lizenz</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## Warum `open-koma`

| Aspekt | Geschlossene Video-APIs | Manuelle 40-Node-Graphen | `open-koma` (`v0.6.0a0`) |
| :--- | :--- | :--- | :--- |
| **Kosten pro 10 Versuche** | Abrechnung pro Clip und Retry | Nur Strom, aber stundenlange Verdrahtung | Nur Strom; `Apache-2.0`-Kernel, keine Gewichte enthalten |
| **1 fehlerhaftes Frame oder Requisit korrigieren** | Erneut bezahlen und neu würfeln | Manuelle Masken und Umverdrahtung | `19` deterministische Reparaturrouten (`surgical_repair.py`) + `v3/design/`-Vorprüfung |
| **Regie, Licht und Requisitenkontinuität** | Einzel-Prompt-Lotterie | Tabellen getrennt vom Render-Graphen | `ShotGraphV3`, `DramaArchitect`, `PropConservationLedger`, `RefBindingGuard`, `EndingBreathSpec` |
| **Portabilität und Compliance** | Quoten und geschlossene Gewichte | Fragile, versionsgebundene Node-Graphen | Stdlib-`stdio`-MCP (`8` Tools), `--apache-only`, Fail-Closed-Sperre für `EU/DE/UK/US/KR` |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 Dach im Abendlicht und Zug" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 Gegenlicht-Drehung über die Schulter" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 Makroaufnahme rote Schleife im Wind" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K Nahaufnahme" width="24%"/></a>
</p>
<p align="center">
  <a href="docs/images/gallery-05-local-zap-chain.webp"><img src="docs/images/gallery-05-local-zap-chain.webp" alt="05 lokaler Frame-0-verketteter Statik-Blitz (f86)" width="24%"/></a>
  <a href="docs/images/gallery-06-local-chase-rl.webp"><img src="docs/images/gallery-06-local-chase-rl.webp" alt="06 lokale Verfolgung rechts nach links mit gelbem Hausschuh (f180)" width="24%"/></a>
  <a href="docs/images/gallery-07-local-parry-afro.webp"><img src="docs/images/gallery-07-local-parry-afro.webp" alt="07 lokale Hausschuh-Parade mit Cyan-Sternblitz (f262)" width="24%"/></a>
  <a href="docs/images/gallery-08-local-boop-finale.webp"><img src="docs/images/gallery-08-local-boop-finale.webp" alt="08 sonnige Küche Finale (f426)" width="24%"/></a>
</p>
<p align="center">
  <sub>Reihe 1: ursprüngliche Abendlicht-Standbilder (<code>gallery-01..04</code>). Reihe 2: lokale RTX 5060 8-GB Cel-Comedy-Szenen (<code>gallery-05..08</code>, nicht-kommerzielle Community-Maskottchen-Fan-Art-Vorschauen, <strong>nicht</strong> unter <code>Apache-2.0</code> neu lizenziert; siehe <a href="THIRD_PARTY_LICENSES.md#6-demo-showcase-previews-community-mascot-fan-art-carveout"><code>THIRD_PARTY_LICENSES.md</code> Abschnitt 6</a>).</sub>
</p>

---

## Architektur und 6-stufiger Video-Design-Layer

Nach dem Abschluss des `v3`-Basis-Chassis (`v0.5.9-dev0`, `28,96 s` 1080p-Duell) ergänzen `v0.5.10.dev0`–`v0.6.0a0` den Clean-Room-**Video-Design-Layer** (`koma_h3/v3/design/`, `koma_h3/v3/satsuei/cel_satsuei_v3.py`), bauen alle `30` Legacy-Compat-Fassaden ab (`30 -> 0`) und ergänzen Real-Video-Herkunfts- und Kontinuitätsprüfungen (`koma_h3/v3/qa/`) ohne schwere Top-Level-Imports (`numpy` wird erst innerhalb von Pixelprüfungen geladen).

### Neue QA-, Herkunfts- und Preset-Module in `v0.6.0a0`

- **`koma_h3/v3/qa/real_video_gate.py` (`2d4d1fb`)**: 6-DOF-affines IRLS-Anti-Slideshow-Gate, doppeltes Gauß-Anti-Aliasing, Herkunftsprüfung sowie EN/ZH-negationsbewusster Anti-Steifheits-Prompt-Compiler.
- **`koma_h3/v3/qa/continuity_edit_gate.py` (`9814979`)**: Schnittgrenzen-, Jump-Cut-, Schärfesprung- und Schnitt-Audio-Prüfung, kalibriert für `on-2s`/`on-3s`-Halteframes (`active_mads`) und `motivated_insert_cuts`.
- **`koma-bench` (`18/18` PASS)**: `scripts/run_koma_bench.py` deckt `6` Kern-, `7` erweiterte und `5` v0.6.1-Defektdetektoren ab (`18/18` erkannt, `18/18` sauber, `0` Fehlalarme, `AWE = 0.0`).
- **Deklarative Presets & QA-CLI**: `4` Presets ohne Gewichte (`daily_comedy_cel_v1`, `yofukashi_night_v1`, `lofi_real_cel_v1`, `beat_pop_mv_v1`), geprüft mit `scripts/open_koma_qa.py` (`--graph`, `--capsule`, `--preset`, `--provenance`, `--edit-continuity`, `--ledger`, `--audio-mix`, `--bundle`, `--apache-only`, `--json`).
- **Retrospektive über 6 Produktionsgenerationen (Lücken 1–4 + Community-Prüfungen + Phase 5 ausgeliefert)**: [`docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md`](docs/WORKFLOW_RETROSPECTIVE_AND_UPGRADE.md) dokumentiert das lokale RTX 5060 8-GB-Rezept (`chibi-static-thor-v2`), die kalibrierte `continuity_edit_gate.py`, `on-2s`-bewusstes `shot_acting`, `ChainedWindowPlanner` (`<Picture 1..N>`, `/free`-Barriere und `validate_continuity_ledger`), `comedy_mix_spec.py`, Streifen-/ROI-Nahtschärfe, `audit_motion_coupled_sharpness_drop`, `evaluate_cadence_against_plan`, `cel_cas_only=True`, `tome_and_beat_cut.py` (BPM-Schnitt, `tome`-Halt, Hitstop & WCAG-`<= 3 Hz`-Blitzschutz) sowie `production_preflight.py`.
- **Kombinierte Vorschau & Teaser**: `docs/images/hero-live-demo.webp` (`1280x720`, `106f @ 12fps`, `8,80 s`, `4.503 MiB`) vereint 4 Abendlicht-Szenen (`50f`) + 4 lokale RTX 5060 Cel-Comedy-Szenen (`56f`); `promo_video/dist/open_koma_readme_teaser_12s.gif` (`640x360`, `120f`, `12,0 s`, `2.677 MiB`) ergänzt `34f` lokale Comedy-Schnitte bei unveränderten Original-Bytes für Start, Abendlicht und Abspann.

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma Ende-zu-Ende-Architektur" width="100%"/>
</p>

1. **Brief & Capsule (`koma_h3/v3/design/capsule_recipe.py`)**: Speichert Sättigung, Flächenreinheit, Rim-Verhältnis, Schnitt-CV und Ausblende als striktes JSON (`allow_nan=False`) über `VideoDesignCapsule` samt kalibrierter `YOFUKASHI_NIGHT_CAPSULE` (`hsv_sat_p90 <= 0.65`, `flat >= 88 %`, `backlit_to_lit_rim <= 0.55`).
2. **Drehbuch, Subtext & Requisitenbilanz (`brain/`, `design/prop_ledger.py`)**: `QDCreativeBrain` und `DramaArchitect` prüfen Stimmenabstand (`>= 25 Hz` F0), Anti-Floskel-Regeln und `Ma`-Stille. `PropConservationLedger` blockiert Mengenüberläufe, unerworbene Requisiten und exklusive Quantor-Widersprüche (z. B. `"last can"` vor einer zweiten Kopie).
3. **Radio Edit & Kontinuitäts-IR (`ir/`, `engines/h3_adapter.py`)**: Kompiliert `ShotGraphV3`, `VisualStateHandover`, `VoiceIdentitySpec` (`0` biometrische Klone), erhält offizielle `<Image 1..N>`, `<d>`, `</d>` und `<|cutoff|>`-Token und koppelt Hall/Pegel an die Einstellungsgröße (`EWS/WS`, `OTS/MS`, `CU/ECU`).
4. **Anti-Halo-Model-Sheets & gerichtetes Satsuei (`design/lighting_and_cel.py`, `satsuei/cel_satsuei_v3.py`)**: `RefSheetAntiHaloSpec` und `DirectionalLightingSpec` erzwingen neutrale, diffusionsbeleuchtete Referenzbögen und einseitiges Hauptlicht. Das reine NumPy-Modul `cel_satsuei_v3.py` übernimmt Fleckenglättung, weiche HSV-Sättigungsgrenze, dezentes `irotresu`, gerichtetes `para` und Kosinus-Ausblende.
5. **3-Ebenen-Komposition & Schauspielregeln (`design/composition_and_acting.py`, `continuity/`)**: Prüft Drittelregel, Negativraum (`>= 35 %`), Vordergrund-OTS-Tiefe, Schnittvarianz (`duration_cv >= 0.25`) und bannt unmotivierte Füllobjekte (Tschechows Mikro-Requisiten-Verbot wie `"tiny pebble"`). `RefBindingGuard`, `IdentityGuard`, `SceneFloorplanLock` und `Qwen2.5-Omni-7B` sichern Mehrcharakter-Szenen ab.
6. **Hybride Engines, Schlussatem & Reparatur (`engines/`, `critic/`)**: `HyperFrames` natives 4K-HTML/SVG (`0 MiB VRAM`), MIT `LivePortrait` mit `hysts/anime-face-detector-hrnetv2` (28-Punkt-Anime-ROI, null `insightface`), optionales `H3` / `PrefixStream 39f` sowie `EndingBreathSpec` (`0,8–1,2 s` Schwarzblende, `final_luma <= 12.0`).

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Shot-Graph &amp; 3-Ebenen-Staging</strong><br/>
      <code>ShotGraphV3</code>, <code>QDCreativeBrain</code>, <code>17k+5</code>/<code>4n+1</code>-Zeitraster und Schnitte über <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Schritt 01 Storyboard-Planung" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Kritiker &amp; 19 Reparaturrouten</strong><br/>
      Reine NumPy-Prüfungen erkennen Blendung, Halos, Standbilder, Achsensprünge und Requisitenfehler (<code>25/25</code> G1-G5 + <code>9/9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Schritt 02 Fehlererkennung und Reparatur" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-Spur-Stems</strong><br/>
      Rein synthetische Stimmen (<code>0</code> Klone), distanzgekoppelte Akustik, unveränderliche <code>mx</code>/<code>amx</code>-Spuren und <em>Ma</em>-Pausen.<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Schritt 03 Voice-First und Stems" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K-Upscale &amp; Cel-Satsuei</strong><br/>
      In-Process <code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>, <code>2.45x-3.64x</code> Schärfe), Fleckenglättung, Sättigungslimit und <code>on-2s</code>-Taktung.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Schritt 04 Real-CUGAN 4K Vergleich" width="100%"/></a>
    </td>
  </tr>
</table>

---

## 60-Sekunden-Offline-Schnellstart

Läuft komplett auf der CPU, ohne GPU, ohne Modelldownloads und ohne externe Dienste:

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

# Systemprüfung ohne torch
open-koma doctor --json

# Entwurf unter strikter Apache-only- und EU-Richtlinie planen
open-koma run "古天文台日晷悬案" \
  --profile local-8gb \
  --apache-only \
  --region DE \
  --pause-after-draft \
  --dry-run \
  --json

# Reinen stdlib-stdio-MCP-Server starten
open-koma mcp

# Offline-Tests, koma-bench, Preset-QA und Clean-Room-Audit ausführen
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/run_koma_bench.py
CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B scripts/open_koma_qa.py --preset presets/daily_comedy_cel_v1/preset.json --apache-only --json
python -X utf8 -B scripts/oss_preflight_audit.py --skip-tests --json
```

`koma-wish` ist ein Alias für `open-koma`. Weitere CLI-Optionen stehen in [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## `stdio`-MCP-Server (8 Tools) und NLE-Export

`koma_h3/v3/mcp_server.py` (`448 LOC`, stdlib JSON-RPC `2.0`, Protokoll `2024-11-05`) lehnt nicht-finite Zahlen ab, maskiert lokale Pfade, begrenzt Anfragen (`8 MiB`) und prüft JSON-Tiefe deterministisch in O(N) (`MAX_JSON_DEPTH = 128`) vor `json.loads`.

| MCP-Tool | Funktion |
| :--- | :--- |
| `koma_wish_draft` | Erstellt einen `ShotGraphV3`-Entwurf mit Lizenz- und Regionsprüfung |
| `koma_inspect_graph` | Prüft Topologie, Spielbarkeit und Contract-Hashes |
| `koma_patch_shot` | Ändert freigegebene Felder einzelner Einstellungen gezielt |
| `koma_render_hero` | Plant oder rendert die Hero-Stufe ab Checkpoint (`dry_run` möglich) |
| `koma_job_submit` | Reiht einen asynchronen Auftrag in `AsyncJobStore` ein |
| `koma_job_status` | Liefert Status und PII-bereinigtes `VideoReceipt` |
| `koma_draft_review_packet` | Bündelt Draft-URI, Physikbericht und Grundriss für VLM-Review |
| `koma_apply_critic_patch` | Wendet geprüfte Critic-Patches samt Diff und Beleg an |

**Timeline-Austausch**: `bridge_to_otio_shot_graph()` liefert OpenTimelineIO-kompatible Strukturen (`Apache-2.0`); `koma_h3/v3/nle_jianying.py` bietet einen optionalen `pyJianYingDraft`-Export (`Apache-2.0`).

---

## Verifizierte Benchmarks und offene Grenzen

| Lauf / Gate | Hardware / Modus | Ergebnis | Offene Hinweise |
| :--- | :--- | :--- | :--- |
| **`v0.6.0a0` + unveröffentlichtes `v0.6.1` CPU-Paket** | CPU (`CUDA_VISIBLE_DEVICES=-1`) | **`784/784` PASS** (`230,853 s`), `zero_trust --phase 3 --strict PASS` (`files=274, configs=6, total_loc=69399, active_errors=0`), `loc_ratchet --strict PASS` (`v3=15.685<=15.750`, `legacy=49.625<=49.645`, `facades=0`, `islands=0`), `koma-bench` **`18/18`** (`18/18` sauber, `0` Fehlalarme, `AWE=0.0`), `critic_fuzz AWE=0.0` (`25/25`, `wave_d=9/9`), `oss_preflight PASS` (`error_count=0`, `27` kuratierte Dateien, `14.457 MiB <= 18.000 MiB`) | Lücken 1–4 + Community-Prüfungen + Phase 5 geliefert (`tome_and_beat_cut.py`, `production_preflight.py`, `--bundle`, `beat_pop_mv_v1`, `koma-bench 18/18`); Paketversion bleibt `0.6.0a0` |
| **Lokale Cel-Comedy `v2` (`chibi-static-thor-v2`)** | RTX 5060 `8 GB` (`$0`, ohne Colab/API) | `1920x1080`, `24fps`, `464f / 19,333 s`, `final_luma=0.000`, `0` interne Jump-Cuts, `duration_cv=0.4222`, `1` `0,92 s` Szenenwechsel-Karte, `S01A->S01B` `Frame-0`-Naht `MAD=8.198`, Küche `S04->S05` `luma -0.83 / hist 0.989` & `S05->S06` `luma +7.35 / hist 0.976`, `lap_var_ratio 1.04-1.70x`, `pure_black_edge=0.07%`, `6/6` nicht-affin PASS, `6/6` Schärfe PASS, `shot_acting` `3/6 -> 5/6`, `-18,5 LUFS` / `LRA 9,0 LU` / `-1,6 dBTP`, `silence_lt36db=33.68%`, `cut_cliff_fraction=0.0`, `open_koma_qa.py --provenance --edit-continuity` Exit `0` | Offene Restpunkte: `on-2s/3s` `hold>=4f=3.9%` (Referenz `30.9%`); `S01_continuous [74, 76]` meldet weiter `interior_locked_camera_jump_cut` (`30 -> 2` nach Kalibrierung); `S04` behält `noisy_hold_judder` (`hold_noise=5.7968`); `S04` ohne direkten Kühlschrank-Aufprallframe; `gallery-06` Haarsträhne berührt oberen Rand; `gallery-07` Puffball verdeckt Gesicht (beabsichtigter Gag) |
| **`R32` Wave 5 (`v0.5.9-dev0`)** | Colab L4 `22 GB` (danach gelöscht) | `1920x1080`, `695f`, `28,958 s`, `-15,5 LUFS / -1,4 dBTP`, `sharpness=0.5022`; `ref_binding 6/6`, `Qwen2.5-Omni-7B` `6/6` (Personenzahl `2/2/2/1/2/2`, `trailing=False`), `sleeve_bleed_s06=0.0463`, `cuts 5/5`, `cons 4/4`, `frz=0.0s`, `47,0 Hz` F0-Abstand | 6 numerische Warnungen und 4 visuelle Designfehler durch `v3/design/` offline adressiert |
| **`R30` Wave 3 (`0.5.7.dev0`)** | Colab L4 `22 GB` | Freeze-Reduktion **`-95 %` (`2,458 s -> 0,125 s`)**; `1920x1080`, `313f`, `13,04 s`, `-16,5 LUFS`, `PrefixStream 39f` `seam_mae=3.41` | `on-2s`-Kadenz löst strikte `3.5x`-Judder-Warnung aus |
| **`R28` Fusion W1 (`0.5.5.dev0`)** | Colab L4 `22 GB` | `3840x2160` 4K, `266f`, `11,08 s`, **`12/12` Gates PASS** (`S03 av=+0.624`, `S05 av=+0.727`, `hair_delta_e=0.0`) | Visuelle Nachkontrolle führte zu Wave 2–5 |
| **`R21-R23` lokal auf 8 GB** | RTX 5060 Laptop `8 GB` (`sm_120`) | `Wan2.2-TI2V-5B` GGUF (`5.558-7.108 MiB`, `2.004x` Step-Cache), `Real-CUGAN 4K`, `Qwen3-TTS` (`92,63`, `4/4`), `R23` Lip-Sync (`av_corr=0.690-0.778`) | `CosyVoice3` blockiert durch `torch==2.3.1+cu121`; kein `ffmpeg` im Standard-PATH |

---

## Reifegrad, Lizenz- und Regionsrichtlinie

- **Sofort nutzbar (CPU, ohne Gewichte)**: `ShotGraphV3`, `QDCreativeBrain`, `DramaArchitect`, alle 6 Video-Design-Verträge + `cel_satsuei_v3.py`, `G1-G6`/Wave-D-Kritiker, `19` Reparaturrouten, `stdio`-MCP (`8` Tools), `VIDEO.md`-Probe und 4 `Apache-2.0`-Vorlagen (`examples/templates/01..04*.json`).
- **Optionale Extras für lokale/Cloud-Gewichte**: `native` (`torch`, `diffusers`, `spandrel`), `voice` (`voxcpm`, `qwen-tts`, `soundfile`), `audio` (`scipy`), `media` (`opencv-python-headless`, `Pillow`).
- **Keine gebündelten Gewichte, kein `insightface`**: Code, Schemas, Tests und CC0-Diagramme (`method.webp`, `step01..04`, `gallery-01..04`) stehen unter `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Alle `insightface`-Nennungen in `koma_h3/` sind Sperrwächter; Anime-ROI nutzt MIT `hysts/anime-face-detector-hrnetv2`.
- **Fan-Art-Ausnahme für Demo-Vorschauen**: Reihe 2 (`gallery-05..08`) sowie die integrierten lokalen Cel-Comedy-Schnitte in `hero-live-demo.webp` / `open_koma_readme_teaser_12s.gif` sind nicht-kommerzielle Community-Maskottchen-Vorschauen, **nicht** unter `Apache-2.0` neu lizenziert und nicht im Python-Wheel enthalten (`pyproject.toml`: `include = ["koma_h3*"]`, `docs*` ausgeschlossen). Siehe [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) Abschnitt 6.
- **Regionssperre**: `minimax_h3_*` wird unter `--apache-only` ausgeschlossen und für `EU/DE/UK/US/KR` sowie unbekannte/leere Regionen abgewiesen. Siehe [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

---

## Zitierung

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
