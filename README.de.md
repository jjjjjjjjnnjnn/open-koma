<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Deine GPU, dein Regisseur.</strong><br/>
  Ein Apache-2.0 Open-Source-Harness für lokale KI-Videos ohne Gacha: aus einem Satz zu strukturierten Anime-Szenen auf 8-GB-GPUs, ohne geschlossene API-Paywalls.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4-Schnitt-Anime-Demo zur goldenen Stunde (1280x720 @ 12fps on-2s, aus Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="License: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1"><img src="https://img.shields.io/badge/release-v0.1.1-a65d37?style=flat-square" alt="Release v0.1.1"/></a>
  <a href="#verifizierte-benchmarks"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#-schnellstart"><img src="https://img.shields.io/badge/CPU%20tests-60%2F60%20PASS-567846?style=flat-square" alt="CPU tests: 60/60 PASS"/></a>
  <a href="#verifizierte-benchmarks"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#-updates">Updates</a> ·
  <a href="#-pipeline">Pipeline</a> ·
  <a href="#-schnellstart">Schnellstart</a> ·
  <a href="#-ausgaben">Ausgaben</a> ·
  <a href="#verifizierte-benchmarks">Benchmarks</a> ·
  <a href="#falsifizierte-ansätze--grenzen">Grenzen</a> ·
  <a href="#-zitat">Zitat</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## 🔥 Updates

- **2026-12-21 (`v0.1.1`)**: Alle Platzhalter durch eine originale CC0-**4-Schnitt-Anime-Sequenz zur goldenen Stunde** ersetzt (`7.75s`, `93` eindeutige `on-2s`-Zeichnungen @ `12.0 eff_dps`, Dual-DiT + `Qwen-Image-Edit` + `MiniMax-H3` + `Real-CUGAN 4K 3840x2160` + `Satsuei`-Finish; `1280x720`-Hero & `4K`/`1080p`-MP4s auf Releases), hybride **v3.1 Obsidian-&-Altgold-Videos** (7-Akt-Struktur + `113-BPM`-Score + `--custom-bgm`) neu gerendert, Test-Hinweis auf `60/60` aktualisiert und alle 10 `docs/images/*.webp`-Grafiken auf Obsidian-Gold hochskaliert.
- **2026-12-20 (`v0.1.0`)**: Erstveröffentlichung als Clean-Room `Apache-2.0`-Repo (ohne Modellgewichte), Offline-CPU-Tests `60/60` (Upstream `349/349`), Critic-Fuzzer `AWE = 0.0` und Live-Messungen auf RTX 5060 Laptop 8 GB (Wave 6/6B).

---

**Ein Wunsch. Ein Graph. Deine Hardware.**
Geschlossene Video-APIs rechnen pro Zufallsversuch ab und liefern Blackbox-Clips, bei denen ein gespiegelter Haarschmuck, eine eingefrorene Zuhörerfigur oder übersteuerte Dialoge den ganzen Take kosten. `open-koma` trennt Regie, Stimmcasting, Prüfung und gezielte Reparatur vom Pixel-Sampling, sodass bereits ein 8-GB-Laptop strukturierte Anime-Szenen lokal steuert.

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 Schuldach und vorbeifahrender Zug" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 Blick über die Schulter im Gegenlicht" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 Rote Schleife und wehendes Haar" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K Lächeln im Sonnenuntergang" width="24%"/></a>
</p>

---

## 🧭 Pipeline

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma Architekturdiagramm" width="100%"/>
</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · 6 Einstellungen planen</strong><br/>
      Wish-Brain zerlegt einen Satz in <code>17k+5</code>-Frame-Blöcke, <code>K=5</code> Konzepte, Anti-Klischee-Bewertung und <code>1.3-2.2s</code> <code>&lt;|cutoff|&gt;</code>-Untereinstellungen mit Reaktionsschnitten.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Schritt 01 Storyboard-Planung" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Erkennen &amp; reparieren</strong><br/>
      Reine NumPy-Gates auf 5 Achsen fangen Belichtungssprünge, Farbsäume, weiße Bildränder und Stillstände ab (<code>25/25</code> Exploits, <code>AWE = 0.0</code>) und leiten Fehlercodes gezielt zur Reparatur statt blind neu zu würfeln.<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Schritt 02 Critic-Treffer und Reparatur" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First ADR</strong><br/>
      Bewertet Takes im Zielband <code>110-185 Hz</code> (Sieger <code>129.3 Hz</code>, Wertung <code>85.03</code>, <code>2.78%</code> Luftanteil), blockiert steife <code>93.5 Hz</code>-Referenzen, extrahiert ein ruhiges Regenbett (<code>25ms</code> RMS) und senkt es um <code>-4.5 dB</code> bei <code>-1.0 dBFS</code> Limit.<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Schritt 03 Voice-First Casting und ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K &amp; on-2s</strong><br/>
      <code>Real-CUGAN 4K</code> (<code>MIT</code>) skaliert <code>1024x576</code> in <code>618.89s</code> bei <code>3,502 MiB</code> VRAM auf <code>3840x2160</code> (<code>SeedVR2-3B INT8</code> für <code>16-24 GB+</code>). Das Resampling trifft <code>on-2s</code> mit <code>12.0 eff_dps</code>.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Schritt 04 Real-CUGAN 4K Lupenvergleich" width="100%"/></a>
    </td>
  </tr>
</table>

<p align="center">
  Die Hero-Vorschau (<code>1280x720 @ 12fps on-2s</code>, 4 Schnitte) stammt vom lokalen <code>Real-CUGAN 4K</code>-Master (<code>3840x2160</code>; <code>open_koma_anime_showcase_4k.mp4</code> &amp; <code>1080p</code>), zusammen mit den <code>v3.1</code> Obsidian-&amp;-Altgold-MP4s unter <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.1">GitHub Releases v0.1.1</a>.
</p>

---

## ⚡ Schnellstart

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

Optionale externe Gewichte (vorher [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) prüfen):

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## 📦 Ausgaben

```text
open-koma_run/
├── hero_package.json          # Director IR, 17k+5-Blöcke, K=5 Konzepte, Anti-Klischee-Werte
├── workflow_api.json          # UnetLoaderGGUFDynamicVRAM ComfyUI-Graph (3-Stufen-Offload)
├── critic_report.json         # 5-Achsen-Gates, Conformal-Status, AWE-Fuzz-Nachweis
├── voice_cast_audit.json      # F0-Band / 4-10 kHz / Stiff-TTS-Ablehnungsprotokoll
├── audio_adr_master.wav       # Getrennte ADR-Spuren + -4.5 dB Ducking (-1.0 dBFS Limit)
├── shots_1024x576/            # Einzelclips & Frame-0 AddGuide-Lichtanker
└── final_4k_on2s.mp4          # Real-CUGAN 4K (3840x2160) + on-2s (12.0 eff_dps)
```

---

## Verifizierte Benchmarks

Lokal gemessen auf **RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM** (`fast_disk=False`, danach `LISTEN_8188=0`). Host-RAM-Spitze: **`31.7-32.3 GiB`**.

| Kennzahl | Ergebnis | Hinweis |
| :--- | :--- | :--- |
| Standalone-Tests `open-koma` | **60/60 PASS** (`CUDA_VISIBLE_DEVICES=-1`, kein Top-Level-`torch`) | Upstream-Suite: `349/349` PASS |
| Critic-Fuzzer | **`AWE = 0.0`**, `0` False Rejects (`25/25` Exploits, `6/6` regulär) | `run_critic_fuzz_gate()` |
| Manifest-Schema `1.2` (`10` Modelle, `35.7458 GiB`) | Header & SHA-256 geprüft (`0` Gewichte im Repo) | `config/h3_model_manifest.json` |
| Flaggschiff `arm_e_male_adr` (`1024x576x124f @ 24fps`, `8-step`) | **`463.78s` Prompt / `491.64s` gesamt**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB` | `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0` |
| Baseline `arm_b_native_youth_voice` | `497.58s` Prompt / `534.16s` gesamt, `VRAM 7,540 MiB` | `peak=-1.411 dBFS`, `clip=0.0` |
| Voice-First Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`) | `63s` für 5 Takes; Sieger **`85.03 / 129.3 Hz`** | `air 2.78%`, `tts_risk=0.0` |
| **`Real-CUGAN 4K`** (`3840x2160 @ 24fps`, `124f`) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` | `peak=-1.461 dBFS`, `clip=0.0` (8-GB-Sieger) |
| `SeedVR2-3B INT8` 4K (`17f`-Chunk auf 8 GB) | `VRAM 7,837 MiB`, `>420s / 17f` | Empfohlen ab **`16-24 GB+` GPU** |
| Anime-Rhythmus (`on-2s`) | **`16.26 -> 12.0 eff_dps`** (`84 -> 62` Bilder) | `on_2s_pct: 100.0%` |

---

## Falsifizierte Ansätze & Grenzen

| Versuch | Beobachteter Fehler | Maßnahme |
| :--- | :--- | :--- |
| `--fast-disk` (Windows NVMe, 32 GB RAM) | `148.2s/it` (`3.7x` langsamer), `RAM 32,227.1 MiB` | `fast_disk=False` fixiert |
| `12-step` Basismodell `CFG=1.0` (`arm_c`) | Audio kollabiert (`rms=-39.772 dBFS`) | `8-step` Turbo beibehalten |
| `93.5 Hz`-Sprecher-TTS als `<Audio 1>` | Verfälscht Altersregister | Anti-Stiff-TTS-Guard + Voice-First Casting |
| Verneinungen / Hz-Werte in VoiceDesign | Kippt auf `210.6-403.0 Hz` | Positive natürliche Sprache |
| `SeedVR2-3B INT8` 4K auf 8 GB | `VRAM 7,837 MiB`, `>420s / 17f` | 8 GB nutzt `Real-CUGAN`; `SeedVR2` ab `16-24 GB+` |
| Unbekannte Stile zero-shot (`BV1TsUHzjE4g`) | Drift ohne Stil-LoRA | `unseen_style_requires_few_shot_lora: true` |

Weitere Grenzen: keine Medien/Gewichte im Repo (`bench_h3_roofline.py --dry-run` meldet ehrlich `anchors_present: false`), RAM-Spitzen nahe `31.7-32.3 GiB` auf 32-GB-Laptops und Zielrhythmus `on-2s`/`on-3s` (`10.9-13.4 eff_dps`), nicht 60-fps-Realfilm.

---

## 📝 Zitat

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

## Lizenz & Upstream-Hinweis

- **Code, Konfigurationen, Schemata, Tests**: `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Vorschaubilder**: originale CC0-Anime-Stills (Regenbahnhof) für `open-koma`; keine `MiniMax-H3`-Gewichte oder nicht weiterverbreitbaren Upstream-Clips enthalten.
- **Externe Modelle**: `MiniMax-H3` & Turbo-LoRAs nutzen die **`MiniMax-H3 Community License`** (nicht Apache-2.0); `SeedVR2-3B`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3` nutzen `Apache-2.0`; `Real-CUGAN` & `TAEH3` nutzen `MIT`. Details in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

[`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
