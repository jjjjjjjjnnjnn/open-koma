<h1 align="center">open-koma</h1>

<p align="center">
  <strong>Ein Wunsch. Ein Film. Schluss mit Closed-API-Monopolen.</strong><br/>
  Einen Satz eingeben, lokal auf deiner 8-GB-GPU Regie führen, prüfen und gezielt reparieren — Apache-2.0, null Gebühren pro Reroll.
</p>

<p align="center">
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.3">
    <img src="docs/images/hero-live-demo.webp" alt="open-koma 4-Schnitt-Anime-Vorschau (1280x720 @ 12fps on-2s, skaliert aus Real-CUGAN 4K)" width="100%"/>
  </a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-388160?style=flat-square" alt="Lizenz: Apache-2.0"/></a>
  <a href="https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.4.4"><img src="https://img.shields.io/badge/release-v0.4.4-a65d37?style=flat-square" alt="Release v0.4.4"/></a>
  <a href="#verifizierte-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/VRAM-8%20GB%20RTX%205060-496eaa?style=flat-square" alt="VRAM: 8 GB RTX 5060"/></a>
  <a href="#5-minuten-schnellstart"><img src="https://img.shields.io/badge/CPU%20tests-233%2F233%20PASS-567846?style=flat-square" alt="CPU-Tests: 233/233 PASS"/></a>
  <a href="#verifizierte-benchmarks-rtx-5060-laptop-8-gb"><img src="https://img.shields.io/badge/critic%20AWE-0.0-7a634b?style=flat-square" alt="Critic AWE: 0.0"/></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.de.md">Deutsch</a> | <a href="README.zh-CN.md">中文</a> | <a href="README.ja.md">日本語</a>
</p>

<p align="center">
  <a href="#warum-wish-to-video">Vergleich</a> ·
  <a href="#wie-aus-einem-wunsch-ein-film-wird">Ablauf</a> ·
  <a href="#was-heute-direkt-funktioniert">Status</a> ·
  <a href="#5-minuten-schnellstart">Schnellstart</a> ·
  <a href="#verifizierte-benchmarks-rtx-5060-laptop-8-gb">Benchmarks</a> ·
  <a href="#grenzen--falsifizierungen">Grenzen</a> ·
  <a href="#updates">Updates</a> ·
  <a href="https://huggingface.co/JiajunRong/open-koma">Hugging Face</a>
</p>

---

## Warum Wish-to-Video?

| Kriterium | Closed Video-APIs (Pay-per-Gacha-Monopol) | Manuelle 40-Node-Workflows | `open-koma` (Lokales Wish-to-Video) |
| :--- | :--- | :--- | :--- |
| **Kosten pro 10 Takes** | Jede Generierung und jeder Fehlversuch kostet API-Miete | Nur Strom, aber stundenlange Node-Pflege | Nur Strom; `Apache-2.0`-Kernel ohne API-Gebühren und ohne gebündelte Gewichte |
| **1 fehlerhaftes Bild/Zitat fixen** | Neu bezahlen und hoffen, dass der Rest stabil bleibt | Manuelle Masken, Schnitte und Node-Verdrahtung | `19` deterministische Reparatur-Routen (`surgical_repair.py`), kein blindes Reroll |
| **Regie & Dramaturgie** | Ein-Prompt-Lotterie ohne Aufbau, Subtext oder Achse | Externe Tabellen getrennt vom Render-Graph | Autonomes 5-Stufen-`StoryRoom`, 3-Ebenen-`ShotDirector`, `ColorScript`, `Axis180` und `G6` |
| **Abhängigkeit / Lock-in** | Black-Box-Quoten, Preisänderungen, geschlossene Gewichte | Fragile Custom-Node-Graphen | `Apache-2.0`-Harness, 4 Prompt-Dialekte, austauschbare offene Backends (`--apache-only`) |

<p align="center">
  <a href="docs/images/gallery-01-rooftop-train.webp"><img src="docs/images/gallery-01-rooftop-train.webp" alt="01 Dachkulisse und Zug im Abendlicht" width="24%"/></a>
  <a href="docs/images/gallery-02-shoulder-turn.webp"><img src="docs/images/gallery-02-shoulder-turn.webp" alt="02 Gegenlicht-Schulterblick" width="24%"/></a>
  <a href="docs/images/gallery-03-ribbon-wind.webp"><img src="docs/images/gallery-03-ribbon-wind.webp" alt="03 Rotes Band und Haar im Wind" width="24%"/></a>
  <a href="docs/images/gallery-04-smile-4k.webp"><img src="docs/images/gallery-04-smile-4k.webp" alt="04 Real-CUGAN 4K Nahaufnahme" width="24%"/></a>
</p>

---

## Wie aus einem Wunsch ein Film wird

Der regenfreie Wunsch hinter dem 4-Schnitt-Showcase (`7.75s`) oben: `"Goldene Stunde auf dem Dach, ein Pendlerzug fährt vorbei, ruhige Drehung und ein Lächeln."`

<p align="center">
  <img src="docs/images/method.webp" alt="open-koma 5-Stufen-Architekturdiagramm" width="100%"/>
</p>

1. **`StoryRoom` 5-Stufen-Drehbuch + `G6` (`story_room.py`, `story_critic.py`)**
   Wählt einen von 6 wunschadaptiven Archetypen, extrahiert echte Anker (`Dach`, `Pendlerzug`, `Drehung`, `Lächeln`), erzeugt freie Prosa (`temp=0.90`, `top_p=0.92`, kein starres JSON-Schema), erzwingt genau einen Höhepunkt samt Ursache-Wirkung (`value_turn`, `subtext_layers`: `said`/`unsaid`/`unsayable`, `echo_prop`, `open_loop_hook`), prüft gegen AI-Floskeln (`script_anti_ai`) und komprimiert Vorgaben auf `<= 30%`. `G6` führt bis zu `3` interne Korrekturschleifen ohne manuelle Pause aus.
2. **`ShotDirector`, `ColorScript`, `Axis180` & 4-Dialekt-`DirectorIR` (`shot_director.py`, `director_ir.py`)**
   Plant Einstellungsgrößen (`WS -> MCU -> ECU -> CU`, `28/50/85/85 mm`), 3-Ebenen-Staging (Geländer vorn, Figur in der Mitte, Sonne und Wolken hinten), einen goldenen `ColorScript`-Schlüssel, `FLAT_2D_UNSAFE_MOVES`-Remapping und `validate_axis_180_continuity`. Richtet Blöcke auf `17k+5` (`minimax_h3`) oder `4n+1` (`wan22_apache`) aus, bündelt kompatible `G1`/`G2`-Einheiten (`generation_units`) und kompiliert 4 Prompt-Dialekte (`minimax_h3`, stummes `<=100`W `wan22_apache`, positives `seedance_style`, `kling_style`).
3. **Voice-First-Casting + 4-Spur-`DX/MX/FX/AMX` + *Ma*-Stille (`koma_h3/audio_acting/`)**
   Erzwingt `require_synthetic_or_cc0_anchor=True` (kein biometrisches Klonen), vergibt feste `(S1)`/`(S2)`-Rollen, trennt Sprache sauber aus `overall_soundscape`, sichert unveränderliche `FourBedStemManifest`-Spuren (`mx`/`amx`), erlaubt nur Kontakt-Foley und schneidet klickfreie *Ma*-Ruhepausen (`-72.0 dB` in `R16-001`) mit `-2.5 dBFS` Pre-AAC-Reserve.
4. **Naht-Fortsetzung, 4K-Upscaling & `on-2s`-Rhythmus (`koma_h3/runtime/`)**
   `PrefixStream 39f` glättet Blockübergänge (`5.454 -> 0.810` rohe Helligkeitsstufe, `-85.1%` in `R12-001`). In-Process-`spandrel` `2xHFA2kReal-CUGAN` (`MIT`) skaliert auf `3840x2160`; `anime_cadence_engine.py` zielt auf `10.9-13.4 eff_dps`.
5. **`G1–G6`-Kritik, 19 Reparatur-Routen & `VIDEO.md` (`critic/`, `harness/`, `reverse/`)**
   Erkennt Belichtungssprünge (`<= 215.0`), gefrorene Kamera (`dead_freeze_motion`), *Ma*-Schwarzbild-Whitelists, Text-Überladung, VBench-2.0-Treue und `axis_180_flip`. Steuert `19` feste Reparaturen (`DEFECT_TO_REPAIR_ACTION`) und exportiert kompakte `VIDEO.md` + `video/*.md`-Analyse-Bündel.

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>01 · Blöcke &amp; 3-Ebenen-Staging</strong><br/>
      <code>StoryRoom</code>, <code>K=5</code> Alternativen, <code>17k+5</code>/<code>4n+1</code>-Raster und vier Dach-Schnitten (<code>1.25s</code> / <code>1.75s</code> / <code>1.67s</code> / <code>3.08s</code>), getrennt durch <code>&lt;|cutoff|&gt;</code>.<br/><br/>
      <a href="docs/images/step01-storyboard.webp"><img src="docs/images/step01-storyboard.webp" alt="Schritt 01 Storyboard-Planung" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>02 · Erkennen &amp; gezielt reparieren</strong><br/>
      NumPy-Kritiker fangen Blendung, Farbsäume, weiße Ränder, erstarrte Figuren und Achsenfehler ab (<code>34/34</code> Exploits: <code>25</code> G1-G5 + <code>9</code> Wave D, <code>AWE = 0.0</code>).<br/><br/>
      <a href="docs/images/step02-repair.webp"><img src="docs/images/step02-repair.webp" alt="Schritt 02 Fehlererkennung und Reparatur" width="100%"/></a>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>03 · Voice-First &amp; 4-Spur-Stems</strong><br/>
      Synthetisches Vorsprechen im Band <code>110-185 Hz</code> (Sieger <code>129.3 Hz</code> / <code>85.03</code>), gesperrte <code>mx</code>/<code>amx</code>-Spuren, Kontakt-Foley und eine <em>Ma</em>-Pause (<code>-72.0 dB</code>).<br/><br/>
      <a href="docs/images/step03-voice-adr.webp"><img src="docs/images/step03-voice-adr.webp" alt="Schritt 03 Voice-First und ADR" width="100%"/></a>
    </td>
    <td width="50%" valign="top">
      <strong>04 · 4K &amp; on-2s-Taktung</strong><br/>
      In-Process-<code>spandrel</code> <code>Real-CUGAN 4K</code> (<code>MIT</code>) auf 8 GB (Schärfe <code>2.45x</code>-<code>3.64x</code>; <code>SeedVR2-3B INT8</code> für <code>16-24 GB+</code>) mit <code>on-2s</code>-Rhythmus.<br/><br/>
      <a href="docs/images/step04-4k-loupe.webp"><img src="docs/images/step04-4k-loupe.webp" alt="Schritt 04 Real-CUGAN 4K Vergleich" width="100%"/></a>
    </td>
  </tr>
</table>

---

## Was heute direkt funktioniert

| Stufe | Reifegrad (`v0.4.2`) | Ohne ComfyUI-Server? | Hinweis |
| :--- | :--- | :--- | :--- |
| Wunsch -> `StoryRoom` -> `ShotDirector` -> 4-Dialekt-`DirectorIR` -> `G6` | **Reale CPU (Template-Standard)** | Ja (`0` HTTP/Socket-Aufrufe) | `DeterministicCreativeWriter` läuft offline; lokales `.gguf`-Modell braucht optionales `llama-cpp-python` + `.gguf` |
| `G1-G6`, Wave-D-Fuzz, `19` Routen, `VIDEO.md` | **Reale CPU (NumPy/stdlib)** | Ja | Kein Top-Level-`torch`; `AWE = 0.0`, `0` Fehlalarme |
| 4-Spur-`DX/MX/FX/AMX`, *Ma*-Pause, RMS-Angleich | **Reales lokales NumPy + FFmpeg** | Ja | Verifiziert an `R14-001`-WAVs (`-72.0 dB`, `-5.8206 dBTP`) |
| `Real-CUGAN 4K` (`spandrel`) & `comfy_kitchen` `sm_120` | **Reale In-Process-RTX-5060-GPU** | Ja | Benötigt `spandrel` / `comfy_kitchen` in der aktiven Python-Umgebung |
| Echte `MiniMax-H3` / `Wan 2.2` / `Z-Image-Turbo`-Diffusion | **Optionales Legacy-ComfyUI `v0.49.0`** | **Nein** (`--execution-mode external_legacy`) | `NativeFilmEngine` ist aktuell **reiner Planer** (`render_status="plan_only"`); In-Process-DiT ist Ziel für `v0.5` |
| Expressive TTS (`CosyVoice3` / `Qwen3-TTS`) | **Externes Skript / blockiert** | Ja (eigenes Skript) | `open-koma` enthält Routing/Prosodie; `CosyVoice3` ist `BLOCKED_RUNTIME_DEP` (`torch==2.3.1+cu121`) |

---

## 5-Minuten-Schnellstart

```bash
git clone https://github.com/jjjjjjjjnnjnn/open-koma.git
cd open-koma
python -m pip install -e ".[dev]"

CUDA_VISIBLE_DEVICES=-1 python -X utf8 -B -m unittest discover -s tests -v
python -X utf8 -B scripts/oss_preflight_audit.py

open-koma \
  --wish "Ein 20-sekundiger Anime-Kurzfilm über einen Fuchs mit roter Laterne" \
  --backend wan22_apache \
  --apache-only \
  --dry-run \
  --json
```

`koma-wish` ist ein Alias für `open-koma`. Alle 26 CLI-Flags stehen in [`ARCHITECTURE.md`](ARCHITECTURE.md).

### Wichtige CLI-Flags (`scripts/wish.py`)

| Flag | Standard | Zweck |
| :--- | :--- | :--- |
| `--wish` | Pflicht | Wunsch in `EN`, `ZH`, `DE` oder `JA` |
| `--execution-mode` | `native` | `native` (Zero-Daemon-Planer) oder `external_legacy` (ComfyUI / externes LLM) |
| `--backend` | `auto` | `minimax_h3`, `pi_h3_dwd`, `h3_prefix_stream`, `wan22_apache`, `longlive_v2_apache`, `code_render_spec` |
| `--apache-only` | `false` | Nur `Apache-2.0`-Backends zulassen |
| `--resolution` / `--upscaler` | `auto` / `auto` | `480p`..`4k`; `real_cugan` oder `seedvr2` |
| `--blocks` / `--steps` | `auto` / `auto` | Blöcke (`1-6`) und Schritte (`4`, `8`, `12`) |
| `--native-llm-gguf` | `None` | Optionaler lokaler `.gguf`-Pfad für Stufe 0 |
| `--offline-story` / `--dry-run` / `--json` | `false` | Deterministischer Offline-Lauf, kein GPU-Bedarf, JSON-Ausgabe |

### Ausgabestruktur

```text
open-koma_run/
├── hero_package.json     # Director IR, StoryScript, ColorScript, G6, NativeFilmEngine-Plan, Traces
├── wish_spec.json        # Sprache, Intent-Flags, Optik-Regeln, MotionLexicon-Treffer
└── director_ir.json      # Zeitgitter-Blöcke, active_dialect_prompts, generation_units, planned_holds
```

---

## Verifizierte Benchmarks (RTX 5060 Laptop 8 GB)

Gemessen auf **RTX 5060 Laptop 8 GB (`sm_120`) / 32 GB Windows RAM** (`fast_disk=False`, danach `LISTEN_8188=0`):

| Messung | Ergebnis | Hinweis |
| :--- | :--- | :--- |
| Standalone-Tests `open-koma` | **`162/162` PASS** (`CUDA_VISIBLE_DEVICES=-1`, kein Top-Level-`torch`) | Upstream-Suite: `349/349` PASS |
| Critic-Fuzzer | **`AWE = 0.0`**, `0` Fehlalarme (`25/25` G1-G5 + `9/9` Wave D) | `run_critic_fuzz_gate()` |
| **`R17-001` Zero-Daemon-Stage-3-Ausführung** | **`0` HTTP/Socket-Calls**, `0` Downloads, `partial_executed`: `Qwen3-TTS` `4` Sätze (`4,095.58 MiB`, `-2.5578 dBTP`, RMS `4.681->0.0 dB`, `4-bed` unverändert + *Ma*) + `spandrel` 4K `12f` (`58.432s`, `2,010.91 MiB`, `2.446x` vs Bicubic 4K, WCAG `11.361`/`7.254`) | `stage_0/1/2` bleiben ehrlich `plan_only` |
| **`R16-001` Zero-Daemon + `spandrel` 4K** | **`0` Socket/`urlopen`-Aufrufe** bei laufendem `:11434`; **`2xHFA2kReal-CUGAN`** 4K in **`1.182s`** (`2,048.68 MiB`), `LapVar 3.62 -> 13.19` (**`3.642x`**) | `5/5` `comfy_kitchen`-Kernels (`sol_attn 3.764 ms`, `nvfp4 4.947 ms`, `MAE=0.0716`) |
| **`R16-001` 4-Spur-Audio + *Ma*** | **`72.0 dB`** Pegelabfall, `mx`/`amx` unverändert, Post-AAC **`-5.8206 dBTP`** | Synthetische `R14-001`-WAVs; `0` biometrische Klone |
| **`R16-001` D3.1 Leak-Ablation** | Regen/Wetter/Cool-Cyan **`48 -> 0`**, Soundscape **`54 -> 0`**, Lock **`3 -> 0`** | `3` Nicht-Regen-Wünsche (`b4f4f51 -> 8b7cefe`) |
| **`R15-001` Folklore-E2E (2 Blöcke)** | B1 `84.53`, B2 **`92.98`**, RMS **`5.941 -> 0.000 dB`**, `-7.7927 dBTP` | `472-528s` / `~5s`-Block, `VRAM 7,380 MiB`, `eff_dps=5.51` |
| **`R14-001` Qwen3-TTS-1.7B** | `4` Sätze in **`47s`** (`VRAM 4,276 MiB`), `-2.8436 dBTP` | `CosyVoice3` (`5.0543 GiB`) `BLOCKED_RUNTIME_DEP` |
| **`R12-001` `PrefixStream 39f`** | Naht-Sprung **`5.454 -> 0.810` (`-85.1%`)**, 6f **`5.925 -> 1.021`** | `MAE 5.922 -> 2.939`, `0` Abstürze |
| **`Real-CUGAN 4K` (124f)** | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` Datei | `peak=-1.461 dBFS`, `clip=0.0` |

### Hardware-Profile (`config/h3_profiles.json` v1.1)

| Profil | GPU / RAM | DiT-Loader | Draft / Hero / Export | Offload | Upscaler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** | RTX 5060 8 GB, 31.64 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3-stufig, `fast_disk=False` | `real_cugan` |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090, 24 GB / 48 GiB | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3-stufig (`FP8`) | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+, 96 GiB | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | Resident | `seedvr2` |

---

## Grenzen & Falsifizierungen

| Getestete Idee | Befund | Maßnahme |
| :--- | :--- | :--- |
| `--fast-disk` auf Windows NVMe + 32 GB | `148.2s/it` (`3.7x` langsamer), `RAM 32,227.1 MiB` | `fast_disk=False` fixiert |
| `12-step`-Basismodell mit `CFG=1.0` | Audio brach ein (`rms=-39.772 dBFS`) | Turbo `8-step` beibehalten |
| `pi-H3 1.5` auf `ref2va Q4_K` (`R11-001`) | Braucht `fl2va`; Blöcke `25-49` `>rank 1024` | `NO-GO_BLOCKED_BASE_VARIANT` |
| `Spark-Attn` auf 8 GB (`R11-001b`) | `80.53 -> 82.79`, aber `0.947x` PCIe-limitiert | Standardmäßig aus |
| `CosyVoice3` auf `sm_120` / Py3.13 | Erzwingt `torch==2.3.1+cu121` | `BLOCKED_RUNTIME_DEP`, kein Downgrade |
| `R15-001` Bewegungsdichte | `eff_dps=5.51` (unter `[10.9, 13.4]`) | Ehrlich ausgewiesen |
| `native`-Modus Live-Diffusion (`v0.4.3`) | DiT bleibt `plan_only`; 2.5D-ONNX-Parallaxe & Stage 3 laufen lokal | Echte Diffusion bis `v0.5` über `external_legacy` (ComfyUI) |
| Getrennte Python-Umgebungen | `spandrel`/`comfy_kitchen`/`imageio_ffmpeg` nur in `comfy_python`, `soundfile` nur in `sys_python`, kein `llama_cpp` | Klar dokumentiert; Template-Fallback aktiv |

---

## Updates

- **2026-12-22 (`v0.4.4`)**: Autonomer **Design-Then-Lock-Stimm- & Szenenaudio-Designer** (`CharacterVoiceBible`, `SceneAudioBlueprint`, `voice_designer.py`, adaptive 4-Spur-Betten, `Qwen3-TTS-VoiceDesign` K=3 -> `Base`-Lock, `0` biometrische Klone; `R19-001`: lokales `Qwen3.5-9B-Q4_K_M.gguf` + **`naturalness=96.24/100`**, `speaker_f0_cv=0.0566`, `4,162.92 MiB`, `0` Netzcalls); `NativeDiffusersKeyframeExecutor`, auflösungsrelative Zoom-Schwelle (`3.2 px` @ `1600px`) und `ROADMAP.md` (`233/233` Tests).
- **2026-12-22 (`v0.4.3`)**: Alle 5 Audit-Punkte von `@John6666` (`t/194294`) geschlossen (`wan_graph.py` 5B 48ch vs. A14B 16ch, `Fraction`-`plan_cuts`, CPU-testbarer `ltx_graph.py`-`8n+1`-Adapter, getrennte Blank-/Limited-Palette-Prüfung, Peak-Op-/RAM-Telemetrie + `intermediate_canvas`); `step_cache.py` (inspiriert von `@bennylabs`), Zero-Daemon-`native_depth_parallax.py`, `CameraOpticsSpec` Dolly-vs-Zoom-Critic, `BeatGridSpec`/`plan_bpm_cuts`/`estimate_wav_bpm_pure_numpy`, `compile_reference_sheet_guard` und `compile_op_blueprint_timeline` (`212/212` Tests; `R18-001` mit `0` Netzwerkzugriffen, `12.0 eff_dps`).
- **2026-12-22 (`v0.4.2`)**: Alle 10 HF-Hub-Bilder auf `resolve/main/docs/images/*.webp` umgestellt (+ Regressionstest); Protocol-basierte Stage-Executoren (`StageExecutionReport`, `NativeVoiceSynthesisExecutor`, `NativeVideoFinishExecutor`, `ctransformers`, `R17-001` `partial_executed` ohne Daemons); `DefectTrace` nach `L0 contracts.py` verschoben; `DepthPlaneParallaxSpec`, WCAG-`4.5:1`-Pixelkontrast, `eval_flywheel` (Cohen's Kappa) und `plan_motion_density_budget` (`162/162` Tests).
- **2026-12-22 (`v0.4.1`)**: 4 READMEs, `HF_README.md` und `ARCHITECTURE.md` neu aufgebaut (inkl. ehrlicher Reifegradtabelle); `NativeFilmEngine` in `AnytimeDirector` verdrahtet (`plan_only`), aktive Dialekte & `generation_units` in `DirectorIR`, `audit_chinese_spoken_craft` in `story_critic.py`, Wave-D-Fuzz (`9/9`) in `run_critic_fuzz_gate()`, DE/JA-Fixes in `story_room.py`, Fail-Closed-Blocklist und `allow_nan=False`.
- **2026-12-22 (`v0.4.0`)**: Zero-Daemon-Grundgerüst (Wave C1), 5-Schichten-Skill-Fusion (Wave D0-D2), `R16-001` (`0` Daemon-Calls, `spandrel` 4K `3.642x`, 4-Spur + `-72.0 dB` *Ma*) und Wave D3.1 Leak-Bereinigung (`48->0`, `54->0`).
- **2026-12-21 (`v0.3.0`)**: Atomare Verträge, autonomes `StoryRoom`/`ShotDirector`/`G6`, `motion-prompt` (`168` Begriffe), `WorldMem`, `VIDEO.md` und `R12-001`-Fixes.
- **2026-12-21 (`v0.2.0`)**: `BackendRegistry`, `wan22_apache` (`4n+1`), `compositor_fx`, `style_lora_recipe`, `EN/ZH/DE/JA`-Parser und Kalibrator.
- **2026-12-21 (`v0.1.1`)**: Originale CC0-4-Schnitt-Vorschau (`7.75s`, `Real-CUGAN 4K`).
- **2026-12-20 (`v0.1.0`)**: Erstveröffentlichung (`Apache-2.0`, `60/60`, `AWE = 0.0`).

---

## Zitierung

```bibtex
@software{open_koma_2026,
  title   = {open-koma: Wish-to-Video local director harness for 8 GB GPUs},
  author  = {open-koma contributors},
  year    = {2026},
  version = {0.4.4},
  license = {Apache-2.0},
  url     = {https://github.com/jjjjjjjjnnjnn/open-koma}
}
```

---

## Lizenz & Hinweise

- **Code, Konfigs, Schemata, Tests**: `Apache-2.0` ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- **Vorschauen**: originale CC0-Grafiken ohne Modellgewichte.
- **Externe Gewichte** (`MiniMax-H3` & Turbo-LoRAs unter **`MiniMax-H3 Community License`**, nicht Apache-2.0; `SeedVR2-3B`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3` unter `Apache-2.0`; `Real-CUGAN`, `TAEH3` unter `MIT`): direkt vom Upstream laden. Siehe [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CHANGELOG.md`](CHANGELOG.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) · [`SECURITY.md`](SECURITY.md) · [`ROADMAP.md`](ROADMAP.md)
