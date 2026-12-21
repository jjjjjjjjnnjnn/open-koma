# open-koma

[English](README.md) | [Deutsch](README.de.md) | [中文](README.zh-CN.md) | [日本語](README.ja.md)

**Deine GPU, dein Regisseur.**
Ein Apache-2.0 Open-Source-Harness für lokale KI-Videos ohne Gacha: aus einem Satz zu strukturierten Anime-Szenen auf 8-GB-GPUs, ohne geschlossene API-Paywalls.

![open-koma 12s Vorschau](promo_video/dist/open_koma_readme_teaser_12s.gif)

[![open-koma Keynote Cover](promo_video/dist/cover_16x9.png)](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0)

Vollständige 60-fps-Keynote-MP4s (EN/ZH, `16:9` 50s & `9:16` 42s) liegen unter [GitHub Releases v0.1.0](https://github.com/jjjjjjjjnnjnn/open-koma/releases/tag/v0.1.0).

- **Lizenz**: `Apache-2.0` für Code, Konfigurationen, Schemata und Tests in diesem Repository. **Keine Modellgewichte enthalten.** Externe Modelle (`MiniMax-H3`, `SeedVR2`, `Qwen3-TTS-VoiceDesign`, `CosyVoice3`, `Real-CUGAN`, `TAEH3`) laden Nutzer direkt beim Upstream-Anbieter unter der jeweiligen Lizenz (siehe [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)).
- **Status**: `v0.1.0` Alpha. Offline-CPU-Tests (`60/60` standalone; `349/349` Upstream-Suite), Critic-Fuzzer (`AWE = 0.0`) und Live-Messungen auf RTX 5060 Laptop 8 GB (Wave 6/6B) sind abgeschlossen.
- **Links**: [GitHub](https://github.com/jjjjjjjjnnjnn/open-koma) | [Hugging Face](https://huggingface.co/JiajunRong/open-koma)

---

## Problem und Ansatz

Geschlossene Video-APIs rechnen pro Zufallsversuch ab und liefern kaum editierbare Blackbox-Clips. Blindes Neu-Würfeln kostet Credits und behebt keinen gespiegelten Haarschmuck, keine eingefrorene Zuhörerfigur und keine ausgebrannten Bildränder.

`open-koma` trennt **Regie** und **Pixel-Sampling**:

1. **Wish-Brain (`koma_h3/wish_brain/`)**: Zerlegt eine kurze Vorgabe in `17k+5`-Frame-Blöcke, erzeugt `K=5` Konzepte, filtert Klischees aus und kompiliert sechsteilige Prompts mit `1.3-2.2s` `<|cutoff|>`-Untereinstellungen und Reaktionsschnitten.
2. **Voice-First Casting & ADR (`koma_h3/audio_acting/`)**: Bewertet Sprechproben gegen Stimmregister- und Obertonziele (`voice_caster.py`), blockiert unpassende TTS-Referenzen vor `<Audio 1>` (`acting_router.py`), extrahiert ruhige Atmo-Betten per `25ms`-RMS-Maske und mischt Stimmen via U87-ADR-Kette + Sidechain-Ducking (`-1.0 dBFS`).
3. **Harness (`koma_h3/harness/`)**: Pareto-DAG mit kanonischen Hashes, Split-Conformal-Pruner samt Clopper-Pearson-Auditschranke (`SHADOW` -> `ARMED` -> `DEMOTED_TO_SHADOW`), CRC32-mmap-Engram-Vault und gezielte Reparatur statt blindem Reroll.
4. **Critic & Fuzzer (`koma_h3/critic/`)**: 5 harte Gates und Fuzzer (`AWE == 0.0`, `false_rejects == 0`).
5. **Runtime & 4K-Upscale (`koma_h3/runtime/`)**: ComfyUI-API-Graphen mit `UnetLoaderGGUFDynamicVRAM`, dreistufigem Offload, Frame-0-`AddGuide` sowie `Real-CUGAN 2x` (8 GB) und `SeedVR2-3B INT8` (16–24 GB+).

---

## Architektur

```mermaid
flowchart LR
    W["Einzeiler-Wunsch (CLI)"] --> WB["Wish-Brain: K=5 Konzepte + Anti-Klischee"]
    WB --> IR["Director IR (17k+5 Blöcke, 1.3-2.2s Schnitte)"]
    IR --> VC["Voice-First Caster + ADR Mixer (-1.0 dBFS)"]
    IR --> RT["ComfyUI-Graph (3-Stufen-Offload)"]
    VC --> RT
    RT --> CP["Conformal Pruner + Audited Stopping Gate"]
    CP --> CG["5-Achsen Critic-Gates (AWE = 0.0)"]
    CG -->|"defect_code"| SR["Gezielte Reparatur (kein blindes Reroll)"]
    SR --> RT
    CG -->|"pass"| UP["Dual-4K (Real-CUGAN 8 GB / SeedVR2 16-24 GB+)"]
    UP --> OUT["Verifiziertes Hero-Paket + MP4 (-1.0 dBFS)"]
```

---

## Hardware-Matrix (`config/h3_profiles.json` v1.1)

| Profil | GPU / Speicher | Standard-DiT-Loader | Draft / Hero / Export | Offload-Strategie | Standard-Upscaler |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`rtx5060_8gb_32gb_ram`** (Standard) | RTX 5060 8 GB Laptop (`sm_120`), 31.64 GiB RAM | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1344x768` / `3840x2160` | 3-Stufen-Offload, `fast_disk=False` | `real_cugan` (8 GB verifiziert) |
| **`tier_24gb_l4_4090`** | L4 / RTX 4090 (`sm_89`), 24 GB VRAM, 48 GiB RAM | `UnetLoaderGGUFDynamicVRAM` | `832x480` / `1280x720` / `3840x2160` | 3-Stufen-Offload (`FP8`-DiT empfohlen) | `seedvr2` |
| **`tier_48gb_plus`** | 48 GB+ Workstation (`sm_90`/`sm_120`), 96 GiB RAM | `UNETLoader` | `1280x720` / `1920x1080` / `3840x2160` | Resident im VRAM | `seedvr2` |

---

## Verifizierte Benchmarks (RTX 5060 Laptop 8 GB / 32 GB Windows RAM)

Alle Live-Läufe liefen mit `fast_disk=False` und endeten sauber mit `LISTEN_8188=0`. Host-RAM erreichte **`31.7–32.3 GiB`** auf 32 GB RAM.

| Kennzahl | Ergebnis | Hinweis |
| :--- | :--- | :--- |
| Standalone-Unittests `open-koma` | **60/60 PASS** (`CUDA_VISIBLE_DEVICES=-1`, kein Top-Level-`torch`) | Upstream-Suite: `349/349` PASS |
| Critic-Fuzzer | **`AWE = 0.0`**, `0` False Rejects (`25/25` Exploits, `6/6` regulär) | `run_critic_fuzz_gate()` |
| Manifest-Schema `1.2` (`10` Modelle, `35.7458 GiB`) | Header & SHA-256 geprüft (`0` Gewichte im Repo) | `config/h3_model_manifest.json` |
| Flaggschiff `arm_e_male_adr` (`1024x576x124f @ 24fps`, `8-step`) | **`463.78s` Prompt / `491.64s` gesamt**, `VRAM 7,570 MiB`, `RAM 31,738.68 MiB` | `frozen=0.0`, `luma_jump=0.639`, ADR `peak=-4.602 dBFS`, `clip=0.0` |
| Baseline `arm_b_native_youth_voice` (`1024x576x124f`) | `497.58s` Prompt / `534.16s` gesamt, `VRAM 7,540 MiB` | `peak=-1.411 dBFS`, `clip=0.0` |
| Voice-First Casting (`Qwen3-TTS-12Hz-1.7B-VoiceDesign`) | `63s` für 5 Takes; Sieger **`85.03 / 129.3 Hz`** | `air 2.78%`, `tts_risk=0.0` |
| **`Real-CUGAN 4K`** (`3840x2160 @ 24fps`, `124f`) | **`618.89s`**, `VRAM 3,502 MiB`, `14.63 MiB` Datei | `peak=-1.461 dBFS`, `clip=0.0` (8-GB-Sieger) |
| `SeedVR2-3B INT8` 4K (`17f`-Chunk auf 8 GB) | `VRAM 7,837 MiB`, `>420s` je `17f`-Chunk | Empfohlen ab **`16–24 GB+` GPU** |
| Anime-Rhythmus (`on-2s`) | **`16.26 -> 12.0 eff_dps`** (`84 -> 62` eindeutige Bilder) | `on_2s_pct: 100.0%` |

### Falsifizierte Ansätze

| Versuch | Beobachteter Fehler | Maßnahme |
| :--- | :--- | :--- |
| `--fast-disk` (Windows NVMe, 32 GB RAM) | `148.2s/it` (`3.7x` langsamer), `RAM 32,227.1 MiB` | `fast_disk=False` fixiert |
| `12-step` Basismodell bei `CFG=1.0` (`arm_c`) | Audio unverständlich leise (`rms=-39.772 dBFS`) | `8-step` Turbo für Joint-AV behalten |
| Tiefe `93.5 Hz`-Sprecher-TTS als `<Audio 1>` | Verfälscht Altersregister der Figur | Anti-Stiff-TTS-Guard + Voice-First Casting |
| Verneinungen / Hz-Zahlen in VoiceDesign-Prompts | Kippt männliche Jugendstimmen auf `210.6–403.0 Hz` | Nur positive natürliche Beschreibung |
| Unbekannte Zeichenstile zero-shot (`BV1TsUHzjE4g`) | Drift ohne Stil-LoRA | `unseen_style_requires_few_shot_lora: true` |

---

## Schnellstart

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

Optionale externe Gewichte (prüfe vorher [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)):

```bash
export COMFYUI_MODELS_ROOT=/path/to/ComfyUI/models
python -X utf8 -B scripts/download_h3_models.py --seedvr2-only --models-root "$COMFYUI_MODELS_ROOT"
python -X utf8 -B scripts/download_h3_models.py --verify-only --include-seedvr2 --models-root "$COMFYUI_MODELS_ROOT"
```

---

## Ehrliche Grenzen

- **Few-Shot-LoRA für unbekannte Stile (`BV1TsUHzjE4g`)**: `v0.1.0` automatisiert noch kein Stil-LoRA-Training.
- **8-GB-Laptop-Grenze**: `Real-CUGAN 4K` läuft sauber; `SeedVR2-3B INT8` braucht praktisch `16–24 GB+` VRAM. RAM-Spitzen liegen nahe `32 GB`.
- **Lizenzgrenze**: Code ist `Apache-2.0`; externe `MiniMax-H3`-Gewichte stehen unter der **MiniMax-H3 Community License**.
- **Keine Medien/Gewichte im Repo**: `bench_h3_roofline.py --dry-run` meldet ehrlich `anchors_present: false`.

## Mitwirken & Sicherheit

[`CONTRIBUTING.md`](CONTRIBUTING.md) | [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) | [`SECURITY.md`](SECURITY.md) | [`ROADMAP.md`](ROADMAP.md) | [`NOTICE`](NOTICE) | [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
