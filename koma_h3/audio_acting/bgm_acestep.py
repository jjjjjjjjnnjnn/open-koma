# SPDX-License-Identifier: Apache-2.0
"""ACE-Step 1.5 Turbo ComfyUI BGM workflow builder (pure stdlib).

Verified directly against installed ComfyUI `comfy_extras/nodes_ace.py` and
`comfy_extras/nodes_audio.py`:
- `TextEncodeAceStepAudio1.5` (inputs: clip, tags, lyrics, seed, bpm, duration,
  timesignature, language, keyscale, generate_audio_codes, cfg_scale, temperature,
  top_p, top_k, min_p)
- `EmptyAceStep1.5LatentAudio` (inputs: seconds, batch_size)
- `VAEDecodeAudio` (inputs: samples, vae)
- `SaveAudioAdvanced` / `SaveAudio` (inputs: audio, filename_prefix[, format])

Zero top-level heavy imports. Strict RFC-8259 JSON serializability.
"""

from __future__ import annotations

import json
import math
from typing import Any

ACESTEP15_TEXT_ENCODE_NODE = "TextEncodeAceStepAudio1.5"
ACESTEP15_EMPTY_LATENT_NODE = "EmptyAceStep1.5LatentAudio"
ACESTEP15_DEFAULT_CKPT = "ace_step_1.5_turbo_aio.safetensors"
ACESTEP15_VALID_TIMESIGNATURES: tuple[str, ...] = ("2", "3", "4", "6")
ACESTEP15_VALID_KEYS: tuple[str, ...] = tuple(
    f"{root} {quality}"
    for quality in ("major", "minor")
    for root in ("C", "C#", "Db", "D", "D#", "Eb", "E", "F", "F#", "Gb", "G", "G#", "Ab", "A", "A#", "Bb", "B")
)


def build_acestep15_bgm_workflow(
    prompt: str,
    *,
    duration_s: float = 15.0,
    bpm: int = 110,
    steps: int = 8,
    seed: int = 42,
    ckpt_name: str = ACESTEP15_DEFAULT_CKPT,
    filename_prefix: str = "koma_h3/bgm",
    lyrics: str = "[instrumental]",
    timesignature: str = "4",
    language: str = "en",
    keyscale: str = "D minor",
    generate_audio_codes: bool = False,
    cfg: float = 1.0,
    cfg_scale: float = 2.0,
    sampler_name: str = "euler",
    scheduler: str = "simple",
    shift: float = 3.0,
    temperature: float = 0.85,
    top_p: float = 0.9,
    top_k: int = 0,
    min_p: float = 0.0,
    batch_size: int = 1,
    save_format: str = "flac",
) -> dict[str, dict[str, Any]]:
    """Build a verified ComfyUI ACE-Step 1.5 Turbo AIO instrumental BGM workflow dict."""
    tags = str(prompt or "").strip()
    if not tags:
        raise ValueError("ACE-Step 1.5 BGM prompt/tags must be non-empty")
    dur = float(duration_s)
    if not (math.isfinite(dur) and 1.0 <= dur <= 2000.0):
        raise ValueError(f"duration_s must lie in [1.0, 2000.0], got {duration_s!r}")
    bpm_i = int(bpm)
    if isinstance(bpm, bool) or not (10 <= bpm_i <= 300):
        raise ValueError(f"bpm must be an int in [10, 300], got {bpm!r}")
    steps_i = int(steps)
    if isinstance(steps, bool) or not (1 <= steps_i <= 100):
        raise ValueError(f"steps must be an int in [1, 100], got {steps!r}")
    ts = str(timesignature or "4").strip()
    if ts not in ACESTEP15_VALID_TIMESIGNATURES:
        raise ValueError(f"timesignature must be one of {ACESTEP15_VALID_TIMESIGNATURES}, got {timesignature!r}")
    key = str(keyscale or "D minor").strip()
    if key not in ACESTEP15_VALID_KEYS:
        raise ValueError(f"keyscale {keyscale!r} is not supported by {ACESTEP15_TEXT_ENCODE_NODE}")
    ckpt = str(ckpt_name or ACESTEP15_DEFAULT_CKPT).strip()
    if not ckpt:
        raise ValueError("ckpt_name must be non-empty")
    fmt = str(save_format or "flac").strip().lower()
    if fmt not in ("flac", "mp3", "opus"):
        raise ValueError(f"save_format must be 'flac', 'mp3', or 'opus', got {save_format!r}")

    save_inputs: dict[str, Any] = {
        "audio": ["7", 0],
        "filename_prefix": str(filename_prefix),
        "format": fmt,
    }
    if fmt in ("mp3", "opus"):
        save_inputs["format.quality"] = "320k" if fmt == "mp3" else "192k"

    wf: dict[str, dict[str, Any]] = {
        "1": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": ckpt},
            "_meta": {"title": "Load ACE-Step 1.5 Turbo AIO"},
        },
        "2": {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": float(shift)},
            "_meta": {"title": "ModelSamplingAuraFlow"},
        },
        "3": {
            "class_type": ACESTEP15_TEXT_ENCODE_NODE,
            "inputs": {
                "clip": ["1", 1],
                "tags": tags,
                "lyrics": str(lyrics),
                "seed": int(seed),
                "bpm": bpm_i,
                "duration": round(dur, 2),
                "timesignature": ts,
                "language": str(language or "en"),
                "keyscale": key,
                "generate_audio_codes": bool(generate_audio_codes),
                "cfg_scale": float(cfg_scale),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "min_p": float(min_p),
            },
            "_meta": {"title": "TextEncodeAceStepAudio1.5"},
        },
        "4": {
            "class_type": "ConditioningZeroOut",
            "inputs": {"conditioning": ["3", 0]},
            "_meta": {"title": "Negative ZeroOut"},
        },
        "5": {
            "class_type": ACESTEP15_EMPTY_LATENT_NODE,
            "inputs": {"seconds": round(dur, 2), "batch_size": max(1, int(batch_size))},
            "_meta": {"title": "EmptyAceStep1.5LatentAudio"},
        },
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
                "seed": int(seed),
                "steps": steps_i,
                "cfg": float(cfg),
                "sampler_name": str(sampler_name),
                "scheduler": str(scheduler),
                "denoise": 1.0,
            },
            "_meta": {"title": "ACE-Step 1.5 Turbo KSampler"},
        },
        "7": {
            "class_type": "VAEDecodeAudio",
            "inputs": {"samples": ["6", 0], "vae": ["1", 2]},
            "_meta": {"title": "Decode ACE-Step 1.5 Audio"},
        },
        "8": {
            "class_type": "SaveAudioAdvanced",
            "inputs": save_inputs,
            "_meta": {"title": "SaveAudio (ACE-Step 1.5 BGM)"},
        },
    }
    json.dumps(wf, ensure_ascii=False, allow_nan=False)
    return wf


__all__ = [
    "ACESTEP15_DEFAULT_CKPT",
    "ACESTEP15_EMPTY_LATENT_NODE",
    "ACESTEP15_TEXT_ENCODE_NODE",
    "ACESTEP15_VALID_KEYS",
    "ACESTEP15_VALID_TIMESIGNATURES",
    "build_acestep15_bgm_workflow",
]
