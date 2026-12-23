# SPDX-License-Identifier: Apache-2.0
"""Synthetic voice bible and continuous scene acoustic blueprint contracts (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import re
from typing import Any

from koma_h3.contracts_types.temporal_optics import require_finite

FORBIDDEN_BIOMETRIC_ANCHOR_TAGS: frozenset[str] = frozenset({
    "personal",
    "biometric",
    "cloned_real_person",
    "human_unconsented",
    "private_voice",
    "unauthorized",
})

_CLONE_CELEBRITY_RE = re.compile(
    r"\b(?:cloned?|celebrity|impersonat\w*|real[_\s-]?person|real[_\s-]?human|deepfake)\b"
    r"|克隆|模仿.*声音|真人声纹|盗用声纹",
    re.IGNORECASE,
)

_VOICE_PROMPT_FORBIDDEN_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:k?hz|db)\b"
    r"|\d+(?:\.\d+)?\s*赫兹"
    r"|\b(?:f0|formant|spectral|centroid)\b"
    r"|共振峰|基频|频谱"
    r"|\b(?:not|no|never|without|avoid|don't|do\s+not|cannot|can't|zero|forbidden|banned|ban)\b"
    r"|不要|不能|没有|禁止|避免|毫无|切忌|绝不|播音腔",
    re.IGNORECASE,
)


def _check_no_biometric_tokens(text: str, field_name: str) -> None:
    low = text.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            raise ValueError(f"Biometric or unconsented voice tag {tag!r} forbidden in {field_name}: {text!r}")
    m = _CLONE_CELEBRITY_RE.search(text)
    if m is not None:
        raise ValueError(f"Biometric/clone/celebrity token {m.group(0)!r} forbidden in {field_name}: {text!r}")


@dataclass(frozen=True)
class CharacterVoiceBible:
    """100% synthetic Design-Then-Lock character voice specification (pure stdlib)."""

    speaker_id: str
    role_archetype: str
    age_years: int
    gender_register: str
    timbre_texture: str
    cadence_habit: str
    acoustic_space: str
    anchor_design_prompt: str
    expected_f0_band_hz: tuple[float, float] = (110.0, 185.0)
    synthetic_only: bool = True
    anchor_kind: str = "self_designed_synthetic_qwen3_vd"
    line_directions: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for fname in (
            "speaker_id", "role_archetype", "gender_register", "timbre_texture",
            "cadence_habit", "acoustic_space", "anchor_design_prompt", "anchor_kind",
        ):
            val = str(getattr(self, fname) or "").strip()
            if not val:
                raise ValueError(f"CharacterVoiceBible.{fname} must be non-empty")
            object.__setattr__(self, fname, val)
        if isinstance(self.age_years, bool) or not (1 <= int(self.age_years) <= 120):
            raise ValueError(f"CharacterVoiceBible.age_years must be an int in [1, 120], got {self.age_years!r}")
        object.__setattr__(self, "age_years", int(self.age_years))
        if self.synthetic_only is not True:
            raise ValueError("CharacterVoiceBible.synthetic_only must be True (zero human voice cloning)")
        _check_no_biometric_tokens(self.anchor_kind, "CharacterVoiceBible.anchor_kind")
        _check_no_biometric_tokens(self.speaker_id, "CharacterVoiceBible.speaker_id")
        _check_no_biometric_tokens(self.anchor_design_prompt, "CharacterVoiceBible.anchor_design_prompt")
        bad_match = _VOICE_PROMPT_FORBIDDEN_RE.search(self.anchor_design_prompt)
        if bad_match is not None:
            raise ValueError(
                f"CharacterVoiceBible.anchor_design_prompt must use positive natural phrasing without "
                f"Hz literals, acoustic jargon, or negations; found {bad_match.group(0)!r}"
            )
        if not isinstance(self.expected_f0_band_hz, (tuple, list)) or len(self.expected_f0_band_hz) != 2:
            raise ValueError("expected_f0_band_hz must be a 2-tuple (lo_hz, hi_hz)")
        f_lo = require_finite(self.expected_f0_band_hz[0], "expected_f0_band_hz[0]")
        f_hi = require_finite(self.expected_f0_band_hz[1], "expected_f0_band_hz[1]")
        if not (40.0 <= f_lo < f_hi <= 600.0):
            raise ValueError(f"expected_f0_band_hz must satisfy 40.0 <= lo < hi <= 600.0, got {(f_lo, f_hi)!r}")
        object.__setattr__(self, "expected_f0_band_hz", (f_lo, f_hi))
        norm_dirs: list[dict[str, Any]] = []
        for entry in self.line_directions:
            if not isinstance(entry, Mapping):
                raise ValueError(f"line_directions entries must be mappings, got {type(entry).__name__}")
            norm_dirs.append(json.loads(json.dumps(dict(entry), allow_nan=False)))
        object.__setattr__(self, "line_directions", tuple(norm_dirs))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "speaker_id": self.speaker_id, "role_archetype": self.role_archetype,
            "age_years": self.age_years, "gender_register": self.gender_register,
            "timbre_texture": self.timbre_texture, "cadence_habit": self.cadence_habit,
            "acoustic_space": self.acoustic_space, "anchor_design_prompt": self.anchor_design_prompt,
            "expected_f0_band_hz": [round(self.expected_f0_band_hz[0], 2), round(self.expected_f0_band_hz[1], 2)],
            "synthetic_only": self.synthetic_only, "anchor_kind": self.anchor_kind,
            "line_directions": [json.loads(json.dumps(d, allow_nan=False)) for d in self.line_directions],
        }
        json.dumps(payload, allow_nan=False)
        return payload


@dataclass(frozen=True)
class SceneAudioBlueprint:
    """Continuous scene acoustics, music bed, discrete foley, and Ma pocket blueprint."""

    scene_summary: str
    acoustic_space_kind: str
    room_t60_s: float
    wet_mix: float
    brightness_db: float
    stereo_pan: float
    bgm_mood: str
    bgm_bpm: float
    bgm_key: str
    bgm_instruments: tuple[str, ...] = ()
    foley_cues: tuple[dict[str, Any], ...] = ()
    ma_pockets: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        for fname in ("scene_summary", "acoustic_space_kind", "bgm_mood", "bgm_key"):
            val = str(getattr(self, fname) or "").strip()
            if not val:
                raise ValueError(f"SceneAudioBlueprint.{fname} must be non-empty")
            object.__setattr__(self, fname, val)
        t60 = require_finite(self.room_t60_s, "room_t60_s")
        wet = require_finite(self.wet_mix, "wet_mix")
        bright = require_finite(self.brightness_db, "brightness_db")
        pan = require_finite(self.stereo_pan, "stereo_pan")
        bpm = require_finite(self.bgm_bpm, "bgm_bpm")
        if not (0.05 <= t60 <= 2.5) or not (0.0 <= wet <= 0.45) or not (-18.0 <= bright <= 12.0) or not (-1.0 <= pan <= 1.0) or bpm <= 0.0:
            raise ValueError("Invalid SceneAudioBlueprint acoustic parameter bounds")
        object.__setattr__(self, "room_t60_s", t60)
        object.__setattr__(self, "wet_mix", wet)
        object.__setattr__(self, "brightness_db", bright)
        object.__setattr__(self, "stereo_pan", pan)
        object.__setattr__(self, "bgm_bpm", bpm)
        object.__setattr__(self, "bgm_instruments", tuple(str(i).strip() for i in self.bgm_instruments if str(i).strip()))
        for attr in ("foley_cues", "ma_pockets"):
            raw = getattr(self, attr)
            norm = []
            for item in raw:
                if not isinstance(item, Mapping):
                    raise ValueError(f"{attr} entries must be mappings, got {type(item).__name__}")
                norm.append(json.loads(json.dumps(dict(item), allow_nan=False)))
            object.__setattr__(self, attr, tuple(norm))

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "scene_summary": self.scene_summary, "acoustic_space_kind": self.acoustic_space_kind,
            "room_t60_s": round(self.room_t60_s, 4), "wet_mix": round(self.wet_mix, 4),
            "brightness_db": round(self.brightness_db, 3), "stereo_pan": round(self.stereo_pan, 4),
            "bgm_mood": self.bgm_mood, "bgm_bpm": round(self.bgm_bpm, 2), "bgm_key": self.bgm_key,
            "bgm_instruments": list(self.bgm_instruments),
            "foley_cues": [json.loads(json.dumps(c, allow_nan=False)) for c in self.foley_cues],
            "ma_pockets": [json.loads(json.dumps(p, allow_nan=False)) for p in self.ma_pockets],
        }
        json.dumps(payload, allow_nan=False)
        return payload
