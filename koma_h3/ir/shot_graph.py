# SPDX-License-Identifier: Apache-2.0
"""OTIO-aligned ShotGraph IR dataclasses with 3-way count separation (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import re
from typing import Any

VALID_VOICE_MODES: tuple[str, ...] = ("on_screen", "O.S.")
VALID_TRACK_KINDS: tuple[str, ...] = ("Video", "Audio", "Metadata")
FLAT_2D_BANNED_CAMERA_MOVES: frozenset[str] = frozenset({
    "orbit", "360_orbit", "orbit_arc_shot", "dolly_zoom_vertigo", "bullet_time", "fpv_drone", "fpv_drone_shot",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_KOMA_UCHI = frozenset({"on-1s", "on-2s", "on-3s", "tome"})


def _finite(val: float, name: str) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fv


def _nonempty(val: Any, name: str) -> str:
    s = str(val or "").strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


def _norm_move_key(move: str) -> str:
    return str(move or "").strip().lower().replace("-", "_").replace(" ", "_")


@dataclass(frozen=True)
class RationalTime:
    """OTIO-aligned exact rational timestamp (`value / rate` seconds)."""

    value: float
    rate: float = 24.0

    def __post_init__(self) -> None:
        v, r = _finite(self.value, "RationalTime.value"), _finite(self.rate, "RationalTime.rate")
        if r <= 0.0:
            raise ValueError(f"RationalTime.rate must be > 0, got {r}")
        object.__setattr__(self, "value", v)
        object.__setattr__(self, "rate", r)

    def to_seconds(self) -> float:
        return float(Fraction(str(self.value)) / Fraction(str(self.rate)))

    def to_dict(self) -> dict[str, Any]:
        return {"OTIO_SCHEMA": "RationalTime.1", "value": self.value, "rate": self.rate}


@dataclass(frozen=True)
class TimeRange:
    """OTIO-aligned half-open interval `[start_time, start_time + duration)`."""

    start_time: RationalTime
    duration: RationalTime

    def __post_init__(self) -> None:
        if self.duration.value < 0.0:
            raise ValueError(f"TimeRange.duration must be >= 0, got {self.duration.value}")

    def end_seconds(self) -> float:
        return self.start_time.to_seconds() + self.duration.to_seconds()

    def to_dict(self) -> dict[str, Any]:
        return {"OTIO_SCHEMA": "TimeRange.1", "start_time": self.start_time.to_dict(), "duration": self.duration.to_dict()}


@dataclass(frozen=True)
class AssetRef:
    """Immutable content-hashed media/reference asset pointer (never raw bytes)."""

    asset_id: str
    uri: str
    sha256: str
    media_type: str = "image"
    license_spdx: str = "Apache-2.0"

    def __post_init__(self) -> None:
        aid, uri = _nonempty(self.asset_id, "AssetRef.asset_id"), _nonempty(self.uri, "AssetRef.uri")
        digest = str(self.sha256 or "").strip().lower()
        if not _SHA256_RE.match(digest):
            raise ValueError(f"AssetRef.sha256 must be 64 lowercase hex chars, got {self.sha256!r}")
        object.__setattr__(self, "asset_id", aid)
        object.__setattr__(self, "uri", uri)
        object.__setattr__(self, "sha256", digest)
        object.__setattr__(self, "media_type", _nonempty(self.media_type, "AssetRef.media_type").lower())
        object.__setattr__(self, "license_spdx", _nonempty(self.license_spdx, "AssetRef.license_spdx"))

    @classmethod
    def from_payload(cls, asset_id: str, uri: str, raw_bytes: bytes | None = None, *, media_type: str = "image", license_spdx: str = "Apache-2.0") -> AssetRef:
        seed = raw_bytes if raw_bytes is not None else f"{asset_id}:{uri}".encode("utf-8")
        return cls(asset_id=asset_id, uri=uri, sha256=hashlib.sha256(seed).hexdigest(), media_type=media_type, license_spdx=license_spdx)

    def to_dict(self) -> dict[str, Any]:
        return {"asset_id": self.asset_id, "uri": self.uri, "sha256": self.sha256, "media_type": self.media_type, "license_spdx": self.license_spdx}


@dataclass(frozen=True)
class SetupPayoffEdge:
    """Directed multi-prop setup->payoff narrative causality edge."""

    edge_id: str
    prop_id: str
    setup_clip_id: str
    payoff_clip_id: str
    setup_note: str = ""
    payoff_note: str = ""

    def __post_init__(self) -> None:
        for nm in ("edge_id", "prop_id", "setup_clip_id", "payoff_clip_id"):
            object.__setattr__(self, nm, _nonempty(getattr(self, nm), f"SetupPayoffEdge.{nm}"))

    def to_dict(self) -> dict[str, Any]:
        return {"edge_id": self.edge_id, "prop_id": self.prop_id, "setup_clip_id": self.setup_clip_id, "payoff_clip_id": self.payoff_clip_id, "setup_note": str(self.setup_note or ""), "payoff_note": str(self.payoff_note or "")}


@dataclass(frozen=True)
class CameraOpticsRig:
    """Single canonical camera optics + movement rig (enforces flat-2D cel safety)."""

    focal_length_mm: float = 40.0
    sensor_width_mm: float = 36.0
    subject_distance_m: float = 1.8
    framing: str = "MCU"
    camera_movement: str = "static"
    perspective_behavior: str = "stable_locked"
    aperture_f_stop: float = 2.0
    is_flat_2d_style: bool = False

    def __post_init__(self) -> None:
        for nm in ("focal_length_mm", "sensor_width_mm", "subject_distance_m", "aperture_f_stop"):
            if _finite(getattr(self, nm), nm) <= 0.0:
                raise ValueError(f"CameraOpticsRig.{nm} must be > 0")
        move = _norm_move_key(self.camera_movement) or "static"
        if self.is_flat_2d_style and move in FLAT_2D_BANNED_CAMERA_MOVES:
            raise ValueError(f"Camera move {move!r} is banned when is_flat_2d_style=True")
        object.__setattr__(self, "camera_movement", move)
        object.__setattr__(self, "framing", _nonempty(self.framing, "CameraOpticsRig.framing"))
        object.__setattr__(self, "perspective_behavior", _nonempty(self.perspective_behavior, "CameraOpticsRig.perspective_behavior"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "focal_length_mm": self.focal_length_mm, "sensor_width_mm": self.sensor_width_mm,
            "subject_distance_m": self.subject_distance_m, "framing": self.framing,
            "camera_movement": self.camera_movement, "perspective_behavior": self.perspective_behavior,
            "aperture_f_stop": self.aperture_f_stop, "is_flat_2d_style": bool(self.is_flat_2d_style),
        }


@dataclass(frozen=True)
class Clip:
    """OTIO-aligned editable shot clip with explicit `voice_mode` (`on_screen` | `O.S.`)."""

    clip_id: str
    name: str
    source_range: TimeRange
    camera_rig: CameraOpticsRig
    voice_mode: str = "on_screen"
    speaker_id: str = ""
    dialogue_text: str = ""
    emotion: str = "calm"
    koma_uchi: str = "on-2s"
    asset_ids: tuple[str, ...] = ()
    keyframe_id: str = ""
    generation_unit_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "clip_id", _nonempty(self.clip_id, "Clip.clip_id"))
        object.__setattr__(self, "name", _nonempty(self.name, "Clip.name"))
        if self.voice_mode not in VALID_VOICE_MODES:
            raise ValueError(f"Clip.voice_mode must be one of {VALID_VOICE_MODES}, got {self.voice_mode!r}")
        ku = str(self.koma_uchi or "on-2s").strip().lower()
        if ku not in _VALID_KOMA_UCHI:
            raise ValueError(f"Clip.koma_uchi must be one of {sorted(_VALID_KOMA_UCHI)}, got {self.koma_uchi!r}")
        object.__setattr__(self, "koma_uchi", ku)
        object.__setattr__(self, "asset_ids", tuple(str(a) for a in self.asset_ids))
        object.__setattr__(self, "metadata", json.loads(json.dumps(dict(self.metadata), allow_nan=False)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "OTIO_SCHEMA": "Clip.2", "clip_id": self.clip_id, "name": self.name,
            "source_range": self.source_range.to_dict(), "camera_rig": self.camera_rig.to_dict(),
            "voice_mode": self.voice_mode, "speaker_id": self.speaker_id, "dialogue_text": self.dialogue_text,
            "emotion": self.emotion, "koma_uchi": self.koma_uchi, "asset_ids": list(self.asset_ids),
            "keyframe_id": self.keyframe_id, "generation_unit_id": self.generation_unit_id, "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class Gap:
    """OTIO-aligned explicit stillness / Ma gap interval."""

    gap_id: str
    name: str
    source_range: TimeRange
    reason: str = "ma_hold"

    def to_dict(self) -> dict[str, Any]:
        return {"OTIO_SCHEMA": "Gap.1", "gap_id": self.gap_id, "name": self.name, "source_range": self.source_range.to_dict(), "reason": self.reason}


@dataclass(frozen=True)
class Transition:
    """OTIO-aligned transition between neighboring clips."""

    transition_id: str
    name: str
    transition_type: str
    in_offset: RationalTime
    out_offset: RationalTime

    def to_dict(self) -> dict[str, Any]:
        return {"OTIO_SCHEMA": "Transition.1", "transition_id": self.transition_id, "name": self.name, "transition_type": self.transition_type, "in_offset": self.in_offset.to_dict(), "out_offset": self.out_offset.to_dict()}


@dataclass(frozen=True)
class Track:
    """OTIO-aligned ordered sequence track containing Clips, Gaps, and Transitions."""

    track_id: str
    name: str
    kind: str
    children: tuple[Clip | Gap | Transition, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in VALID_TRACK_KINDS:
            raise ValueError(f"Track.kind must be one of {VALID_TRACK_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "children", tuple(self.children))

    def to_dict(self) -> dict[str, Any]:
        return {"OTIO_SCHEMA": "Track.1", "track_id": self.track_id, "name": self.name, "kind": self.kind, "children": [c.to_dict() for c in self.children]}


@dataclass(frozen=True)
class ShotGraph:
    """Root OTIO-aligned timeline IR enforcing 3-way count separation."""

    graph_id: str
    title: str
    fps: float
    tracks: tuple[Track, ...]
    assets: tuple[AssetRef, ...] = ()
    setup_payoffs: tuple[SetupPayoffEdge, ...] = ()
    keyframe_ids: tuple[str, ...] = ()
    edit_cut_ids: tuple[str, ...] = ()
    generation_unit_ids: tuple[str, ...] = ()
    is_flat_2d_style: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "graph_id", _nonempty(self.graph_id, "ShotGraph.graph_id"))
        object.__setattr__(self, "title", _nonempty(self.title, "ShotGraph.title"))
        fps_v = _finite(self.fps, "ShotGraph.fps")
        if fps_v <= 0.0:
            raise ValueError(f"ShotGraph.fps must be > 0, got {fps_v}")
        object.__setattr__(self, "fps", fps_v)
        object.__setattr__(self, "keyframe_ids", tuple(dict.fromkeys(self.keyframe_ids)))
        object.__setattr__(self, "edit_cut_ids", tuple(dict.fromkeys(self.edit_cut_ids)))
        object.__setattr__(self, "generation_unit_ids", tuple(dict.fromkeys(self.generation_unit_ids)))

    @property
    def keyframe_count(self) -> int:
        return len(self.keyframe_ids)

    @property
    def edit_cut_count(self) -> int:
        return len(self.edit_cut_ids)

    @property
    def generation_unit_count(self) -> int:
        return len(self.generation_unit_ids)

    def three_way_counts(self) -> dict[str, int]:
        return {"keyframe_count": self.keyframe_count, "edit_cut_count": self.edit_cut_count, "generation_unit_count": self.generation_unit_count}

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "OTIO_SCHEMA": "Timeline.1", "schema_version": "2.0", "graph_id": self.graph_id,
            "title": self.title, "fps": self.fps, "is_flat_2d_style": bool(self.is_flat_2d_style),
            "counts": self.three_way_counts(), "keyframe_ids": list(self.keyframe_ids),
            "edit_cut_ids": list(self.edit_cut_ids), "generation_unit_ids": list(self.generation_unit_ids),
            "assets": [a.to_dict() for a in self.assets], "setup_payoffs": [e.to_dict() for e in self.setup_payoffs],
            "tracks": [t.to_dict() for t in self.tracks],
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload
