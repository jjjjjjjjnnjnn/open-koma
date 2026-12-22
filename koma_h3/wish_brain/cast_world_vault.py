"""Persistent relative-path JSON cast and world anchor vault.

Stores ONLY relative POSIX paths inside open-koma (no absolute user-home paths or PII).
Pre-seeded with clean synthetic CC0-friendly demo anchors (akira_demo, ren_demo, rain_station_demo).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
_ABS_WIN_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _validate_rel_posix_path(raw: str, *, field_name: str) -> str:
    val = str(raw or "").strip().replace("\\", "/")
    if not val:
        return ""
    if val.startswith("/") or _ABS_WIN_RE.match(val):
        raise ValueError(f"Absolute path forbidden in CastWorldVault.{field_name}: {val}")
    parts = PurePosixPath(val).parts
    if ".." in parts:
        raise ValueError(f"Parent traversal forbidden in CastWorldVault.{field_name}: {val}")
    return PurePosixPath(val).as_posix()


@dataclass(frozen=True)
class CastWorldAnchor:
    """Immutable character or world anchor definition using repo-relative paths."""

    anchor_id: str
    kind: str  # "character" | "world"
    display_name_zh: str
    image_anchor: str
    voice_ref_wav: str = ""
    voice_profile: str = ""
    immutable_traits: dict[str, Any] = field(default_factory=dict)
    style_notes: str = ""
    look_id: str = "default"

    def __post_init__(self) -> None:
        if self.kind not in ("character", "world"):
            raise ValueError(f"Unsupported anchor kind '{self.kind}' for {self.anchor_id}")
        object.__setattr__(self, "image_anchor", _validate_rel_posix_path(self.image_anchor, field_name="image_anchor"))
        object.__setattr__(self, "voice_ref_wav", _validate_rel_posix_path(self.voice_ref_wav, field_name="voice_ref_wav"))
        object.__setattr__(self, "look_id", str(self.look_id or "default").strip() or "default")

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "kind": self.kind,
            "display_name_zh": self.display_name_zh,
            "image_anchor": self.image_anchor,
            "voice_ref_wav": self.voice_ref_wav,
            "voice_profile": self.voice_profile,
            "immutable_traits": dict(self.immutable_traits),
            "style_notes": self.style_notes,
            "look_id": self.look_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CastWorldAnchor:
        return cls(
            anchor_id=str(data["anchor_id"]).strip(),
            kind=str(data.get("kind") or "character").strip(),
            display_name_zh=str(data.get("display_name_zh") or data["anchor_id"]).strip(),
            image_anchor=str(data.get("image_anchor") or ""),
            voice_ref_wav=str(data.get("voice_ref_wav") or ""),
            voice_profile=str(data.get("voice_profile") or ""),
            immutable_traits=dict(data.get("immutable_traits") or {}),
            style_notes=str(data.get("style_notes") or ""),
            look_id=str(data.get("look_id") or "default").strip() or "default",
        )


REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = ("front", "three_quarter", "side_profile", "back")
REQUIRED_TURNAROUND_EXPRESSIONS: tuple[str, ...] = ("neutral", "smile", "angry", "surprised", "tense", "soft")
REQUIRED_THUMBNAIL_SCALES: tuple[int, ...] = (1, 2, 3)


@dataclass(frozen=True)
class TurnaroundSheetSpec:
    """Character turnaround & expression sheet spec guarding identity consistency."""

    views: tuple[str, ...] = REQUIRED_TURNAROUND_VIEWS
    expressions: tuple[str, ...] = REQUIRED_TURNAROUND_EXPRESSIONS
    neutral_studio_light: bool = True
    scale_locked_bg: bool = True
    zero_baked_text: bool = True
    thumbnail_scales_checked: tuple[int, ...] = REQUIRED_THUMBNAIL_SCALES

    def to_dict(self) -> dict[str, Any]:
        return {
            "views": list(self.views),
            "expressions": list(self.expressions),
            "neutral_studio_light": bool(self.neutral_studio_light),
            "scale_locked_bg": bool(self.scale_locked_bg),
            "zero_baked_text": bool(self.zero_baked_text),
            "thumbnail_scales_checked": list(self.thumbnail_scales_checked),
        }


def validate_turnaround_sheet(spec: TurnaroundSheetSpec | Mapping[str, Any]) -> dict[str, Any]:
    """Validate turnaround coverage, lighting neutrality, scale lock, and thumbnail legibility."""
    if isinstance(spec, TurnaroundSheetSpec):
        views = tuple(str(v).strip().lower() for v in spec.views if str(v).strip())
        expressions = tuple(str(e).strip().lower() for e in spec.expressions if str(e).strip())
        neutral_light = bool(spec.neutral_studio_light)
        scale_locked = bool(spec.scale_locked_bg)
        zero_text = bool(spec.zero_baked_text)
        scales = tuple(int(s) for s in spec.thumbnail_scales_checked)
    elif isinstance(spec, Mapping):
        views = tuple(str(v).strip().lower() for v in (spec.get("views") or ()) if str(v).strip())
        expressions = tuple(str(e).strip().lower() for e in (spec.get("expressions") or ()) if str(e).strip())
        neutral_light = bool(spec.get("neutral_studio_light", False))
        scale_locked = bool(spec.get("scale_locked_bg", False))
        zero_text = bool(spec.get("zero_baked_text", False))
        scales = tuple(int(s) for s in (spec.get("thumbnail_scales_checked") or ()))
    else:
        raise TypeError(f"Expected TurnaroundSheetSpec or Mapping, got {type(spec).__name__}")

    issues: list[str] = []
    missing_views = [v for v in REQUIRED_TURNAROUND_VIEWS if v not in views]
    if missing_views:
        issues.append(f"missing_views:{','.join(missing_views)}")
    missing_exprs = [e for e in REQUIRED_TURNAROUND_EXPRESSIONS if e not in expressions]
    if missing_exprs:
        issues.append(f"missing_expressions:{','.join(missing_exprs)}")
    if not neutral_light:
        issues.append("neutral_studio_light_required")
    if not scale_locked:
        issues.append("scale_locked_bg_required")
    if not zero_text:
        issues.append("zero_baked_text_required")
    missing_scales = [s for s in REQUIRED_THUMBNAIL_SCALES if s not in scales]
    if missing_scales:
        issues.append(f"missing_thumbnail_scales:{','.join(str(s) for s in missing_scales)}")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
        "missing_views": missing_views,
        "missing_expressions": missing_exprs,
        "expression_count": len(set(expressions)),
        "thumbnail_scales_checked": list(scales),
    }


def default_seed_anchors() -> dict[str, CastWorldAnchor]:
    """Load optional studio_cast_anchors.json overlay, else clean synthetic demo anchors."""
    overlay_path = STUDIO_ROOT / "config" / "studio_cast_anchors.json"
    if overlay_path.is_file():
        payload = json.loads(overlay_path.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        raw_anchors = payload.get("anchors") if isinstance(payload, Mapping) else payload
        if isinstance(raw_anchors, Mapping) and raw_anchors:
            loaded: dict[str, CastWorldAnchor] = {}
            for key, item in raw_anchors.items():
                if isinstance(item, Mapping):
                    rec = dict(item)
                    rec.setdefault("anchor_id", str(key))
                    anc = CastWorldAnchor.from_dict(rec)
                    loaded[anc.anchor_id] = anc
            if loaded:
                return loaded
        elif isinstance(raw_anchors, Sequence) and not isinstance(raw_anchors, (str, bytes)):
            loaded = {}
            for item in raw_anchors:
                if isinstance(item, Mapping):
                    anc = CastWorldAnchor.from_dict(item)
                    loaded[anc.anchor_id] = anc
            if loaded:
                return loaded

    return {
        "akira_demo": CastWorldAnchor(
            anchor_id="akira_demo",
            kind="character",
            display_name_zh="明",
            image_anchor="demo_assets/akira_demo_anchor.png",
            voice_ref_wav="demo_assets/akira_demo_voice.wav",
            voice_profile="akira_calm",
            immutable_traits={
                "mole_count": 1,
                "mole_side": "below_left_lower_eyelid",
                "hair_lock": "asymmetric_front_strand_left_eye",
                "eye_color_hex": "#171B23",
                "collar": "white_shirt_buttoned_to_throat",
                "outfit": "slate_navy_jacket_white_shirt",
                "signature_prop": "clear_vinyl_umbrella_tilted_20_deg",
            },
            style_notes="Clean flat 2D cel lineart, ink-black hair, obsidian eyes (#171B23), zero glossy airbrushing.",
        ),
        "ren_demo": CastWorldAnchor(
            anchor_id="ren_demo",
            kind="character",
            display_name_zh="莲",
            image_anchor="demo_assets/ren_demo_anchor.png",
            voice_ref_wav="demo_assets/ren_demo_voice.wav",
            voice_profile="ren_dry",
            immutable_traits={
                "mole_count": 0,
                "hairclip_side": "left_ear",
                "hairclip_count": 3,
                "hairclip_color": "3 thin silver horizontal rectangular hairpins stacked diagonally above her left ear (viewer's right)",
                "eye_color_hex": "#1B202A",
                "under_eye_shadow": "faint_cool_grey_fatigue",
                "collar": "top_shirt_button_unfastened",
                "outfit": "charcoal_windbreaker_open_collar",
                "signature_prop": "commuter_pass_case_blue_strap",
            },
            style_notes="Crisp slanted tsurime obsidian eyes (#1B202A), dark-ink contour, understated matte cel shading.",
        ),
        "rain_station_demo": CastWorldAnchor(
            anchor_id="rain_station_demo",
            kind="world",
            display_name_zh="雨夜站台",
            image_anchor="demo_assets/rain_station_demo_anchor.png",
            voice_ref_wav="",
            voice_profile="",
            immutable_traits={
                "time_of_day": "dusk_commuter_platform_rain",
                "lighting": "cool_overcast_fluorescent_bounce_warm_doorway_spill",
                "surface_physics": "wet_concrete_reflection_fogged_sliding_glass",
                "border_luma_ceiling": 215.0,
            },
            style_notes="Japanese architectural background art, desaturated slate-cyan with one warm spill accent.",
        ),
    }


class CastWorldVault:
    """In-memory and JSON-persistent registry of character and world visual/audio anchors."""

    def __init__(self, anchors: Mapping[str, CastWorldAnchor] | None = None, *, seed_defaults: bool = True) -> None:
        self._anchors: dict[str, CastWorldAnchor] = default_seed_anchors() if seed_defaults else {}
        if anchors:
            for k, v in anchors.items():
                self._anchors[str(k)] = v

    def __contains__(self, anchor_id: str) -> bool:
        return anchor_id in self._anchors

    def list_ids(self) -> list[str]:
        return sorted(self._anchors.keys())

    def get(self, anchor_id: str) -> CastWorldAnchor | None:
        return self._anchors.get(str(anchor_id).strip())

    def register(self, anchor: CastWorldAnchor) -> None:
        self._anchors[anchor.anchor_id] = anchor

    def resolve_cast(
        self,
        cast_ids: Sequence[str],
        *,
        include_worlds: bool = True,
        fallback_world_id: str | None = None,
    ) -> list[CastWorldAnchor]:
        resolved: list[CastWorldAnchor] = []
        seen: set[str] = set()
        requested_ids: list[str] = []
        for cid in cast_ids:
            key = str(cid).strip()
            if key:
                requested_ids.append(key)
            anc = self._anchors.get(key)
            if anc is not None and anc.anchor_id not in seen:
                resolved.append(anc)
                seen.add(anc.anchor_id)
        if include_worlds and not any(a.kind == "world" for a in resolved):
            target_world: str | None = None
            if fallback_world_id is not None:
                cand = str(fallback_world_id).strip()
                target_world = cand or None
            elif requested_ids and all(rid.endswith("_demo") for rid in requested_ids):
                # Legacy demo compatibility only when every requested anchor is *_demo.
                target_world = "rain_station_demo"
            if target_world is not None:
                world_anc = self._anchors.get(target_world)
                if world_anc is not None and world_anc.kind == "world" and world_anc.anchor_id not in seen:
                    resolved.append(world_anc)
                    seen.add(world_anc.anchor_id)
        return resolved

    def verify_files_exist(self, studio_root: Path | str | None = None) -> dict[str, dict[str, bool]]:
        root = Path(studio_root) if studio_root is not None else STUDIO_ROOT
        status: dict[str, dict[str, bool]] = {}
        for aid, anc in sorted(self._anchors.items()):
            entry: dict[str, bool] = {"image_anchor": bool(anc.image_anchor) and (root / anc.image_anchor).is_file()}
            if anc.voice_ref_wav:
                entry["voice_ref_wav"] = (root / anc.voice_ref_wav).is_file()
            status[aid] = entry
        return status

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "vault_id": "koma_h3_cast_world_vault_v1",
            "anchors": {k: self._anchors[k].to_dict() for k in sorted(self._anchors)},
        }

    def save(self, path: Path | str) -> Path:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        dst.write_text(payload, encoding="utf-8", newline="\n")
        return dst

    @classmethod
    def load(cls, path: Path | str, *, seed_defaults: bool = True) -> CastWorldVault:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        if not isinstance(data, dict) or not isinstance(data.get("anchors"), dict):
            raise ValueError(f"Invalid CastWorldVault JSON structure: {p}")
        anchors = {str(k): CastWorldAnchor.from_dict(v) for k, v in data["anchors"].items()}
        return cls(anchors=anchors, seed_defaults=seed_defaults)
