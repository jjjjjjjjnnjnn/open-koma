# SPDX-License-Identifier: Apache-2.0
"""Decoupled blocking sketches, hero 2x3 expression sheets, prop cards, and graph preflight."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import re
from typing import Any

from koma_h3.v3.design._pixel_common import rgb_to_hsv_np, to_rgb_f32_01
from koma_h3.v3.design.anti_slop_gates import audit_prop_subtraction
from koma_h3.v3.design.composition_and_acting import audit_acting_choreography_and_rhythm
from koma_h3.v3.design.consistency_gates import (
    audit_compound_morph_verbs,
    audit_keyframe_motion_contradiction,
    diff_bible_vs_storyboard,
)
from koma_h3.v3.design.lighting_and_cel import ShotAxisAnchorSpec, audit_shot_pair_axis_and_sun_side
from koma_h3.v3.design.prop_ledger import PropConservationLedger, audit_prop_conservation

__all__ = ["EMOTION_STATES_6", "BlockingSketchSpec", "ExpressionSheet2x3Spec", "PropCardSpec", "allocate_versioned_asset_id", "audit_blocking_sketch", "audit_expression_sheet", "audit_prop_card", "run_graph_design_preflight"]

EMOTION_STATES_6: tuple[str, ...] = ("neutral", "determined", "surprised", "guarded", "soft_smile", "distressed")
_VALID_TIERS = frozenset({"hero", "supporting", "background"})
_NEUTRAL_GRAY_TOKENS = ("neutral", "mid_gray", "mid-gray", "gray", "grey")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_BASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_VERSIONED_RE = re.compile(r"^(?P<base>.+)_v(?P<ver>\d{2,})\Z")


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _clean_rel_uri(val: str, name: str) -> str:
    text = str(val or "").strip().replace("\\", "/")
    if not text or any(ord(c) < 32 for c in text) or text.startswith(("/", "~")) or text.endswith("/") or _DRIVE_RE.match(text) or _SCHEME_RE.match(text):
        raise ValueError(f"{name} must be a clean relative URI, got {val!r}")
    parts = [p for p in text.split("/") if p not in ("", ".")]
    if not parts or ".." in parts:
        raise ValueError(f"{name} must not traverse directories, got {val!r}")
    return "/".join(parts)


def _is_neutral_gray(tone: str) -> bool:
    low = str(tone or "").strip().lower()
    return any(tok in low for tok in ("gray", "grey")) and any(tok in low for tok in _NEUTRAL_GRAY_TOKENS)


def allocate_versioned_asset_id(base_id: str, existing_ids: Sequence[str] = (), *, requested_version: int | None = None) -> str:
    """Allocate a non-overwrite versioned asset ID (`<base>_v01`, `<base>_v02`, ...)."""
    clean = str(base_id or "").strip()
    if not _BASE_ID_RE.match(clean):
        raise ValueError(f"base_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$, got {base_id!r}")
    existing = {str(x).strip() for x in existing_ids if str(x).strip()}
    if requested_version is not None:
        if isinstance(requested_version, bool) or not isinstance(requested_version, int) or requested_version < 1:
            raise ValueError("requested_version must be an int >= 1")
        cand = f"{clean}_v{requested_version:02d}"
        if cand in existing:
            raise ValueError(f"Asset ID collision (overwrite forbidden): {cand}")
        return cand
    used = {int(m.group("ver")) for eid in existing if (m := _VERSIONED_RE.match(eid)) and m.group("base") == clean}
    next_v = (max(used) + 1) if used else 1
    return f"{clean}_v{next_v:02d}"


@dataclass(frozen=True)
class BlockingSketchSpec:
    """Decoupled monochrome layout/staging sketch strictly separated from color scene refs."""
    sketch_id: str; shot_id: str; uri: str; is_monochrome_bw: bool = True; target_scene_ref_uri: str = ""
    has_annotations: bool = False; has_boxes: bool = False; has_arrows: bool = False
    touches_color_scene_ref: bool = False; annotation_labels: tuple[str, ...] = (); version: int = 1
    def __post_init__(self) -> None:
        if not self.sketch_id.strip() or not self.shot_id.strip(): raise ValueError("sketch_id and shot_id must be non-empty")
        object.__setattr__(self, "uri", _clean_rel_uri(self.uri, "BlockingSketchSpec.uri"))
        if self.target_scene_ref_uri: object.__setattr__(self, "target_scene_ref_uri", _clean_rel_uri(self.target_scene_ref_uri, "target_scene_ref_uri"))
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1: raise ValueError("version must be an int >= 1")
    @property
    def versioned_asset_id(self) -> str: return f"{self.sketch_id}_v{self.version:02d}"
    def to_dict(self) -> dict[str, Any]: return {**asdict(self), "versioned_asset_id": self.versioned_asset_id}


def audit_blocking_sketch(
    spec: BlockingSketchSpec,
    *,
    color_scene_ref_uri: str = "",
    sketch_frame_rgb: Any | None = None,
    color_scene_has_overlay: bool = False,
    max_bw_sat_p95: float = 0.08,
) -> dict[str, Any]:
    """Fail-closed audit rejecting sketches whose annotations/boxes/arrows touch color scene refs."""
    defects: list[str] = []
    has_markup = bool(spec.has_annotations or spec.has_boxes or spec.has_arrows or spec.annotation_labels)
    target_uri = _clean_rel_uri(color_scene_ref_uri, "color_scene_ref_uri") if color_scene_ref_uri else spec.target_scene_ref_uri
    if not spec.is_monochrome_bw:
        defects.append("blocking_sketch_not_monochrome")
    if target_uri and target_uri == spec.uri:
        defects.append("blocking_sketch_shares_color_scene_ref")
    if spec.touches_color_scene_ref or (has_markup and (color_scene_has_overlay or (target_uri and target_uri == spec.uri))):
        defects.append("blocking_sketch_overlay_touches_color_scene_ref")
    elif color_scene_has_overlay:
        defects.append("color_scene_ref_contains_blocking_overlay")
    sat_p95: float | None = None
    if sketch_frame_rgb is not None:
        import numpy as np
        rgb = to_rgb_f32_01(sketch_frame_rgb, name="sketch_frame_rgb", min_hw=4)
        _, sat, _ = rgb_to_hsv_np(rgb, hue_scale=360.0)
        sat_p95 = float(np.percentile(sat, 95))
        if sat_p95 > float(max_bw_sat_p95):
            defects.append("blocking_sketch_pixel_saturation_detected")
    return _dump({"passed": not defects, "defects": defects, "sketch_id": spec.sketch_id, "versioned_asset_id": spec.versioned_asset_id, "sat_p95": None if sat_p95 is None else round(sat_p95, 4)})


@dataclass(frozen=True)
class ExpressionSheet2x3Spec:
    """Hero-only tiered turnaround + 6 neutral-gray emotion states with non-overwrite versioning."""
    sheet_id: str; character_id: str; uri: str; tier: str = "hero"; version: int = 1
    background_tone: str = "neutral_mid_gray"; emotions: tuple[str, ...] = EMOTION_STATES_6
    turnaround_views: tuple[str, ...] = ("front", "side", "back"); layout: str = "2x3"; overwrite_existing: bool = False
    def __post_init__(self) -> None:
        if not self.sheet_id.strip() or not self.character_id.strip(): raise ValueError("sheet_id and character_id must be non-empty")
        if self.tier not in _VALID_TIERS: raise ValueError(f"tier must be one of {sorted(_VALID_TIERS)}")
        object.__setattr__(self, "uri", _clean_rel_uri(self.uri, "ExpressionSheet2x3Spec.uri"))
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1: raise ValueError("version must be an int >= 1")
        object.__setattr__(self, "emotions", tuple(str(e).strip().lower() for e in self.emotions if str(e).strip()))
        object.__setattr__(self, "turnaround_views", tuple(str(v).strip().lower() for v in self.turnaround_views if str(v).strip()))
    @property
    def versioned_asset_id(self) -> str: return f"{self.sheet_id}_v{self.version:02d}"
    def to_dict(self) -> dict[str, Any]: return {**asdict(self), "versioned_asset_id": self.versioned_asset_id}


def audit_expression_sheet(spec: ExpressionSheet2x3Spec, *, existing_asset_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Validate hero-only 2x3 neutral-gray emotion sheet rules and non-overwrite asset versioning."""
    defects: list[str] = []
    if spec.overwrite_existing:
        defects.append("asset_overwrite_forbidden")
    if spec.versioned_asset_id in set(existing_asset_ids):
        defects.append("versioned_asset_id_collision")
    if not _is_neutral_gray(spec.background_tone):
        defects.append("expression_sheet_bg_not_neutral_gray")
    if spec.tier == "hero":
        if spec.layout != "2x3":
            defects.append("hero_expression_sheet_requires_2x3_layout")
        if len(set(spec.emotions)) != 6:
            defects.append("hero_expression_sheet_requires_6_unique_emotions")
        if not {"front", "side", "back"} <= set(spec.turnaround_views):
            defects.append("hero_turnaround_missing_canonical_views")
    elif spec.layout == "2x3" or len(spec.emotions) > 3:
        defects.append("expression_sheet_2x3_reserved_for_hero_tier")
    return _dump({"passed": not defects, "defects": defects, "versioned_asset_id": spec.versioned_asset_id, "tier": spec.tier})


@dataclass(frozen=True)
class PropCardSpec:
    """Standalone 16:9 neutral-gray prop card linked to `PropConservationLedger`."""
    card_id: str; prop_id: str; uri: str; aspect_ratio: str = "16:9"; background_tone: str = "neutral_mid_gray"
    version: int = 1; ledger_id: str = ""; exclusive_owner_id: str = ""; overwrite_existing: bool = False
    def __post_init__(self) -> None:
        if not self.card_id.strip() or not self.prop_id.strip(): raise ValueError("card_id and prop_id must be non-empty")
        object.__setattr__(self, "uri", _clean_rel_uri(self.uri, "PropCardSpec.uri"))
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1: raise ValueError("version must be an int >= 1")
    @property
    def versioned_asset_id(self) -> str: return f"{self.card_id}_v{self.version:02d}"
    def to_dict(self) -> dict[str, Any]: return {**asdict(self), "versioned_asset_id": self.versioned_asset_id}


def audit_prop_card(spec: PropCardSpec, *, ledger: PropConservationLedger | None = None, existing_asset_ids: Sequence[str] = ()) -> dict[str, Any]:
    """Validate 16:9 neutral-gray standalone prop card and ledger link."""
    defects: list[str] = []
    if spec.overwrite_existing:
        defects.append("asset_overwrite_forbidden")
    if spec.versioned_asset_id in set(existing_asset_ids):
        defects.append("versioned_asset_id_collision")
    if spec.aspect_ratio != "16:9":
        defects.append("prop_card_requires_16_9_aspect_ratio")
    if not _is_neutral_gray(spec.background_tone):
        defects.append("prop_card_bg_not_neutral_gray")
    if ledger is not None and spec.prop_id not in {e.prop_id for e in ledger.entries}:
        defects.append("prop_card_missing_from_conservation_ledger")
    return _dump({"passed": not defects, "defects": defects, "prop_id": spec.prop_id, "versioned_asset_id": spec.versioned_asset_id})


def _extract_shots(graph: Any) -> tuple[list[dict[str, Any]], float]:
    data = graph.to_dict() if hasattr(graph, "to_dict") else dict(graph if isinstance(graph, Mapping) else {})
    return list(data.get("shots") or ()), float(data.get("fps") or 24.0)


def run_graph_design_preflight(
    graph: Any,
    *,
    blocking_sketches: Sequence[BlockingSketchSpec] = (),
    expression_sheets: Sequence[ExpressionSheet2x3Spec] = (),
    prop_cards: Sequence[PropCardSpec] = (),
    prop_ledger: PropConservationLedger | None = None,
    shot_axis_pairs: Sequence[tuple[ShotAxisAnchorSpec, ShotAxisAnchorSpec]] = (),
    bible_micro_features: Any = None,
    storyboard_micro_features: Any = None,
    existing_asset_ids: Sequence[str] = (),
    strict: bool = False,
) -> dict[str, Any]:
    """Run unified offline design preflight across prompts, sheets, props, axes, and micro-features."""
    shots, fps = _extract_shots(graph)
    prompts = [str(s.get("clean_visual_prompt") or "") for s in shots]
    durations = [max(1, int(s.get("frame_count") or 1) - int(s.get("trim_head_frames") or 0) - int(s.get("trim_tail_frames") or 0)) / fps for s in shots]
    defects: list[str] = []
    warnings: list[str] = []
    checks: dict[str, Any] = {}
    seen_ids = set(existing_asset_ids)

    def _rec(name: str, rep: dict[str, Any], *, warn_only: Sequence[str] = ()) -> None:
        checks[name] = rep
        for d in rep.get("defects", ()):
            bucket = warnings if (not strict and d in warn_only) else defects
            if d not in bucket:
                bucket.append(str(d))

    _rec("prop_subtraction", audit_prop_subtraction(prompts))
    morph = audit_compound_morph_verbs(prompts)
    _rec("compound_morph_verbs", morph)
    _rec("acting_rhythm", audit_acting_choreography_and_rhythm(prompts, durations), warn_only=("shot_duration_rhythm_too_uniform", "consecutive_equal_duration_shots_exceeded"))
    kf_conflicts = [c for s in shots if s.get("keyframe_instant_prompt") and s.get("motion_process_prompt") and not (c := audit_keyframe_motion_contradiction(str(s["keyframe_instant_prompt"]), str(s["motion_process_prompt"])))["passed"]]
    _rec("keyframe_motion", {"passed": not kf_conflicts, "defects": ["keyframe_motion_pose_contradiction"] if kf_conflicts else [], "conflicts": kf_conflicts})
    for sk in blocking_sketches:
        _rec(f"blocking_sketch:{sk.sketch_id}", audit_blocking_sketch(sk))
    for es in expression_sheets:
        _rec(f"expression_sheet:{es.sheet_id}", audit_expression_sheet(es, existing_asset_ids=sorted(seen_ids)))
        seen_ids.add(es.versioned_asset_id)
    for pc in prop_cards:
        _rec(f"prop_card:{pc.card_id}", audit_prop_card(pc, ledger=prop_ledger, existing_asset_ids=sorted(seen_ids)))
        seen_ids.add(pc.versioned_asset_id)
    if prop_ledger is not None:
        _rec("prop_conservation", audit_prop_conservation(prop_ledger))
    hflip_recs: list[dict[str, Any]] = []
    for prev_a, curr_a in shot_axis_pairs:
        ax = audit_shot_pair_axis_and_sun_side(prev_a, curr_a)
        _rec(f"axis_pair:{prev_a.shot_id}->{curr_a.shot_id}", ax)
        if ax["hflip_recommended"]:
            hflip_recs.append({"shot_id": ax["target_hflip_shot_id"], "reason": ax["defects"]})
    if bible_micro_features is not None and storyboard_micro_features is not None:
        _rec("micro_feature_diff", diff_bible_vs_storyboard(bible_micro_features, storyboard_micro_features))
    return _dump({
        "passed": not defects, "defects": defects, "warnings": warnings, "checks": checks,
        "hflip_recommendations": hflip_recs, "two_cut_recommendations": morph.get("two_cut_recommendations", []),
        "checked_shot_count": len(shots), "strict": bool(strict),
    })
