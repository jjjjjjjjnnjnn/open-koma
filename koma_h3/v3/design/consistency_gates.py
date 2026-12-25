# SPDX-License-Identifier: Apache-2.0
"""Cross-doc micro-feature invariants, keyframe anchor binding, morph-cut splitter, and static-BG gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import re
from typing import Any

__all__ = [
    "COMPOUND_MORPH_PATTERNS",
    "MicroFeatureSpec",
    "diff_bible_vs_storyboard",
    "audit_keyframe_anchor_binding",
    "audit_compound_morph_verbs",
    "audit_keyframe_motion_contradiction",
    "audit_static_bg_pixel_ratio",
]

COMPOUND_MORPH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:transforms?|morphs?|shapes?shifts?|mutates?|turns?|shrinks?|grows?|melts?)\s+(?:from\s+\w+\s+)?into\b", re.IGNORECASE),
    re.compile(r"\bbecomes?\s+(?:a|an|the)?\s*\w+[^.!?;\n]{0,40}\b(?:and\s+then|then|while)\b", re.IGNORECASE),
    re.compile(r"(?:变形为|变身成|幻化为|缩小成|放大成|转变成|变成.{1,16}(?:并|然后|接着))"),
)

_CHAIN_CONNECTOR_RE = re.compile(r"\b(?:and\s+then|then|afterwards|subsequently|while\s+also)\b|(?:然后|接着|随即|随后)", re.IGNORECASE)

_POSE_MOTION_CONFLICTS: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    ("eyes_closed_vs_wide_blink", re.compile(r"\b(?:eyes?\s+(?:are\s+)?closed|shut\s+eyes?)\b|闭眼|闭着眼|双眼紧闭", re.IGNORECASE),
     re.compile(r"\b(?:blinks?\s+rapidly|glares?\s+sharply|opens?\s+eyes?\s+wide|stares?\s+wide[- ]eyed)\b|瞪大双眼|猛地睁眼|眨眼盯着", re.IGNORECASE)),
    ("seated_vs_running_away", re.compile(r"\b(?:already\s+seated|sitting\s+(?:down|still|on)|seated\s+at)\b|坐着|坐在|端坐", re.IGNORECASE),
     re.compile(r"\b(?:already\s+running|sprinting\s+across|walks?\s+briskly\s+away|runs?\s+through)\b|狂奔|飞奔|大步走过|快步离开", re.IGNORECASE)),
    ("lying_vs_striding", re.compile(r"\b(?:lying\s+(?:down|flat|in\s+bed))\b|躺着|平躺|躺在床", re.IGNORECASE),
     re.compile(r"\b(?:strides?\s+across|runs?\s+through|sprints?\s+down)\b|大步走过|奔跑|冲出", re.IGNORECASE)),
    ("back_turned_vs_direct_eye_contact", re.compile(r"\b(?:back\s+turned|facing\s+away|from\s+behind)\b|背对|背影|背面", re.IGNORECASE),
     re.compile(r"\b(?:direct\s+eye\s+contact|smiles?\s+directly\s+at\s+(?:the\s+)?camera|front[- ]facing\s+grin)\b|直视镜头|正脸微笑|面对镜头笑", re.IGNORECASE)),
    ("empty_hand_vs_drops_object", re.compile(r"\b(?:empty\s+hands?|empty[- ]handed|hands?\s+are\s+empty)\b|空手|双手空空", re.IGNORECASE),
     re.compile(r"\b(?:drops?\s+the|sets?\s+down\s+the|releases?\s+the|throws?\s+the|puts?\s+down\s+the)\b|放下手里|松手扔下|丢掉手中", re.IGNORECASE)),
    ("already_open_vs_opens", re.compile(r"\b(?:already\s+open|wide\s+open\s+door)\b|已经打开|门敞开着", re.IGNORECASE),
     re.compile(r"\b(?:opens?\s+the\s+door|starts?\s+opening|pushes?\s+open)\b|推开门|开始打开门", re.IGNORECASE)),
    ("already_closed_vs_closes", re.compile(r"\b(?:already\s+closed|tightly\s+shut\s+door)\b|已经关闭|门紧闭着", re.IGNORECASE),
     re.compile(r"\b(?:closes?\s+the\s+door|shuts?\s+the\s+door|slams?\s+shut)\b|关上门|合上门", re.IGNORECASE)),
    ("already_holding_vs_picks_up", re.compile(r"\b(?:already\s+holding|gripping\s+tightly\s+from\s+start)\b|已经拿着|手中一直握着", re.IGNORECASE),
     re.compile(r"\b(?:picks?\s+up\s+(?:the|a)|grabs?\s+it\s+off\s+the)\b|从桌上拿起|俯身捡起", re.IGNORECASE)),
)

_MICRO_FEATURE_FIELDS = (
    "forehead_mark_geometry",
    "tail_tip_color",
    "ear_tip_color",
    "posture_mode",
    "hairpin_count",
    "hairpin_shape",
)


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, allow_nan=False)
    return payload


def _norm_val(v: Any) -> Any:
    return v.strip().lower() if isinstance(v, str) else v


@dataclass(frozen=True)
class MicroFeatureSpec:
    """Typed invariant lock for tiny identity-defining character features."""

    character_id: str
    forehead_mark_geometry: str = ""
    tail_tip_color: str = ""
    ear_tip_color: str = ""
    posture_mode: str = ""
    hairpin_count: int | None = None
    hairpin_shape: str = ""

    def __post_init__(self) -> None:
        if not self.character_id.strip():
            raise ValueError("character_id must be non-empty")
        if self.hairpin_count is not None:
            if isinstance(self.hairpin_count, bool) or not isinstance(self.hairpin_count, int) or self.hairpin_count < 0:
                raise ValueError("hairpin_count must be an int >= 0 or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MicroFeatureSpec:
        if not isinstance(data, Mapping):
            raise ValueError("MicroFeatureSpec payload must be a mapping")
        hc = data.get("hairpin_count")
        return cls(
            character_id=str(data["character_id"]),
            forehead_mark_geometry=str(data.get("forehead_mark_geometry", "")),
            tail_tip_color=str(data.get("tail_tip_color", "")),
            ear_tip_color=str(data.get("ear_tip_color", "")),
            posture_mode=str(data.get("posture_mode", "")),
            hairpin_count=None if hc is None else int(hc),
            hairpin_shape=str(data.get("hairpin_shape", "")),
        )


def diff_bible_vs_storyboard(
    bible_specs: Sequence[MicroFeatureSpec] | Mapping[str, MicroFeatureSpec],
    storyboard_entries: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Detect contradictions between locked bible MicroFeatureSpec and storyboard declarations."""
    bible: dict[str, MicroFeatureSpec] = (
        {str(k): v for k, v in bible_specs.items()}
        if isinstance(bible_specs, Mapping)
        else {s.character_id: s for s in bible_specs}
    )
    rows: list[tuple[str, Mapping[str, Any]]] = (
        [(str(k), v) for k, v in storyboard_entries.items()]
        if isinstance(storyboard_entries, Mapping)
        else [(str(e.get("shot_id", f"shot_{i}")), e) for i, e in enumerate(storyboard_entries)]
    )
    contradictions: list[dict[str, Any]] = []
    for shot_id, entry in rows:
        if not isinstance(entry, Mapping):
            contradictions.append({"shot_id": shot_id, "character_id": "", "field": "entry", "bible_value": "mapping", "storyboard_value": type(entry).__name__})
            continue
        cid = str(entry.get("character_id", ""))
        if cid not in bible:
            continue
        locked = bible[cid]
        for field_name in _MICRO_FEATURE_FIELDS:
            bval = getattr(locked, field_name)
            if bval in ("", None) or field_name not in entry or entry[field_name] in ("", None):
                continue
            sval = entry[field_name]
            if _norm_val(bval) != _norm_val(sval):
                contradictions.append({"shot_id": shot_id, "character_id": cid, "field": field_name, "bible_value": bval, "storyboard_value": sval})
    defects = ["micro_feature_invariant_drift"] if contradictions else []
    return _dump({"passed": not defects, "defects": defects, "contradictions": contradictions})


def audit_keyframe_anchor_binding(shot_keyframes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Fail-closed check rejecting pure-T2I keyframes lacking character/environment master anchors."""
    if isinstance(shot_keyframes, (str, bytes)) or not isinstance(shot_keyframes, Sequence) or not shot_keyframes:
        return _dump({"passed": False, "defects": ["invalid_keyframe_binding_entry"], "violations": [{"reason": "empty_or_invalid_sequence"}]})
    defects: list[str] = []
    violations: list[dict[str, Any]] = []

    def _add(code: str, info: dict[str, Any]) -> None:
        if code not in defects:
            defects.append(code)
        violations.append({"code": code, **info})

    for idx, entry in enumerate(shot_keyframes):
        if not isinstance(entry, Mapping):
            _add("invalid_keyframe_binding_entry", {"shot_index": idx})
            continue
        sid = str(entry.get("shot_id", f"shot_{idx}"))
        mode = str(entry.get("generation_mode", "")).strip().lower()
        char_a = str(entry.get("character_master_anchor") or "").strip()
        env_a = str(entry.get("env_master_anchor") or "").strip()
        if mode in ("pure_t2i", "t2i", "text_to_image") or entry.get("t2i_only") is True:
            _add("pure_t2i_keyframe_missing_master_anchor", {"shot_id": sid, "generation_mode": mode or "t2i_only"})
        if not char_a:
            _add("missing_character_master_anchor", {"shot_id": sid})
        if not env_a:
            _add("missing_env_master_anchor", {"shot_id": sid})
    return _dump({"passed": not defects, "defects": defects, "violations": violations, "checked_count": len(shot_keyframes)})


def audit_compound_morph_verbs(shot_prompts: Sequence[str], *, max_sequential_actions: int = 2) -> dict[str, Any]:
    """Flag compound single-shot morph verbs and emit Action-Before CU + Action-Result MS 2-cut splits."""
    splits: list[dict[str, Any]] = []
    for idx, text in enumerate(shot_prompts):
        raw = str(text or "")
        matched = next((m.group(0).strip() for pat in COMPOUND_MORPH_PATTERNS if (m := pat.search(raw))), None)
        chain_hits = len(_CHAIN_CONNECTOR_RE.findall(raw))
        if matched or chain_hits >= max_sequential_actions:
            splits.append({
                "shot_index": idx,
                "matched": matched or f"{chain_hits}_sequential_connectors",
                "recommended_cuts": [
                    {"cut": 1, "scale": "CU", "role": "action_before_cu"},
                    {"cut": 2, "scale": "MS", "role": "action_result_ms"},
                ],
            })
    defects = ["compound_morph_single_shot_chain"] if splits else []
    return _dump({"passed": not defects, "defects": defects, "two_cut_recommendations": splits})


def audit_keyframe_motion_contradiction(keyframe_prompt: str, motion_prompt: str) -> dict[str, Any]:
    """Flag pose/state contradictions between a shot's keyframe prompt and its motion prompt."""
    kf, mot = str(keyframe_prompt or ""), str(motion_prompt or "")
    conflicts: list[dict[str, str]] = []
    for rule_id, kf_pat, mot_pat in _POSE_MOTION_CONFLICTS:
        mk, mm = kf_pat.search(kf), mot_pat.search(mot)
        if mk and mm:
            conflicts.append({"rule": rule_id, "keyframe_phrase": mk.group(0), "motion_phrase": mm.group(0)})
    defects = ["keyframe_motion_pose_contradiction"] if conflicts else []
    return _dump({"passed": not defects, "defects": defects, "conflicts": conflicts})


def audit_static_bg_pixel_ratio(
    frames: Any,
    *,
    diff_thresh_255: float = 1.0,
    min_static_ratio: float = 0.0,
    max_static_ratio: float = 0.92,
    intentional_ma_tome: bool = False,
    halftone_card: bool = False,
) -> dict[str, Any]:
    """Measure consecutive static-pixel ratio, exempting intentional ma/tome and halftone cards."""
    import numpy as np

    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[0] < 2 or arr.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Expected [T>=2,H,W,C] frames, got {tuple(arr.shape)}")
    f = arr[..., :3].astype(np.float32) if arr.shape[-1] >= 3 else arr.astype(np.float32)
    if not np.issubdtype(arr.dtype, np.integer) and float(np.max(f)) <= 1.5:
        f = f * 255.0
    gray = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]) if f.shape[-1] == 3 else f[..., 0]
    static_ratio = float(np.mean(np.abs(gray[1:] - gray[:-1]) < float(diff_thresh_255)))
    exempt_reason = "intentional_ma_tome" if intentional_ma_tome else ("halftone_card" if halftone_card else None)
    defects: list[str] = []
    if exempt_reason is None:
        if static_ratio > max_static_ratio:
            defects.append("excessive_static_bg_live2d_hold")
        if min_static_ratio > 0.0 and static_ratio < min_static_ratio:
            defects.append("static_bg_ratio_below_floor")
    return _dump({
        "passed": not defects,
        "defects": defects,
        "static_pixel_ratio": round(static_ratio, 5),
        "exempted": exempt_reason is not None,
        "exempt_reason": exempt_reason,
    })
