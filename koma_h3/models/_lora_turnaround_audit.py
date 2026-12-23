"""Character turnaround sheet set auditor (pure stdlib, Apache-2.0)."""

from __future__ import annotations

from typing import Any

REQUIRED_TURNAROUND_VIEWS: tuple[str, ...] = (
    "front",
    "three_quarter",
    "side_profile",
    "back",
)
_VIEW_ALIASES: dict[str, str] = {
    "front": "front",
    "frontal": "front",
    "three_quarter": "three_quarter",
    "three-quarter": "three_quarter",
    "3/4": "three_quarter",
    "3q": "three_quarter",
    "side_profile": "side_profile",
    "side": "side_profile",
    "profile": "side_profile",
    "back": "back",
    "rear": "back",
}
_NON_NEUTRAL_LIGHT_TOKENS: tuple[str, ...] = (
    "neon",
    "dramatic",
    "chiaroscuro",
    "harsh",
    "backlit",
    "colored_gel",
    "strobe",
    "sunset_rim",
    "colored",
)


def audit_turnaround_sheet_set(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    min_expressions: int = 2,
) -> dict[str, Any]:
    """Audit character turnaround sheet records for views, expressions, light, and 1x/2x/3x thumbnails."""
    present_views: set[str] = set()
    expressions: set[str] = set()
    issues: list[str] = []
    warnings: list[str] = []
    light_ok = True
    scale_flags: dict[str, bool] = {"1x": True, "2x": True, "3x": True}
    saw_thumb_info = False

    if not records:
        return {
            "valid": False,
            "record_count": 0,
            "required_views": list(REQUIRED_TURNAROUND_VIEWS),
            "present_views": [],
            "missing_views": list(REQUIRED_TURNAROUND_VIEWS),
            "expression_count": 0,
            "expressions": [],
            "expression_coverage_ok": False,
            "neutral_studio_light_ok": False,
            "thumbnail_legibility_ok": False,
            "thumbnail_scales": {"1x": False, "2x": False, "3x": False},
            "issues": ["empty_turnaround_record_set"],
            "warnings": [],
        }

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            issues.append(f"record_{idx}_not_dict")
            continue
        raw_view = str(rec.get("view") or "").strip().lower()
        canonical = _VIEW_ALIASES.get(raw_view, raw_view)
        if canonical:
            present_views.add(canonical)
        else:
            issues.append(f"record_{idx}_missing_view")

        expr_single = str(rec.get("expression") or "").strip()
        if expr_single:
            expressions.add(expr_single.lower())
        expr_multi = rec.get("expressions")
        if isinstance(expr_multi, (list, tuple)):
            for e in expr_multi:
                txt = str(e or "").strip()
                if txt:
                    expressions.add(txt.lower())

        # Check neutral studio lighting contract.
        if "neutral_studio_light" in rec and not bool(rec["neutral_studio_light"]):
            light_ok = False
            issues.append(f"record_{idx}_non_neutral_light_flag")
        lighting_txt = str(rec.get("lighting") or rec.get("lighting_mode") or "").strip().lower()
        if lighting_txt and any(tok in lighting_txt for tok in _NON_NEUTRAL_LIGHT_TOKENS):
            light_ok = False
            issues.append(f"record_{idx}_non_neutral_lighting:{lighting_txt}")

        # Check 1x / 2x / 3x thumbnail legibility flags.
        thumb_map = rec.get("thumbnail_legibility")
        if isinstance(thumb_map, dict):
            saw_thumb_info = True
            for sc in ("1x", "2x", "3x"):
                if sc in thumb_map and not bool(thumb_map[sc]):
                    scale_flags[sc] = False
                    issues.append(f"record_{idx}_thumb_{sc}_illegible")
        for sc in ("1x", "2x", "3x"):
            key = f"thumb_{sc}_legible"
            if key in rec:
                saw_thumb_info = True
                if not bool(rec[key]):
                    scale_flags[sc] = False
                    issues.append(f"record_{idx}_thumb_{sc}_illegible")

    missing_views = [v for v in REQUIRED_TURNAROUND_VIEWS if v not in present_views]
    for mv in missing_views:
        issues.append(f"missing_view:{mv}")

    expr_ok = len(expressions) >= max(1, int(min_expressions))
    if not expr_ok:
        issues.append(f"insufficient_expressions:{len(expressions)}<{max(1, int(min_expressions))}")

    if not saw_thumb_info:
        scale_flags = {"1x": False, "2x": False, "3x": False}
        warnings.append("thumbnail_legibility_flags_missing")
    thumb_ok = saw_thumb_info and all(scale_flags.values())

    return {
        "valid": len(missing_views) == 0 and expr_ok and light_ok and thumb_ok and not issues,
        "record_count": len(records),
        "required_views": list(REQUIRED_TURNAROUND_VIEWS),
        "present_views": sorted(present_views),
        "missing_views": missing_views,
        "expression_count": len(expressions),
        "expressions": sorted(expressions),
        "expression_coverage_ok": expr_ok,
        "neutral_studio_light_ok": light_ok,
        "thumbnail_legibility_ok": thumb_ok,
        "thumbnail_scales": scale_flags,
        "issues": issues,
        "warnings": warnings,
    }
