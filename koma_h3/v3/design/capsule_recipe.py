# SPDX-License-Identifier: Apache-2.0
"""Serializable Video Design Capsule recipes and episode-level compliance checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Any

__all__ = [
    "VideoDesignCapsule",
    "YOFUKASHI_NIGHT_CAPSULE",
    "audit_episode_against_capsule",
]


@dataclass(frozen=True)
class VideoDesignCapsule:
    """Reusable pure-stdlib JSON recipe capturing style, lighting, staging, rhythm, and ending."""

    capsule_id: str
    display_name: str
    mood_axis: str
    hsv_sat_p90_max: float = 0.65
    flat_region_pct_min: float = 88.0
    r3_over_r1_max: float = 2.4
    backlit_to_lit_rim_max: float = 0.55
    planes_required: int = 3
    negative_space_pct_min: float = 35.0
    duration_cv_min: float = 0.25
    fade_to_black_s_min: float = 0.8
    fade_to_black_s_max: float = 1.2
    final_luma_max: float = 12.0
    forbid_full_wrap_rim_halo: bool = True
    prop_conservation_required: bool = True
    chekhov_micro_prop_ban: bool = True
    schema_version: str = "1.0"
    r32_anti_regression_guards: tuple[str, ...] = (
        "forbid_360_magenta_sticker_rim_halo",
        "forbid_tiny_pebble_micro_prop_hallucination",
        "forbid_last_can_quantifier_contradiction",
        "forbid_zero_second_abrupt_ending_cut",
    )

    def __post_init__(self) -> None:
        if not self.capsule_id.strip():
            raise ValueError("capsule_id must be non-empty")
        for fname in (
            "hsv_sat_p90_max",
            "flat_region_pct_min",
            "r3_over_r1_max",
            "backlit_to_lit_rim_max",
            "negative_space_pct_min",
            "duration_cv_min",
            "fade_to_black_s_min",
            "fade_to_black_s_max",
            "final_luma_max",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(f"{fname} must be finite")
        if self.fade_to_black_s_min > self.fade_to_black_s_max:
            raise ValueError("fade_to_black_s_min must be <= fade_to_black_s_max")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["r32_anti_regression_guards"] = list(self.r32_anti_regression_guards)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoDesignCapsule:
        if not isinstance(data, dict):
            raise ValueError("Capsule payload must be a JSON object")
        guards = data.get("r32_anti_regression_guards", ())
        if isinstance(guards, list):
            guards_t = tuple(str(g) for g in guards)
        else:
            guards_t = tuple(guards)
        return cls(
            capsule_id=str(data["capsule_id"]),
            display_name=str(data["display_name"]),
            mood_axis=str(data["mood_axis"]),
            hsv_sat_p90_max=float(data.get("hsv_sat_p90_max", 0.65)),
            flat_region_pct_min=float(data.get("flat_region_pct_min", 88.0)),
            r3_over_r1_max=float(data.get("r3_over_r1_max", 2.4)),
            backlit_to_lit_rim_max=float(data.get("backlit_to_lit_rim_max", 0.55)),
            planes_required=int(data.get("planes_required", 3)),
            negative_space_pct_min=float(data.get("negative_space_pct_min", 35.0)),
            duration_cv_min=float(data.get("duration_cv_min", 0.25)),
            fade_to_black_s_min=float(data.get("fade_to_black_s_min", 0.8)),
            fade_to_black_s_max=float(data.get("fade_to_black_s_max", 1.2)),
            final_luma_max=float(data.get("final_luma_max", 12.0)),
            forbid_full_wrap_rim_halo=bool(data.get("forbid_full_wrap_rim_halo", True)),
            prop_conservation_required=bool(data.get("prop_conservation_required", True)),
            chekhov_micro_prop_ban=bool(data.get("chekhov_micro_prop_ban", True)),
            schema_version=str(data.get("schema_version", "1.0")),
            r32_anti_regression_guards=guards_t,
        )

    @classmethod
    def from_json(cls, raw: str) -> VideoDesignCapsule:
        parsed = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-finite JSON constant: {c}")),
        )
        return cls.from_dict(parsed)


YOFUKASHI_NIGHT_CAPSULE = VideoDesignCapsule(
    capsule_id="yofukashi_night_v1",
    display_name="Yofukashi Night Cel Design Capsule",
    mood_axis="night_neon_intimacy_with_breathing_room",
)


def audit_episode_against_capsule(
    capsule: VideoDesignCapsule,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Validate an episode's measured design metrics against a VideoDesignCapsule."""
    defects: list[str] = []
    checked: list[str] = []

    def _num(key: str) -> float | None:
        if key not in metrics or metrics[key] is None:
            return None
        val = float(metrics[key])
        if not math.isfinite(val):
            raise ValueError(f"Metric '{key}' must be finite")
        checked.append(key)
        return val

    sat90 = _num("hsv_sat_p90")
    if sat90 is not None and sat90 > capsule.hsv_sat_p90_max:
        defects.append("capsule_sat_p90_exceeded")

    flat = _num("flat_region_pct")
    if flat is not None and flat < capsule.flat_region_pct_min:
        defects.append("capsule_flat_region_below_floor")

    r3r1 = _num("r3_over_r1_ratio")
    if r3r1 is not None and r3r1 > capsule.r3_over_r1_max:
        defects.append("capsule_speckle_ratio_exceeded")

    rim_r = _num("backlit_to_lit_rim_ratio")
    if rim_r is not None and capsule.forbid_full_wrap_rim_halo and rim_r > capsule.backlit_to_lit_rim_max:
        defects.append("capsule_full_wrap_rim_halo_violation")

    neg = _num("negative_space_pct")
    if neg is not None and neg < capsule.negative_space_pct_min:
        defects.append("capsule_negative_space_below_floor")

    cv = _num("duration_cv")
    if cv is not None and cv < capsule.duration_cv_min:
        defects.append("capsule_duration_cv_too_uniform")

    fade_s = _num("ending_fade_s")
    if fade_s is not None and fade_s < capsule.fade_to_black_s_min:
        defects.append("capsule_ending_fade_too_short")

    final_lum = _num("final_luma")
    if final_lum is not None and final_lum > capsule.final_luma_max:
        defects.append("capsule_final_luma_not_black")

    if capsule.prop_conservation_required and metrics.get("prop_conservation_passed") is False:
        checked.append("prop_conservation_passed")
        defects.append("capsule_prop_conservation_failed")

    if capsule.chekhov_micro_prop_ban and metrics.get("micro_prop_ban_passed") is False:
        checked.append("micro_prop_ban_passed")
        defects.append("capsule_chekhov_micro_prop_failed")

    return {
        "passed": not defects,
        "capsule_id": capsule.capsule_id,
        "defects": defects,
        "checked_fields": checked,
    }
