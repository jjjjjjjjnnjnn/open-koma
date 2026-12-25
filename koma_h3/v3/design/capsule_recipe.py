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
    pure_black_lineart_ratio_max: float = 0.035
    tail_brake_last_1s_over_peak_min: float = 0.55
    tail_brake_sec_4_to_5_over_0_to_4_min: float = 0.65
    intentional_ma_tome: bool = False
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
            "pure_black_lineart_ratio_max",
            "tail_brake_last_1s_over_peak_min",
            "tail_brake_sec_4_to_5_over_0_to_4_min",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val):
                raise ValueError(f"{fname} must be finite")
        if self.fade_to_black_s_min > self.fade_to_black_s_max:
            raise ValueError("fade_to_black_s_min must be <= fade_to_black_s_max")
        if not (0.0 <= self.pure_black_lineart_ratio_max <= 1.0):
            raise ValueError("pure_black_lineart_ratio_max must be in [0, 1]")
        if not (0.0 <= self.tail_brake_last_1s_over_peak_min <= 1.0):
            raise ValueError("tail_brake_last_1s_over_peak_min must be in [0, 1]")
        if not (0.0 <= self.tail_brake_sec_4_to_5_over_0_to_4_min <= 1.0):
            raise ValueError("tail_brake_sec_4_to_5_over_0_to_4_min must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["r32_anti_regression_guards"] = list(self.r32_anti_regression_guards)
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VideoDesignCapsule:
        """Accept both flat runtime dicts and nested archive capsule schemas."""
        if not isinstance(data, dict):
            raise ValueError("Capsule payload must be a JSON object")
        color = data.get("color_and_lighting") if isinstance(data.get("color_and_lighting"), dict) else {}
        comp = data.get("composition_and_staging") if isinstance(data.get("composition_and_staging"), dict) else {}
        rhythm = data.get("rhythm_and_acting") if isinstance(data.get("rhythm_and_acting"), dict) else {}
        cont = data.get("continuity_and_props") if isinstance(data.get("continuity_and_props"), dict) else {}
        ending = data.get("ending_breath") if isinstance(data.get("ending_breath"), dict) else {}
        ext = data.get("empirical_extensions") if isinstance(data.get("empirical_extensions"), dict) else {}
        ma_cfg = ext.get("ma_pause_and_cadence_tagging") if isinstance(ext.get("ma_pause_and_cadence_tagging"), dict) else {}
        note = ext.get("open_koma_adapter_note") if isinstance(ext.get("open_koma_adapter_note"), dict) else {}
        flat_fb = note.get("flat_adapter_payload") if isinstance(note.get("flat_adapter_payload"), dict) else {}

        def _pick(key: str, sources: tuple[dict[str, Any], ...], default: Any) -> Any:
            for src in sources:
                if key in src and src[key] is not None:
                    return src[key]
            return default

        fade_range = ending.get("fade_to_black_s_range")
        fade_min_d = float(fade_range[0]) if isinstance(fade_range, (list, tuple)) and len(fade_range) == 2 else 0.8
        fade_max_d = float(fade_range[1]) if isinstance(fade_range, (list, tuple)) and len(fade_range) == 2 else 1.2
        guards = _pick("r32_anti_regression_guards", (data, flat_fb), ())
        guards_t = tuple(str(g) for g in guards) if isinstance(guards, (list, tuple)) else ()
        raw_ma = _pick("intentional_ma_tome", (data, ext, ma_cfg, flat_fb), False)
        ma_bool = raw_ma if isinstance(raw_ma, bool) else False
        return cls(
            capsule_id=str(_pick("capsule_id", (data, flat_fb), "")),
            display_name=str(_pick("display_name", (data, flat_fb), "")),
            mood_axis=str(_pick("mood_axis", (data, flat_fb), "")),
            hsv_sat_p90_max=float(_pick("hsv_sat_p90_max", (data, color, flat_fb), 0.65)),
            flat_region_pct_min=float(_pick("flat_region_pct_min", (data, color, flat_fb), 88.0)),
            r3_over_r1_max=float(_pick("r3_over_r1_max", (data, color, flat_fb), 2.4)),
            backlit_to_lit_rim_max=float(_pick("backlit_to_lit_rim_max", (data, color, flat_fb), 0.55)),
            planes_required=int(_pick("planes_required", (data, comp, flat_fb), 3)),
            negative_space_pct_min=float(_pick("negative_space_pct_min", (data, comp, flat_fb), 35.0)),
            duration_cv_min=float(_pick("duration_cv_min", (data, rhythm, flat_fb), 0.25)),
            fade_to_black_s_min=float(_pick("fade_to_black_s_min", (data, flat_fb), fade_min_d)),
            fade_to_black_s_max=float(_pick("fade_to_black_s_max", (data, flat_fb), fade_max_d)),
            final_luma_max=float(_pick("final_luma_max", (data, ending, flat_fb), 12.0)),
            forbid_full_wrap_rim_halo=bool(_pick("forbid_full_wrap_rim_halo", (data, color, flat_fb), True)),
            prop_conservation_required=bool(_pick("prop_conservation_required", (data, cont, flat_fb), True)),
            chekhov_micro_prop_ban=bool(_pick("chekhov_micro_prop_ban", (data, rhythm, flat_fb), True)),
            pure_black_lineart_ratio_max=float(_pick("pure_black_lineart_ratio_max", (data, ext, color, flat_fb), 0.035)),
            tail_brake_last_1s_over_peak_min=float(
                data.get("tail_brake_last_1s_over_peak_min", ma_cfg.get("tail_brake_sec_last_1s_over_peak_min", 0.55))
            ),
            tail_brake_sec_4_to_5_over_0_to_4_min=float(
                data.get("tail_brake_sec_4_to_5_over_0_to_4_min", ma_cfg.get("tail_brake_sec_4_to_5_over_0_to_4_min", 0.65))
            ),
            intentional_ma_tome=ma_bool,
            schema_version=str(_pick("schema_version", (data, flat_fb), "1.0")),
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

    black_r = _num("pure_black_lineart_ratio")
    if black_r is not None and black_r > capsule.pure_black_lineart_ratio_max:
        defects.append("capsule_pure_black_lineart_exceeded")

    tail_r = _num("tail_brake_last_1s_over_peak")
    if tail_r is not None and not capsule.intentional_ma_tome and tail_r < capsule.tail_brake_last_1s_over_peak_min:
        defects.append("capsule_tail_braking_freeze_detected")

    return {
        "passed": not defects,
        "capsule_id": capsule.capsule_id,
        "defects": defects,
        "checked_fields": checked,
    }
