"""OpenBMB/VoxCPM2 single-model Design-Then-Lock planning helpers (Apache-2.0).

Pure stdlib; uses `MASTER_SAMPLE_RATE_HZ` (48 kHz) from `audio_common.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import re
from typing import Any

from koma_h3.audio_acting.audio_common import CJK_RE, MASTER_SAMPLE_RATE_HZ
from koma_h3.audio_acting.voice_bible import (
    CLONE_STRIP_RE,
    sanitize_positive_voice_prompt,
    sanitize_speaker_id,
)
from koma_h3.contracts_types import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS
from koma_h3.v3.engines.h3_tail_lock import VOXCPM2_GUARDRAIL_DEFAULTS, sanitize_voxcpm2_line_for_h3

SUPPORTED_CHINESE_DIALECTS: tuple[str, ...] = (
    "四川话", "粤语", "吴语", "东北话", "河南话", "陕西话", "山东话", "天津话", "闽南话",
)

_DIALECT_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("四川话", ("四川话", "川渝", "重庆话", "成都话", "sichuan")),
    ("粤语", ("粤语", "广东话", "广府话", "白话", "cantonese")),
    ("吴语", ("吴语", "上海话", "苏州话", "江浙话", "wu dialect", "shanghainese")),
    ("东北话", ("东北话", "沈阳话", "哈尔滨话", "dongbei")),
    ("河南话", ("河南话", "中原官话", "郑州话", "henan")),
    ("陕西话", ("陕西话", "关中话", "西安话", "shaanxi")),
    ("山东话", ("山东话", "济南话", "青岛话", "shandong")),
    ("天津话", ("天津话", "津味", "tianjin")),
    ("闽南话", ("闽南话", "闽南语", "台语", "厦门话", "hokkien", "minnan")),
)

_NESTED_PARENS_RE = re.compile(r"[()（）]+")


def extract_dialect_hint_from_wish(wish_text: str) -> str:
    """Detect one of the 9 supported Chinese dialects from a wish string, or return ''."""
    raw = str(wish_text or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    for canonical, aliases in _DIALECT_ALIASES:
        for alias in aliases:
            if (alias in low) if alias.isascii() else (alias in raw):
                return canonical
    return ""


def _strip_nested_parens(text: str) -> str:
    cleaned = _NESTED_PARENS_RE.sub(" ", str(text or ""))
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ，,；;、")


def _reject_biometric_clone_terms(text: str, *, field_name: str = "prompt") -> None:
    raw = str(text or "")
    if CLONE_STRIP_RE.search(raw):
        raise ValueError(f"Biometric/voice-clone terms are forbidden in {field_name}.")
    low = raw.lower()
    for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS:
        if tag in low:
            raise ValueError(f"Forbidden biometric anchor tag {tag!r} in {field_name}.")


def format_voxcpm2_voice_design_text(
    description: str,
    text: str,
    *,
    dialect_hint: str = "",
) -> str:
    """Format VoxCPM2 `(description)text` voice-design input cleanly (`biometric_clones == 0`)."""
    _reject_biometric_clone_terms(description, field_name="description")
    _reject_biometric_clone_terms(dialect_hint, field_name="dialect_hint")
    spoken = str(text or "").strip()
    if not spoken:
        raise ValueError("VoxCPM2 design text must be non-empty.")
    clean_desc = sanitize_positive_voice_prompt(
        _strip_nested_parens(description),
        "温暖自然的原创合成声线，气息松弛柔和，吐字清晰",
    )
    clean_desc = _strip_nested_parens(clean_desc) or "natural warm original synthetic voice"
    eff_dialect = str(dialect_hint or "").strip()
    if eff_dialect:
        resolved = _strip_nested_parens(extract_dialect_hint_from_wish(eff_dialect) or eff_dialect)
        if resolved and resolved not in clean_desc:
            sep = "，" if CJK_RE.search(clean_desc) or CJK_RE.search(resolved) else ", "
            clean_desc = f"{clean_desc}{sep}{resolved}"
    return f"({clean_desc}){spoken}"


def format_voxcpm2_controllable_lock_text(
    acting_instruction: str,
    spoken_text: str,
) -> str:
    """Format VoxCPM2 `(acting_instruction)spoken_text` controllable-lock input (48 kHz)."""
    _reject_biometric_clone_terms(acting_instruction, field_name="acting_instruction")
    san = sanitize_voxcpm2_line_for_h3(spoken_text, acting_instruction)
    clean_ctrl = sanitize_positive_voice_prompt(_strip_nested_parens(san["acting_instruction"]), "calm natural conversational delivery")
    clean_ctrl = _strip_nested_parens(clean_ctrl) or "calm natural conversational delivery"
    return f"({clean_ctrl}){san['spoken_text']}"


def build_voxcpm2_design_then_lock_plan(
    voice_bible: Any,
    lines: Sequence[str | Mapping[str, Any]],
    *,
    dialect_hint: str = "",
) -> dict[str, Any]:
    """Build an RFC-8259 JSON-safe VoxCPM2 design-then-controllable-lock plan."""
    is_map = isinstance(voice_bible, Mapping)
    synthetic_only = bool(voice_bible.get("synthetic_only", True) if is_map else getattr(voice_bible, "synthetic_only", True))
    speaker_id = sanitize_speaker_id(str((voice_bible.get("speaker_id") if is_map else getattr(voice_bible, "speaker_id", None)) or "synth_speaker"))
    anchor_prompt = str((voice_bible.get("anchor_design_prompt") if is_map else getattr(voice_bible, "anchor_design_prompt", "")) or "")
    f0_band_raw = (voice_bible.get("expected_f0_band_hz") if is_map else getattr(voice_bible, "expected_f0_band_hz", None)) or (110.0, 185.0)
    line_dirs = list((voice_bible.get("line_directions") if is_map else getattr(voice_bible, "line_directions", ())) or ())

    if not synthetic_only:
        raise ValueError("VoxCPM2 plan requires synthetic_only=True (biometric_clones == 0).")
    _reject_biometric_clone_terms(anchor_prompt, field_name="anchor_design_prompt")
    eff_dialect = str(dialect_hint or "").strip() or extract_dialect_hint_from_wish(anchor_prompt)

    clean_inputs: list[tuple[str, str]] = []
    for idx, entry in enumerate(lines):
        if isinstance(entry, Mapping):
            spoken = str(entry.get("text") or entry.get("spoken_text") or "").strip()
            acting = str(entry.get("acting_instruction") or entry.get("delivery_note") or entry.get("emotion") or "").strip()
        else:
            spoken, acting = str(entry or "").strip(), ""
        if not acting and idx < len(line_dirs) and isinstance(line_dirs[idx], Mapping):
            acting = str(line_dirs[idx].get("delivery_note") or line_dirs[idx].get("energy") or "").strip()
        if spoken:
            clean_inputs.append((spoken, acting or "natural steady conversational delivery"))
    if not clean_inputs:
        raise ValueError("build_voxcpm2_design_then_lock_plan requires at least one non-empty line.")

    design_text = format_voxcpm2_voice_design_text(
        anchor_prompt or "温暖自然的原创合成声线，吐字清晰",
        clean_inputs[0][0],
        dialect_hint=eff_dialect,
    )
    lock_lines = [
        {
            "line_index": idx,
            "spoken_text": spoken,
            "acting_instruction": _strip_nested_parens(acting),
            "voxcpm2_text": format_voxcpm2_controllable_lock_text(acting, spoken),
            "reference_wav_path": f"<self_designed_synthetic_anchor:{speaker_id}>",
            "cfg_value": 2.0,
            "inference_timesteps": 10,
            "trim_silence_vad": True,
            "retry_badcase": True,
        }
        for idx, (spoken, acting) in enumerate(clean_inputs)
    ]
    plan = {
        "schema_version": "1.0",
        "backend": "voxcpm2",
        "model_id": "openbmb/VoxCPM2",
        "license": "Apache-2.0",
        "sample_rate": MASTER_SAMPLE_RATE_HZ,
        "speaker_id": speaker_id,
        "dialect_hint": eff_dialect,
        "expected_f0_band_hz": [round(float(f0_band_raw[0]), 2), round(float(f0_band_raw[1]), 2)],
        "single_model_design_and_controllable_lock": True,
        "biometric_clones": 0,
        "synthetic_only": True,
        "guardrails": dict(VOXCPM2_GUARDRAIL_DEFAULTS),
        "design_stage": {"audition_count": 3, "voxcpm2_design_text": design_text, "cfg_value": 2.0, "inference_timesteps": 10, "trim_silence_vad": True, "retry_badcase": True},
        "lock_lines": lock_lines,
    }
    json.dumps(plan, ensure_ascii=False, allow_nan=False)
    return plan


__all__ = [
    "SUPPORTED_CHINESE_DIALECTS",
    "build_voxcpm2_design_then_lock_plan",
    "extract_dialect_hint_from_wish",
    "format_voxcpm2_controllable_lock_text",
    "format_voxcpm2_voice_design_text",
]
