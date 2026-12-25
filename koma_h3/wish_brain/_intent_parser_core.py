# SPDX-License-Identifier: Apache-2.0
"""Core wish parsing delegating `align_h3_frames()` to `koma_h3.timing.temporal_grid` (ND-02)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import re

from koma_h3.timing.temporal_grid import align_h3_frames as _canonical_align_h3_frames
from koma_h3.wish_brain._intent_rules import (
    BUILTIN_TASTE_CLICHE_RULES,
    FPS_H3,
    MAX_BLOCK_SECONDS,
    MAX_NARRATIVE_BLOCKS,
    MIN_BLOCK_SECONDS,
    MIN_NARRATIVE_BLOCKS,
    _ACTION_RE,
    _ANIME_RE,
    _ASPECT_DIMS,
    _CAST_ALIASES,
    _CONTEST_RE,
    _DIALOGUE_RE,
    _DURATION_MIN_SEC_RE,
    _DURATION_SEC_RE,
    _MYSTERY_RE,
    _RAIN_DEMO_WISH_RE,
    _TARGET_RES_DIMS,
    _VALID_RESOLUTIONS,
    _VALID_STEPS,
    _VALID_UPSCALERS,
    _VIRAL_RE,
    _ZERO_AI_RE,
    _dedupe_lower_preserving,
    load_taste_cliche_rules,
)
from koma_h3.wish_brain._intent_spec import HookSpec, OpticalCraftSpec, WishSpec
from koma_h3.wish_brain._motion_lexicon_core import match_wish_motion_terms

_SINGLE_CJK_PRE = r"(?:^|[\s，,。、：:；;！？!?（）()【】「」\"'和与跟让把被对向给])"
_SINGLE_CJK_POST = r"(?:$|[\s，,。、：:；;！？!?（）()【】「」\"'和与跟对说问看听笑叹道同学的])"


def align_h3_frames(frame_count: int) -> int:
    """Single-source snap-UP delegating directly to `koma_h3.timing.temporal_grid.align_h3_frames`."""
    return _canonical_align_h3_frames(int(round(frame_count)))


def _parse_duration_seconds(wish: str, explicit_duration: str | float | int | None) -> float:
    if explicit_duration is not None and str(explicit_duration).strip().lower() not in ("", "auto", "none"):
        return max(5.0, min(120.0, float(explicit_duration)))
    m_min = _DURATION_MIN_SEC_RE.search(wish)
    if m_min:
        return max(5.0, min(120.0, float(m_min.group(1)) * 60.0 + (float(m_min.group(2)) if m_min.group(2) else 0.0)))
    m_sec = _DURATION_SEC_RE.search(wish)
    if m_sec:
        return max(5.0, min(120.0, float(m_sec.group(1))))
    return 32.0 if _VIRAL_RE.search(wish) else (40.0 if _CONTEST_RE.search(wish) else 30.0)


def plan_narrative_blocks(duration_s: float, *, block_count_override: int | None = None) -> tuple[tuple[int, ...], tuple[float, ...]]:
    dur = max(5.0, min(72.0, float(duration_s)))
    if block_count_override is not None:
        n_blocks = max(1, min(MAX_NARRATIVE_BLOCKS, int(block_count_override)))
        if n_blocks == 1:
            single_f = max(124, min(277, align_h3_frames(int(round(min(dur, MAX_BLOCK_SECONDS) * FPS_H3)))))
            return (single_f,), (round(single_f / FPS_H3, 3),)
    elif dur < 15.0:
        n_blocks = 1 if dur <= MAX_BLOCK_SECONDS else 2
    else:
        n_blocks = max(MIN_NARRATIVE_BLOCKS, min(MAX_NARRATIVE_BLOCKS, int(round(dur / 8.0))))
        while dur / n_blocks < MIN_BLOCK_SECONDS and n_blocks > MIN_NARRATIVE_BLOCKS:
            n_blocks -= 1
        while dur / n_blocks > MAX_BLOCK_SECONDS and n_blocks < MAX_NARRATIVE_BLOCKS:
            n_blocks += 1

    min_frames, max_frames = 124, 277
    frames: list[int] = []
    remaining_target_f = dur * FPS_H3
    for i in range(n_blocks):
        snapped = max(min_frames, min(max_frames, align_h3_frames(int(round(remaining_target_f / (n_blocks - i))))))
        frames.append(snapped)
        remaining_target_f -= snapped

    target_total_f = dur * FPS_H3
    for _ in range(n_blocks * 2):
        diff = target_total_f - sum(frames)
        if abs(diff) < 10:
            break
        if diff > 0:
            idx = min(range(n_blocks), key=lambda j: frames[j])
            if frames[idx] + 17 <= max_frames:
                frames[idx] += 17
            else:
                break
        else:
            idx = max(range(n_blocks), key=lambda j: frames[j])
            if frames[idx] - 17 >= min_frames:
                frames[idx] -= 17
            else:
                break
    return tuple(frames), tuple(round(f / FPS_H3, 3) for f in frames)


def _alias_matches_wish(wish: str, alias: str) -> bool:
    if alias.isascii():
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", wish, re.IGNORECASE))
    if len(alias) == 1 and "\u4e00" <= alias <= "\u9fff":
        return bool(re.search(rf"{_SINGLE_CJK_PRE}{re.escape(alias)}{_SINGLE_CJK_POST}", wish))
    return alias.lower() in wish.lower()


def _parse_cast_ids(wish: str, explicit_cast: str | Sequence[str] | None) -> tuple[str, ...]:
    found: list[str] = []
    if explicit_cast is not None and not (isinstance(explicit_cast, str) and explicit_cast.strip().lower() in ("", "auto", "none")):
        items = [x.strip() for x in re.split(r"[,;\s]+", explicit_cast) if x.strip()] if isinstance(explicit_cast, str) else [str(x).strip() for x in explicit_cast if str(x).strip()]
        found.extend(items)
    else:
        for cid, aliases in _CAST_ALIASES.items():
            if any(_alias_matches_wish(wish, alias) for alias in aliases):
                found.append(cid)
        if not found and _RAIN_DEMO_WISH_RE.search(wish):
            found.extend(["akira_demo", "ren_demo"])
    return _dedupe_lower_preserving(found)


def _normalize_platform(wish: str, platform: str) -> str:
    plat = str(platform or "auto").strip().lower()
    if plat not in ("", "auto"):
        return plat
    if re.search(r"抖音|douyin|tiktok|小红书|xiaohongshu|xhs|竖屏|hochformat|縦画面|youtube\s+shorts?|ユーチューブショート", wish, re.IGNORECASE):
        return "douyin"
    return "contest" if _CONTEST_RE.search(wish) else ("bilibili" if re.search(r"b站|bilibili|横屏|querformat|横画面", wish, re.IGNORECASE) else "general")


def _normalize_aspect(wish: str, aspect: str, platform: str) -> str:
    asp = str(aspect or "auto").strip()
    if asp in _ASPECT_DIMS:
        return asp
    if re.search(r"竖屏|9[:x]16|hochformat|縦型|縦長|縦画面", wish, re.IGNORECASE):
        return "9:16"
    if re.search(r"宽银幕|21[:x]9|cinemascope|breitbild|シネスコ", wish, re.IGNORECASE):
        return "21:9"
    if re.search(r"1[:x]1|方形|quadratisch|正方形", wish, re.IGNORECASE):
        return "1:1"
    if re.search(r"16[:x]9|横屏|querformat|横長|横画面", wish, re.IGNORECASE):
        return "16:9"
    return "9:16" if platform in ("douyin", "xiaohongshu", "tiktok") else "16:9"


def _normalize_resolution(wish: str, resolution: str, quality: str) -> str:
    res = str(resolution or "auto").strip().lower()
    if res in _VALID_RESOLUTIONS:
        return res
    for tok, pat in (("4k", r"(?<![A-Za-z0-9])4k(?![A-Za-z0-9])|2160p|超清|ultra[\s-]?hd|超高精細"), ("1080p", r"(?<![A-Za-z0-9])1080p(?![A-Za-z0-9])|全高清|voll[\s-]?hd|full[\s-]?hd|フルhd"), ("768p", r"(?<![A-Za-z0-9])768p(?![A-Za-z0-9])"), ("720p", r"(?<![A-Za-z0-9])720p(?![A-Za-z0-9])"), ("480p", r"(?<![A-Za-z0-9])480p(?![A-Za-z0-9])")):
        if re.search(pat, wish, re.IGNORECASE):
            return tok
    return "480p" if quality == "draft" else "720p"


def _detect_language(wish: str) -> str:
    if re.search(r"[\u3040-\u30ff]", wish):
        return "ja"
    if re.search(r"[äöüßÄÖÜ]|\b(?:sekunden?|minuten?|ohne|kurzfilm|hochformat|querformat|regennacht|wettbewerb|zeichentrick)\b", wish, re.IGNORECASE):
        return "de"
    return "zh" if re.search(r"[\u4e00-\u9fff]", wish) else "en"


def parse_wish(
    wish: str, *, style: str = "auto", aspect: str = "auto", duration_s: str | float | int | None = "auto",
    quality: str = "auto", voice: str = "auto", platform: str = "auto", cast: str | Sequence[str] | None = "auto",
    resolution: str = "auto", upscaler: str = "auto", steps: str | int | None = None,
    block_count_override: int | None = None, backend: str = "auto", apache_only: bool = False,
    rules_path: Path | str | None = None,
) -> WishSpec:
    raw_wish = str(wish or "").strip()
    if not raw_wish:
        raise ValueError("Wish text must be non-empty.")
    rules, rules_src = load_taste_cliche_rules(rules_path)
    is_viral, is_contest, is_zero_ai = bool(_VIRAL_RE.search(raw_wish)), bool(_CONTEST_RE.search(raw_wish)), bool(_ZERO_AI_RE.search(raw_wish))
    is_anime = bool(_ANIME_RE.search(raw_wish)) or str(style).lower() in ("anime", "anime_cel", "jp_anime")
    is_dialogue, is_action, is_mystery = bool(_DIALOGUE_RE.search(raw_wish)), bool(_ACTION_RE.search(raw_wish)), bool(_MYSTERY_RE.search(raw_wish))
    resolved_platform = _normalize_platform(raw_wish, platform)
    is_contest = is_contest or resolved_platform == "contest"
    resolved_aspect = _normalize_aspect(raw_wish, aspect, resolved_platform)
    resolved_quality = quality.strip().lower() if str(quality or "").strip().lower() in ("draft", "balanced", "hero") else ("hero" if is_contest else "balanced")
    resolved_style = style.strip().lower() if str(style or "").strip().lower() not in ("", "auto") else ("anime_cel" if is_anime else ("stylized_2d_film" if is_contest else "anime_cel"))
    resolved_voice = voice.strip().lower() if str(voice or "").strip().lower() not in ("", "auto") else ("expressive_tts" if (is_dialogue or is_viral) else "auto")
    resolved_resolution = _normalize_resolution(raw_wish, resolution, resolved_quality)
    resolved_upscaler = str(upscaler or "auto").strip().lower()
    if resolved_upscaler not in _VALID_UPSCALERS:
        raise ValueError(f"Unsupported upscaler '{upscaler}'. Expected one of {_VALID_UPSCALERS}.")
    if steps is not None and str(steps).strip().lower() not in ("", "auto", "none"):
        resolved_steps = int(steps)
        if resolved_steps not in _VALID_STEPS:
            raise ValueError(f"Unsupported steps={resolved_steps}. Expected one of {_VALID_STEPS}.")
    else:
        resolved_steps = 4 if resolved_quality == "draft" else 8
    resolved_duration = _parse_duration_seconds(raw_wish, duration_s)
    if block_count_override == 1 and (duration_s is None or str(duration_s).strip().lower() in ("", "auto", "none")):
        resolved_duration = min(resolved_duration, 8.0)
    target_dims = _TARGET_RES_DIMS[resolved_aspect][resolved_resolution]
    dims = target_dims if (resolved_resolution in ("480p", "720p", "768p") and str(resolution).strip().lower() not in ("", "auto")) else _ASPECT_DIMS[resolved_aspect][resolved_quality]
    block_frames, block_durations = plan_narrative_blocks(resolved_duration, block_count_override=block_count_override)

    viral_cfg = rules["viral_hook_defaults"]
    win = viral_cfg.get("interrupt_window_s") or [0.0, 2.5]
    hook_spec = HookSpec(
        interrupt_window_s=(float(win[0]), float(win[1])),
        hook_mechanic=str(viral_cfg.get("hook_mechanic") or "visual_audio_pattern_interrupt"),
        escalation_twist_ratio=float(viral_cfg.get("escalation_twist_ratio", 0.62)),
        replay_anchor_required=bool(viral_cfg.get("replay_anchor_required", True)),
        loop_seam_hint="closing beat mirrors opening physical anomaly at inverted camera scale",
    ) if is_viral else None
    opt_cfg, exp_cfg = rules["contest_optical_defaults"], rules["exposure_safety"]
    nonstd_focals = tuple(int(x) for x in (opt_cfg.get("nonstandard_focals_mm") or [21, 24, 28, 40, 65, 90]))
    chosen_focal = int(opt_cfg.get("default_focal_mm") or nonstd_focals[0]) if is_contest else ((65 if 65 in nonstd_focals else nonstd_focals[-1]) if (is_mystery or is_dialogue) else ((40 if 40 in nonstd_focals else 35) if is_anime else 35))
    cel_flat = is_zero_ai or is_anime or resolved_style in ("anime_cel", "stylized_2d_film")
    optical_spec = OpticalCraftSpec(
        unique_physical_concept=is_contest or is_zero_ai, asymmetric_framing=is_contest or is_zero_ai or is_anime,
        focal_length_mm=chosen_focal, allowed_nonstandard_focals_mm=nonstd_focals,
        match_cut_transition=is_contest or is_viral, cel_flat_optics=cel_flat,
        cadence_modes=tuple(str(x) for x in (opt_cfg.get("cadence_modes") or ["on-2s", "on-3s"])) if cel_flat else ("on-1s", "on-2s"),
        forbidden_ai_plastic_terms=tuple(str(x) for x in rules["forbidden_ai_plastic_terms"]),
        max_border_luma=float(exp_cfg.get("max_border_luma", 215.0)),
        forbid_dark_vignette_neg_prompt=bool(exp_cfg.get("forbid_dark_vignette_neg_prompt", True)),
        safe_negative_prompt=str(exp_cfg.get("safe_negative_prompt") or BUILTIN_TASTE_CLICHE_RULES["exposure_safety"]["safe_negative_prompt"]),
    )
    motion_matches = match_wish_motion_terms(raw_wish, domain="neural_video", forbidden_terms=rules["forbidden_ai_plastic_terms"])
    return WishSpec(
        raw_wish=raw_wish, style=resolved_style, aspect=resolved_aspect, width=dims[0], height=dims[1],
        duration_s=resolved_duration, quality=resolved_quality, voice=resolved_voice, platform=resolved_platform,
        cast_ids=_parse_cast_ids(raw_wish, cast),
        intent_flags={"viral": is_viral, "contest_innovation": is_contest, "zero_ai_slop": is_zero_ai, "jp_anime": is_anime, "dialogue_heavy": is_dialogue, "action_heavy": is_action, "mystery_twist": is_mystery},
        hook_spec=hook_spec, optical_spec=optical_spec,
        cliche_blacklist=tuple(str(x) for x in rules["cliche_blacklist"]) if (is_zero_ai or is_contest or is_anime) else tuple(str(x) for x in rules["cliche_blacklist"][:12]),
        target_block_count=len(block_frames), target_block_frames=block_frames, target_block_durations_s=block_durations,
        taste_rules_source=rules_src, taste_rules_id=str(rules.get("rules_id") or "builtin_taste_cliche_rules_v1"),
        resolution=resolved_resolution, target_width=target_dims[0], target_height=target_dims[1],
        upscaler=resolved_upscaler, steps=resolved_steps, block_count_override=block_count_override,
        backend=str(backend or "auto").strip().lower(), apache_only=bool(apache_only),
        detected_language=_detect_language(raw_wish), resolved_motion_terms=tuple(m.to_dict() for m in motion_matches),
    )
