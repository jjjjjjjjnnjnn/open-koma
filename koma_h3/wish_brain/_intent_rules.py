# SPDX-License-Identifier: Apache-2.0
"""Built-in taste/cliché rules, regex matchers, and dimension tables (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASTE_RULES_PATH = STUDIO_ROOT / "config" / "taste_cliche_rules.json"

FPS_H3 = 24
MIN_BLOCK_SECONDS = 5.0
MAX_BLOCK_SECONDS = 12.0
MIN_NARRATIVE_BLOCKS = 3
MAX_NARRATIVE_BLOCKS = 6

BUILTIN_TASTE_CLICHE_RULES: dict[str, Any] = {
    "schema_version": "1.0",
    "rules_id": "builtin_taste_cliche_rules_v1",
    "cliche_blacklist": [
        "cyberpunk", "neon rain", "neon city", "neon lights", "neon", "unreal engine", "octane render",
        "8k clean render", "8k masterpiece", "photorealistic cinema", "hyperrealistic", "glossy plastic skin",
        "plastic skin", "centered symmetry portrait", "generic lens flare", "slow motion walk in rain",
        "glowing floating particles everywhere", "glitch ui", "volumetric god rays spam", "hologram ui",
        "赛博朋克", "霓虹雨夜", "霓虹灯", "塑料感皮肤", "慢动作淋雨", "光斑满天飞", "炫光特效", "眼神突然变冷",
        "嘴角勾起", "空气仿佛凝固", "机械音念白", "模板化逆袭", "cyberpunk-neon", "neonregen", "plastik-haut",
        "glänzende plastikhaut", "zeitlupe im regen", "klischee-twist", "holo-ui", "lens-flare-gewitter",
        "ki-look", "glatter 3d-look", "symmetrisches porträt", "サイバーパンク", "ネオンの雨", "ネオン街",
        "プラスチック肌", "スローモーション", "光の粒が舞う", "テカテカした肌", "量産型aiアニメ", "ai感",
        "テンプレート展開", "ロボット棒読み", "左右対称ポートレート",
    ],
    "forbidden_ai_plastic_terms": [
        "cyberpunk", "neon", "8k clean render", "photorealistic cinema", "unreal engine",
        "octane render", "glitch ui", "plastic skin", "glossy 3d render", "hyperrealistic",
    ],
    "viral_hook_defaults": {
        "interrupt_window_s": [0.0, 2.5], "escalation_twist_ratio": 0.62,
        "replay_anchor_required": True, "hook_mechanic": "visual_audio_pattern_interrupt",
    },
    "contest_optical_defaults": {
        "nonstandard_focals_mm": [21, 24, 28, 40, 65, 90], "default_focal_mm": 28,
        "asymmetric_framing": True, "match_cut_transition": True, "cel_flat_optics": True,
        "cadence_modes": ["on-2s", "on-3s"],
    },
    "exposure_safety": {
        "max_border_luma": 215.0, "forbid_dark_vignette_neg_prompt": True,
        "safe_negative_prompt": "blurry deformed hands, extra fingers, duplicate mole, flipped hairclip, plastic 3d shading, washed out haze, static frozen frames, watermark, subtitle text",
    },
}

_VIRAL_RE = re.compile(r"爆款|完播|留存|抓人|上热门|破圈|viral|hook|retention|tiktok|douyin|kurzfilm-hit|reichweite|fesselnd|aufmerksamkeit|reels?|shorts?|バズ|伸びる|完走|離脱しない|引き込む|ショート", re.IGNORECASE)
_CONTEST_RE = re.compile(r"世界渲染大赛|渲染大赛|创新|原创|获奖|电影节|实验短片|参赛|大奖|contest|award|innovat|festival|render-wettbewerb|wettbewerb|innovativ|original|preisgekrönt|kurzfilmpreis|experimental|レンダリング大会|コンテスト|革新的|独創的|受賞|映画祭|実験アニメ|イノベーション", re.IGNORECASE)
_ZERO_AI_RE = re.compile(r"无\s*AI\s*味|零\s*AI\s*味|去\s*AI\s*味|反\s*AI|没有\s*AI\s*味|zero[\s-]*ai|no[\s-]*ai|anti[\s-]*slop|ohne\s*ki[\s-]*(?:look|stil|anmutung|ästhetik|geschmack)?|kein\s*ki[\s-]*look|anti[\s-]*ki|ohne\s*ai[\s-]*look|ai感\s*(?:なし|ゼロ|無し)|ai臭\s*(?:なし|ゼロ|無し)|aiっぽさ\s*(?:なし|ゼロ|無し)|脱ai|非ai感", re.IGNORECASE)
_ANIME_RE = re.compile(r"日漫|动画|动漫|赛璐璐|二次元|作画|番剧|anime|cel\b|sakuga|cel[\s-]*anime|zeichentrick|2d[\s-]*anime|japanischer?\s+anime|handgezeichnet|セルアニメ|アニメ|手描き|日本アニメ", re.IGNORECASE)
_DIALOGUE_RE = re.compile(r"对话|台词|独白|吵架|告白|对峙|念白|dialogue|whisper|voice|dialog|gespräch|monolog|flüstern|stimme|unterhaltung|streit|会話|セリフ|台詞|囁き|掛け合い|口論", re.IGNORECASE)
_ACTION_RE = re.compile(r"追逐|打斗|奔跑|反转|跳跃|动作|action|chase|impact|verfolgung|rennen|kampf|sprung|dynamisch|アクション|疾走|追跡|バトル|跳躍", re.IGNORECASE)
_MYSTERY_RE = re.compile(r"悬疑|谜|真相|秘密|雨夜|反转|mystery|twist|suspense|rätsel|spannung|wendung|regennacht|geheimnis|krimi|ミステリー|サスペンス|謎|どんでん返し|秘密|雨の夜", re.IGNORECASE)
_RAIN_DEMO_WISH_RE = re.compile(r"雨夜|雨伞|撑伞|站台|走廊|rain(?:y)?\s*station|regenbahnhof|雨駅|雨の駅", re.IGNORECASE)
_DURATION_MIN_SEC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:分(?:钟)?|min(?:ute[ns]?)?|m)\s*(?:(\d+(?:\.\d+)?)\s*(?:秒|sek(?:unde[n]?)?|sec(?:ond)?s?|s)?)?", re.IGNORECASE)
_DURATION_SEC_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:秒|(?:sek(?:unde[n]?)?\.?|sec(?:ond)?s?|s)\b)", re.IGNORECASE)

_CAST_ALIASES: dict[str, tuple[str, ...]] = {
    "akira_demo": ("akira_demo", "akira", "明", "アキラ"),
    "ren_demo": ("ren_demo", "ren", "莲", "レン"),
    "rain_station_demo": ("rain_station_demo", "rainy station", "regenbahnhof", "雨駅", "雨站", "走廊", "雨夜站台", "雨の駅"),
}
_ASPECT_DIMS: dict[str, dict[str, tuple[int, int]]] = {
    "16:9": {"draft": (832, 480), "balanced": (1024, 576), "hero": (1280, 720)},
    "9:16": {"draft": (480, 832), "balanced": (576, 1024), "hero": (720, 1280)},
    "21:9": {"draft": (960, 416), "balanced": (1152, 480), "hero": (1344, 576)},
    "1:1": {"draft": (640, 640), "balanced": (768, 768), "hero": (960, 960)},
}
_TARGET_RES_DIMS: dict[str, dict[str, tuple[int, int]]] = {
    "16:9": {"480p": (832, 480), "720p": (1280, 720), "768p": (1344, 768), "1080p": (1920, 1080), "4k": (3840, 2160)},
    "9:16": {"480p": (480, 832), "720p": (720, 1280), "768p": (768, 1344), "1080p": (1080, 1920), "4k": (2160, 3840)},
    "21:9": {"480p": (960, 416), "720p": (1344, 576), "768p": (1344, 576), "1080p": (2520, 1080), "4k": (3840, 1648)},
    "1:1": {"480p": (640, 640), "720p": (768, 768), "768p": (768, 768), "1080p": (1080, 1080), "4k": (2160, 2160)},
}
_VALID_RESOLUTIONS = ("480p", "720p", "768p", "1080p", "4k")
_VALID_UPSCALERS = ("auto", "seedvr2", "real_cugan")
_VALID_STEPS = (4, 8, 12)


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _extract_string_list(raw: Any) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, Mapping):
            for key in ("term", "pattern", "phrase", "name", "id"):
                val = str(item.get(key) or "").strip()
                if val:
                    out.append(val)
                    break
    return out


def _dedupe_lower_preserving(items: Sequence[str]) -> tuple[str, ...]:
    seen, out = set(), []
    for item in items:
        norm = item.strip()
        if norm and norm.lower() not in seen:
            seen.add(norm.lower())
            out.append(norm)
    return tuple(out)


def load_taste_cliche_rules(rules_path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    merged = json.loads(json.dumps(BUILTIN_TASTE_CLICHE_RULES, ensure_ascii=False, allow_nan=False))
    target = Path(rules_path) if rules_path is not None else DEFAULT_TASTE_RULES_PATH
    if not target.is_file():
        return merged, "builtin_defaults"
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except (OSError, ValueError, TypeError):
        return merged, "builtin_defaults"
    if not isinstance(loaded, dict):
        return merged, "builtin_defaults"

    extra_cliches: list[str] = []
    for key in ("cliche_blacklist", "anti_slop_cliches", "banned_tropes", "banned_cliches", "ai_slop_terms", "slop_patterns"):
        extra_cliches.extend(_extract_string_list(loaded.get(key)))
    if isinstance(loaded.get("anti_slop"), Mapping):
        for subk in ("cliche_blacklist", "banned_tropes", "forbidden_terms", "terms"):
            extra_cliches.extend(_extract_string_list(loaded["anti_slop"].get(subk)))
    if isinstance(loaded.get("anti_slop_cliche_blacklist"), Mapping):
        asb = loaded["anti_slop_cliche_blacklist"]
        extra_cliches.extend(_extract_string_list(asb.get("visual_tokens")))
        extra_cliches.extend(_extract_string_list(asb.get("narrative_patterns_zh")))
    merged["cliche_blacklist"] = list(_dedupe_lower_preserving([*merged["cliche_blacklist"], *extra_cliches]))

    extra_plastic: list[str] = []
    for key in ("forbidden_ai_plastic_terms", "plastic_terms"):
        extra_plastic.extend(_extract_string_list(loaded.get(key)))
    if extra_plastic:
        merged["forbidden_ai_plastic_terms"] = list(_dedupe_lower_preserving([*merged["forbidden_ai_plastic_terms"], *extra_plastic]))

    for section_key in ("viral_hook_defaults", "contest_optical_defaults", "exposure_safety"):
        if isinstance(loaded.get(section_key), Mapping):
            merged[section_key].update(loaded[section_key])
    viral_alias = loaded.get("viral_hook") or loaded.get("viral_spec") or loaded.get("viral_hook_retention_specs")
    if isinstance(viral_alias, Mapping):
        if "interrupt_window_s" in viral_alias:
            merged["viral_hook_defaults"]["interrupt_window_s"] = viral_alias["interrupt_window_s"]
        elif "hook_window_s" in viral_alias:
            merged["viral_hook_defaults"]["interrupt_window_s"] = viral_alias["hook_window_s"]
        if "escalation_twist_ratio" in viral_alias:
            merged["viral_hook_defaults"]["escalation_twist_ratio"] = viral_alias["escalation_twist_ratio"]
        elif isinstance(viral_alias.get("twist_window_ratio"), Sequence) and len(viral_alias["twist_window_ratio"]) >= 2:
            merged["viral_hook_defaults"]["escalation_twist_ratio"] = float(viral_alias["twist_window_ratio"][0])
    critic_alias = loaded.get("critic_thresholds")
    if isinstance(critic_alias, Mapping):
        luma_rng = critic_alias.get("daylight_mean_luma_range")
        if isinstance(luma_rng, Sequence) and len(luma_rng) == 2:
            merged["exposure_safety"]["max_border_luma"] = float(luma_rng[1])
    contest_alias = loaded.get("world_render_contest") or loaded.get("contest_primitives")
    if isinstance(contest_alias, Mapping):
        focals = contest_alias.get("nonstandard_focals_mm") or contest_alias.get("focal_lengths_mm")
        if isinstance(focals, Sequence) and not isinstance(focals, (str, bytes)):
            clean_focals = [int(x) for x in focals if isinstance(x, (int, float)) and 10 <= int(x) <= 200]
            if clean_focals:
                merged["contest_optical_defaults"]["nonstandard_focals_mm"] = clean_focals
    merged["rules_id"] = str(loaded.get("rules_id") or merged["rules_id"])
    return merged, "config/taste_cliche_rules.json"
