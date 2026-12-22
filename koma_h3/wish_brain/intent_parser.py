"""Intent parser converting natural-language wishes into structured WishSpec constraints.

Pure CPU stdlib (zero torch imports). Loads config/taste_cliche_rules.json when present
and falls back cleanly to well-typed built-in defaults if not yet created.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from koma_h3.wish_brain.motion_lexicon import match_wish_motion_terms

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
        "cyberpunk",
        "neon rain",
        "neon city",
        "neon lights",
        "neon",
        "unreal engine",
        "octane render",
        "8k clean render",
        "8k masterpiece",
        "photorealistic cinema",
        "hyperrealistic",
        "glossy plastic skin",
        "plastic skin",
        "centered symmetry portrait",
        "generic lens flare",
        "slow motion walk in rain",
        "glowing floating particles everywhere",
        "glitch ui",
        "volumetric god rays spam",
        "hologram ui",
        "赛博朋克",
        "霓虹雨夜",
        "霓虹灯",
        "塑料感皮肤",
        "慢动作淋雨",
        "光斑满天飞",
        "炫光特效",
        "眼神突然变冷",
        "嘴角勾起",
        "空气仿佛凝固",
        "机械音念白",
        "模板化逆袭",
        "cyberpunk-neon",
        "neonregen",
        "plastik-haut",
        "glänzende plastikhaut",
        "zeitlupe im regen",
        "klischee-twist",
        "holo-ui",
        "lens-flare-gewitter",
        "ki-look",
        "glatter 3d-look",
        "symmetrisches porträt",
        "サイバーパンク",
        "ネオンの雨",
        "ネオン街",
        "プラスチック肌",
        "スローモーション",
        "光の粒が舞う",
        "テカテカした肌",
        "量産型aiアニメ",
        "ai感",
        "テンプレート展開",
        "ロボット棒読み",
        "左右対称ポートレート",
    ],
    "forbidden_ai_plastic_terms": [
        "cyberpunk",
        "neon",
        "8k clean render",
        "photorealistic cinema",
        "unreal engine",
        "octane render",
        "glitch ui",
        "plastic skin",
        "glossy 3d render",
        "hyperrealistic",
    ],
    "viral_hook_defaults": {
        "interrupt_window_s": [0.0, 2.5],
        "escalation_twist_ratio": 0.62,
        "replay_anchor_required": True,
        "hook_mechanic": "visual_audio_pattern_interrupt",
    },
    "contest_optical_defaults": {
        "nonstandard_focals_mm": [21, 24, 28, 40, 65, 90],
        "default_focal_mm": 28,
        "asymmetric_framing": True,
        "match_cut_transition": True,
        "cel_flat_optics": True,
        "cadence_modes": ["on-2s", "on-3s"],
    },
    "exposure_safety": {
        "max_border_luma": 215.0,
        "forbid_dark_vignette_neg_prompt": True,
        "safe_negative_prompt": "blurry deformed hands, extra fingers, duplicate mole, flipped hairclip, plastic 3d shading, washed out haze, static frozen frames, watermark, subtitle text",
    },
}

_VIRAL_RE = re.compile(
    r"爆款|完播|留存|抓人|上热门|破圈|viral|hook|retention|tiktok|douyin"
    r"|kurzfilm-hit|reichweite|fesselnd|aufmerksamkeit|reels?|shorts?"
    r"|バズ|伸びる|完走|離脱しない|引き込む|ショート",
    re.IGNORECASE,
)
_CONTEST_RE = re.compile(
    r"世界渲染大赛|渲染大赛|创新|原创|获奖|电影节|实验短片|参赛|大奖|contest|award|innovat|festival"
    r"|render-wettbewerb|wettbewerb|innovativ|original|preisgekrönt|kurzfilmpreis|experimental"
    r"|レンダリング大会|コンテスト|革新的|独創的|受賞|映画祭|実験アニメ|イノベーション",
    re.IGNORECASE,
)
_ZERO_AI_RE = re.compile(
    r"无\s*AI\s*味|零\s*AI\s*味|去\s*AI\s*味|反\s*AI|没有\s*AI\s*味|zero[\s-]*ai|no[\s-]*ai|anti[\s-]*slop"
    r"|ohne\s*ki[\s-]*(?:look|stil|anmutung|ästhetik|geschmack)?|kein\s*ki[\s-]*look|anti[\s-]*ki|ohne\s*ai[\s-]*look"
    r"|ai感\s*(?:なし|ゼロ|無し)|ai臭\s*(?:なし|ゼロ|無し)|aiっぽさ\s*(?:なし|ゼロ|無し)|脱ai|非ai感",
    re.IGNORECASE,
)
_ANIME_RE = re.compile(
    r"日漫|动画|动漫|赛璐璐|二次元|作画|番剧|anime|cel\b|sakuga"
    r"|cel[\s-]*anime|zeichentrick|2d[\s-]*anime|japanischer?\s+anime|handgezeichnet"
    r"|セルアニメ|アニメ|手描き|日本アニメ",
    re.IGNORECASE,
)
_DIALOGUE_RE = re.compile(
    r"对话|台词|独白|吵架|告白|对峙|念白|dialogue|whisper|voice"
    r"|dialog|gespräch|monolog|flüstern|stimme|unterhaltung|streit"
    r"|会話|セリフ|台詞|囁き|掛け合い|口論",
    re.IGNORECASE,
)
_ACTION_RE = re.compile(
    r"追逐|打斗|奔跑|反转|跳跃|动作|action|chase|impact"
    r"|verfolgung|rennen|kampf|sprung|dynamisch"
    r"|アクション|疾走|追跡|バトル|跳躍",
    re.IGNORECASE,
)
_MYSTERY_RE = re.compile(
    r"悬疑|谜|真相|秘密|雨夜|反转|mystery|twist|suspense"
    r"|rätsel|spannung|wendung|regennacht|geheimnis|krimi"
    r"|ミステリー|サスペンス|謎|どんでん返し|秘密|雨の夜",
    re.IGNORECASE,
)
_RAIN_DEMO_WISH_RE = re.compile(
    r"雨夜|雨伞|撑伞|站台|走廊|rain(?:y)?\s*station|regenbahnhof|雨駅|雨の駅",
    re.IGNORECASE,
)

_DURATION_MIN_SEC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:分(?:钟)?|min(?:ute[ns]?)?|m)\s*(?:(\d+(?:\.\d+)?)\s*(?:秒|sek(?:unde[n]?)?|sec(?:ond)?s?|s)?)?",
    re.IGNORECASE,
)
_DURATION_SEC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:秒|(?:sek(?:unde[n]?)?\.?|sec(?:ond)?s?|s)\b)",
    re.IGNORECASE,
)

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


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def align_h3_frames(frame_count: int) -> int:
    """Snap frame count to MiniMax-H3's native 17k + 5 grid at 24fps (minimum 5)."""
    n = max(5, int(round(frame_count)))
    k = max(0, int(round((n - 5) / 17.0)))
    return 17 * k + 5


def _extract_string_list(raw: Any) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    out: list[str] = []
    for item in raw:
        if isinstance(item, str):
            val = item.strip()
            if val:
                out.append(val)
        elif isinstance(item, Mapping):
            for key in ("term", "pattern", "phrase", "name", "id"):
                val = str(item.get(key) or "").strip()
                if val:
                    out.append(val)
                    break
    return out


def _dedupe_lower_preserving(items: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.strip()
        key = norm.lower()
        if not norm or key in seen:
            continue
        seen.add(key)
        out.append(norm)
    return tuple(out)


def load_taste_cliche_rules(rules_path: Path | str | None = None) -> tuple[dict[str, Any], str]:
    """Load config/taste_cliche_rules.json if present, overlaying built-in defaults safely."""
    merged = json.loads(json.dumps(BUILTIN_TASTE_CLICHE_RULES, ensure_ascii=False, allow_nan=False))
    target = Path(rules_path) if rules_path is not None else DEFAULT_TASTE_RULES_PATH
    if not target.is_file():
        return merged, "builtin_defaults"

    try:
        loaded = json.loads(target.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except Exception:
        return merged, "builtin_defaults"

    if not isinstance(loaded, dict):
        return merged, "builtin_defaults"

    # Accept flexible key naming from concurrently authored taste_cliche_rules.json.
    extra_cliches: list[str] = []
    for key in (
        "cliche_blacklist",
        "anti_slop_cliches",
        "banned_tropes",
        "banned_cliches",
        "ai_slop_terms",
        "slop_patterns",
    ):
        extra_cliches.extend(_extract_string_list(loaded.get(key)))
    if isinstance(loaded.get("anti_slop"), Mapping):
        for subk in ("cliche_blacklist", "banned_tropes", "forbidden_terms", "terms"):
            extra_cliches.extend(_extract_string_list(loaded["anti_slop"].get(subk)))
    if isinstance(loaded.get("anti_slop_cliche_blacklist"), Mapping):
        asb = loaded["anti_slop_cliche_blacklist"]
        extra_cliches.extend(_extract_string_list(asb.get("visual_tokens")))
        extra_cliches.extend(_extract_string_list(asb.get("narrative_patterns_zh")))
    merged["cliche_blacklist"] = list(
        _dedupe_lower_preserving([*merged["cliche_blacklist"], *extra_cliches])
    )

    extra_plastic: list[str] = []
    for key in ("forbidden_ai_plastic_terms", "plastic_terms"):
        extra_plastic.extend(_extract_string_list(loaded.get(key)))
    if extra_plastic:
        merged["forbidden_ai_plastic_terms"] = list(
            _dedupe_lower_preserving([*merged["forbidden_ai_plastic_terms"], *extra_plastic])
        )

    for section_key in ("viral_hook_defaults", "contest_optical_defaults", "exposure_safety"):
        candidate = loaded.get(section_key)
        if isinstance(candidate, Mapping):
            merged[section_key].update(candidate)

    # Also read concise viral/contest/critic nested aliases from config/taste_cliche_rules.json.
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


@dataclass(frozen=True)
class HookSpec:
    """Viral retention and 0-2.5s interrupt hook engineering spec."""

    interrupt_window_s: tuple[float, float]
    hook_mechanic: str
    escalation_twist_ratio: float
    replay_anchor_required: bool
    loop_seam_hint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "interrupt_window_s": [round(self.interrupt_window_s[0], 3), round(self.interrupt_window_s[1], 3)],
            "hook_mechanic": self.hook_mechanic,
            "escalation_twist_ratio": round(self.escalation_twist_ratio, 4),
            "replay_anchor_required": self.replay_anchor_required,
            "loop_seam_hint": self.loop_seam_hint,
        }


@dataclass(frozen=True)
class OpticalCraftSpec:
    """Cinematography, anime cel optics, cadence, and exposure guardrails."""

    unique_physical_concept: bool
    asymmetric_framing: bool
    focal_length_mm: int
    allowed_nonstandard_focals_mm: tuple[int, ...]
    match_cut_transition: bool
    cel_flat_optics: bool
    cadence_modes: tuple[str, ...]
    forbidden_ai_plastic_terms: tuple[str, ...]
    max_border_luma: float
    forbid_dark_vignette_neg_prompt: bool
    safe_negative_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "unique_physical_concept": self.unique_physical_concept,
            "asymmetric_framing": self.asymmetric_framing,
            "focal_length_mm": self.focal_length_mm,
            "allowed_nonstandard_focals_mm": list(self.allowed_nonstandard_focals_mm),
            "match_cut_transition": self.match_cut_transition,
            "cel_flat_optics": self.cel_flat_optics,
            "cadence_modes": list(self.cadence_modes),
            "forbidden_ai_plastic_terms": list(self.forbidden_ai_plastic_terms),
            "max_border_luma": round(self.max_border_luma, 2),
            "forbid_dark_vignette_neg_prompt": self.forbid_dark_vignette_neg_prompt,
            "safe_negative_prompt": self.safe_negative_prompt,
        }


_TARGET_RES_DIMS: dict[str, dict[str, tuple[int, int]]] = {
    "16:9": {
        "480p": (832, 480),
        "720p": (1280, 720),
        "768p": (1344, 768),
        "1080p": (1920, 1080),
        "4k": (3840, 2160),
    },
    "9:16": {
        "480p": (480, 832),
        "720p": (720, 1280),
        "768p": (768, 1344),
        "1080p": (1080, 1920),
        "4k": (2160, 3840),
    },
    "21:9": {
        "480p": (960, 416),
        "720p": (1344, 576),
        "768p": (1344, 576),
        "1080p": (2520, 1080),
        "4k": (3840, 1648),
    },
    "1:1": {
        "480p": (640, 640),
        "720p": (768, 768),
        "768p": (768, 768),
        "1080p": (1080, 1080),
        "4k": (2160, 2160),
    },
}

_VALID_RESOLUTIONS = ("480p", "720p", "768p", "1080p", "4k")
_VALID_UPSCALERS = ("auto", "seedvr2", "real_cugan")
_VALID_STEPS = (4, 8, 12)


@dataclass(frozen=True)
class WishSpec:
    """Structured engineering specification compiled from a natural-language wish."""

    raw_wish: str
    style: str
    aspect: str
    width: int
    height: int
    duration_s: float
    quality: str
    voice: str
    platform: str
    cast_ids: tuple[str, ...]
    intent_flags: dict[str, bool] = field(default_factory=dict)
    hook_spec: HookSpec | None = None
    optical_spec: OpticalCraftSpec | None = None
    cliche_blacklist: tuple[str, ...] = ()
    target_block_count: int = 4
    target_block_frames: tuple[int, ...] = ()
    target_block_durations_s: tuple[float, ...] = ()
    taste_rules_source: str = "builtin_defaults"
    taste_rules_id: str = "builtin_taste_cliche_rules_v1"
    resolution: str = "720p"
    target_width: int = 1280
    target_height: int = 720
    upscaler: str = "auto"
    steps: int = 8
    block_count_override: int | None = None
    backend: str = "auto"
    apache_only: bool = False
    detected_language: str = "en"
    resolved_motion_terms: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_wish": self.raw_wish,
            "style": self.style,
            "aspect": self.aspect,
            "width": self.width,
            "height": self.height,
            "target_width": self.target_width,
            "target_height": self.target_height,
            "resolution": self.resolution,
            "upscaler": self.upscaler,
            "steps": self.steps,
            "block_count_override": self.block_count_override,
            "backend": self.backend,
            "apache_only": self.apache_only,
            "detected_language": self.detected_language,
            "resolved_motion_terms": [dict(t) for t in self.resolved_motion_terms],
            "duration_s": round(self.duration_s, 3),
            "quality": self.quality,
            "voice": self.voice,
            "platform": self.platform,
            "cast_ids": list(self.cast_ids),
            "intent_flags": dict(self.intent_flags),
            "hook_spec": self.hook_spec.to_dict() if self.hook_spec is not None else None,
            "optical_spec": self.optical_spec.to_dict() if self.optical_spec is not None else None,
            "cliche_blacklist": list(self.cliche_blacklist),
            "target_block_count": self.target_block_count,
            "target_block_frames": list(self.target_block_frames),
            "target_block_durations_s": [round(x, 3) for x in self.target_block_durations_s],
            "taste_rules_source": self.taste_rules_source,
            "taste_rules_id": self.taste_rules_id,
        }


def _parse_duration_seconds(wish: str, explicit_duration: str | float | int | None) -> float:
    if explicit_duration is not None and str(explicit_duration).strip().lower() not in ("", "auto", "none"):
        val = float(explicit_duration)
        return max(5.0, min(120.0, val))

    m_min = _DURATION_MIN_SEC_RE.search(wish)
    if m_min:
        mins = float(m_min.group(1))
        secs = float(m_min.group(2)) if m_min.group(2) else 0.0
        return max(5.0, min(120.0, mins * 60.0 + secs))

    m_sec = _DURATION_SEC_RE.search(wish)
    if m_sec:
        return max(5.0, min(120.0, float(m_sec.group(1))))

    if _VIRAL_RE.search(wish):
        return 32.0
    if _CONTEST_RE.search(wish):
        return 40.0
    return 30.0


def plan_narrative_blocks(
    duration_s: float,
    *,
    block_count_override: int | None = None,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Partition total duration into 3-6 continuous 5-12s (17k+5 snapped) narrative blocks.

    When `block_count_override` is explicitly supplied (e.g. `--blocks 1` for a live smoke),
    respect that exact block count while still snapping every block to `17k + 5` at 24fps.
    """
    dur = max(5.0, min(72.0, float(duration_s)))
    if block_count_override is not None:
        n_blocks = max(1, min(MAX_NARRATIVE_BLOCKS, int(block_count_override)))
        if n_blocks == 1:
            single_f = align_h3_frames(int(round(min(dur, MAX_BLOCK_SECONDS) * FPS_H3)))
            single_f = max(124, min(277, single_f))
            return (single_f,), (round(single_f / FPS_H3, 3),)
    elif dur < 15.0:
        n_blocks = 1 if dur <= MAX_BLOCK_SECONDS else 2
    else:
        # Target ~8.0s continuous narrative blocks (always 3..6 blocks for 15..72s).
        n_blocks = max(MIN_NARRATIVE_BLOCKS, min(MAX_NARRATIVE_BLOCKS, int(round(dur / 8.0))))
        while dur / n_blocks < MIN_BLOCK_SECONDS and n_blocks > MIN_NARRATIVE_BLOCKS:
            n_blocks -= 1
        while dur / n_blocks > MAX_BLOCK_SECONDS and n_blocks < MAX_NARRATIVE_BLOCKS:
            n_blocks += 1

    raw_per_block = dur / n_blocks
    min_frames = 124  # 17*7 + 5 = 5.167s
    max_frames = 277  # 17*16 + 5 = 11.542s

    frames: list[int] = []
    remaining_target_f = dur * FPS_H3
    for i in range(n_blocks):
        left = n_blocks - i
        ideal_f = remaining_target_f / left
        snapped = align_h3_frames(int(round(ideal_f)))
        snapped = max(min_frames, min(max_frames, snapped))
        frames.append(snapped)
        remaining_target_f -= snapped

    # Keep total close to target via single-step 17-frame adjustments inside [124, 277].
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

    if block_count_override is None and dur >= 15.0:
        assert MIN_NARRATIVE_BLOCKS <= len(frames) <= MAX_NARRATIVE_BLOCKS
        for f in frames:
            assert (f - 5) % 17 == 0 and MIN_BLOCK_SECONDS <= f / FPS_H3 <= MAX_BLOCK_SECONDS

    durations = tuple(round(f / FPS_H3, 3) for f in frames)
    _ = raw_per_block
    return tuple(frames), durations


_SINGLE_CJK_PRE = r"(?:^|[\s，,。、：:；;！？!?（）()【】「」\"'和与跟让把被对向给])"
_SINGLE_CJK_POST = r"(?:$|[\s，,。、：:；;！？!?（）()【】「」\"'和与跟对说问看听笑叹道同学的])"


def _alias_matches_wish(wish: str, alias: str) -> bool:
    if alias.isascii():
        return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(alias)}(?![A-Za-z0-9_])", wish, re.IGNORECASE))
    if len(alias) == 1 and "\u4e00" <= alias <= "\u9fff":
        return bool(re.search(rf"{_SINGLE_CJK_PRE}{re.escape(alias)}{_SINGLE_CJK_POST}", wish))
    return alias.lower() in wish.lower()


def _parse_cast_ids(wish: str, explicit_cast: str | Sequence[str] | None) -> tuple[str, ...]:
    found: list[str] = []
    if explicit_cast is not None and not (isinstance(explicit_cast, str) and explicit_cast.strip().lower() in ("", "auto", "none")):
        if isinstance(explicit_cast, str):
            raw_items = [x.strip() for x in re.split(r"[,;\s]+", explicit_cast) if x.strip()]
        else:
            raw_items = [str(x).strip() for x in explicit_cast if str(x).strip()]
        found.extend(raw_items)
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
    if _CONTEST_RE.search(wish):
        return "contest"
    if re.search(r"b站|bilibili|横屏|querformat|横画面", wish, re.IGNORECASE):
        return "bilibili"
    return "general"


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
    if platform in ("douyin", "xiaohongshu", "tiktok"):
        return "9:16"
    return "16:9"


def _normalize_style(style: str, is_anime: bool, is_contest: bool) -> str:
    st = str(style or "auto").strip().lower()
    if st not in ("", "auto"):
        return st
    if is_anime:
        return "anime_cel"
    if is_contest:
        return "stylized_2d_film"
    return "anime_cel"


def _normalize_quality(quality: str, is_contest: bool) -> str:
    q = str(quality or "auto").strip().lower()
    if q in ("draft", "balanced", "hero"):
        return q
    return "hero" if is_contest else "balanced"


def _normalize_voice(voice: str, is_dialogue_heavy: bool, is_viral: bool) -> str:
    v = str(voice or "auto").strip().lower()
    if v not in ("", "auto"):
        return v
    if is_dialogue_heavy or is_viral:
        return "expressive_tts"
    return "auto"


def _normalize_resolution(wish: str, resolution: str, quality: str) -> str:
    res = str(resolution or "auto").strip().lower()
    if res in _VALID_RESOLUTIONS:
        return res
    if re.search(r"(?<![A-Za-z0-9])4k(?![A-Za-z0-9])|2160p|超清|ultra[\s-]?hd|超高精細", wish, re.IGNORECASE):
        return "4k"
    if re.search(r"(?<![A-Za-z0-9])1080p(?![A-Za-z0-9])|全高清|voll[\s-]?hd|full[\s-]?hd|フルhd", wish, re.IGNORECASE):
        return "1080p"
    if re.search(r"(?<![A-Za-z0-9])768p(?![A-Za-z0-9])", wish, re.IGNORECASE):
        return "768p"
    if re.search(r"(?<![A-Za-z0-9])720p(?![A-Za-z0-9])", wish, re.IGNORECASE):
        return "720p"
    if re.search(r"(?<![A-Za-z0-9])480p(?![A-Za-z0-9])", wish, re.IGNORECASE):
        return "480p"
    if quality == "draft":
        return "480p"
    return "720p"


def _detect_language(wish: str) -> str:
    if re.search(r"[\u3040-\u30ff]", wish):
        return "ja"
    if re.search(r"[äöüßÄÖÜ]|\b(?:sekunden?|minuten?|ohne|kurzfilm|hochformat|querformat|regennacht|wettbewerb|zeichentrick)\b", wish, re.IGNORECASE):
        return "de"
    if re.search(r"[\u4e00-\u9fff]", wish):
        return "zh"
    return "en"


def _normalize_upscaler(upscaler: str) -> str:
    val = str(upscaler or "auto").strip().lower()
    if val in _VALID_UPSCALERS:
        return val
    raise ValueError(f"Unsupported upscaler '{upscaler}'. Expected one of {_VALID_UPSCALERS}.")


def _normalize_steps(steps: str | int | None, quality: str) -> int:
    if steps is not None and str(steps).strip().lower() not in ("", "auto", "none"):
        val = int(steps)
        if val not in _VALID_STEPS:
            raise ValueError(f"Unsupported steps={val}. Expected one of {_VALID_STEPS}.")
        return val
    return 4 if quality == "draft" else 8


def parse_wish(
    wish: str,
    *,
    style: str = "auto",
    aspect: str = "auto",
    duration_s: str | float | int | None = "auto",
    quality: str = "auto",
    voice: str = "auto",
    platform: str = "auto",
    cast: str | Sequence[str] | None = "auto",
    resolution: str = "auto",
    upscaler: str = "auto",
    steps: str | int | None = None,
    block_count_override: int | None = None,
    backend: str = "auto",
    apache_only: bool = False,
    rules_path: Path | str | None = None,
) -> WishSpec:
    """Parse a natural-language creative wish plus CLI switches into a WishSpec."""
    raw_wish = str(wish or "").strip()
    if not raw_wish:
        raise ValueError("Wish text must be non-empty.")

    rules, rules_src = load_taste_cliche_rules(rules_path)
    is_viral = bool(_VIRAL_RE.search(raw_wish))
    is_contest = bool(_CONTEST_RE.search(raw_wish))
    is_zero_ai = bool(_ZERO_AI_RE.search(raw_wish))
    is_anime = bool(_ANIME_RE.search(raw_wish)) or str(style).lower() in ("anime", "anime_cel", "jp_anime")
    is_dialogue = bool(_DIALOGUE_RE.search(raw_wish))
    is_action = bool(_ACTION_RE.search(raw_wish))
    is_mystery = bool(_MYSTERY_RE.search(raw_wish))

    resolved_platform = _normalize_platform(raw_wish, platform)
    if resolved_platform == "contest":
        is_contest = True

    resolved_aspect = _normalize_aspect(raw_wish, aspect, resolved_platform)
    resolved_quality = _normalize_quality(quality, is_contest)
    resolved_style = _normalize_style(style, is_anime, is_contest)
    resolved_voice = _normalize_voice(voice, is_dialogue, is_viral)
    resolved_resolution = _normalize_resolution(raw_wish, resolution, resolved_quality)
    resolved_upscaler = _normalize_upscaler(upscaler)
    resolved_steps = _normalize_steps(steps, resolved_quality)
    resolved_duration = _parse_duration_seconds(raw_wish, duration_s)
    if block_count_override == 1 and (duration_s is None or str(duration_s).strip().lower() in ("", "auto", "none")):
        # Single-block explicit override defaults to a crisp 5.17s..8.0s beat if duration omitted.
        resolved_duration = min(resolved_duration, 8.0)
    resolved_cast = _parse_cast_ids(raw_wish, cast)

    base_dims = _ASPECT_DIMS[resolved_aspect][resolved_quality]
    target_dims = _TARGET_RES_DIMS[resolved_aspect][resolved_resolution]
    # Keep H3 native base width/height in safe <=1280x768 envelope when targeting 1080p/4k.
    if resolved_resolution in ("480p", "720p", "768p") and str(resolution).strip().lower() not in ("", "auto"):
        dims = target_dims
    else:
        dims = base_dims
    block_frames, block_durations = plan_narrative_blocks(
        resolved_duration,
        block_count_override=block_count_override,
    )

    viral_cfg = rules["viral_hook_defaults"]
    win = viral_cfg.get("interrupt_window_s") or [0.0, 2.5]
    hook_spec: HookSpec | None = None
    if is_viral:
        hook_spec = HookSpec(
            interrupt_window_s=(float(win[0]), float(win[1])),
            hook_mechanic=str(viral_cfg.get("hook_mechanic") or "visual_audio_pattern_interrupt"),
            escalation_twist_ratio=float(viral_cfg.get("escalation_twist_ratio", 0.62)),
            replay_anchor_required=bool(viral_cfg.get("replay_anchor_required", True)),
            loop_seam_hint="closing beat mirrors opening physical anomaly at inverted camera scale",
        )

    opt_cfg = rules["contest_optical_defaults"]
    exp_cfg = rules["exposure_safety"]
    nonstd_focals = tuple(int(x) for x in (opt_cfg.get("nonstandard_focals_mm") or [21, 24, 28, 40, 65, 90]))
    if is_contest:
        chosen_focal = int(opt_cfg.get("default_focal_mm") or nonstd_focals[0])
    elif is_mystery or is_dialogue:
        chosen_focal = 65 if 65 in nonstd_focals else nonstd_focals[-1]
    elif is_anime:
        chosen_focal = 40 if 40 in nonstd_focals else 35
    else:
        chosen_focal = 35

    cel_flat = is_zero_ai or is_anime or resolved_style in ("anime_cel", "stylized_2d_film")
    cadence = tuple(str(x) for x in (opt_cfg.get("cadence_modes") or ["on-2s", "on-3s"])) if cel_flat else ("on-1s", "on-2s")
    plastic_terms = tuple(str(x) for x in rules["forbidden_ai_plastic_terms"])
    cliche_terms = tuple(str(x) for x in rules["cliche_blacklist"]) if (is_zero_ai or is_contest or is_anime) else tuple(str(x) for x in rules["cliche_blacklist"][:12])

    optical_spec = OpticalCraftSpec(
        unique_physical_concept=is_contest or is_zero_ai,
        asymmetric_framing=is_contest or is_zero_ai or is_anime,
        focal_length_mm=chosen_focal,
        allowed_nonstandard_focals_mm=nonstd_focals,
        match_cut_transition=is_contest or is_viral,
        cel_flat_optics=cel_flat,
        cadence_modes=cadence,
        forbidden_ai_plastic_terms=plastic_terms,
        max_border_luma=float(exp_cfg.get("max_border_luma", 215.0)),
        forbid_dark_vignette_neg_prompt=bool(exp_cfg.get("forbid_dark_vignette_neg_prompt", True)),
        safe_negative_prompt=str(exp_cfg.get("safe_negative_prompt") or BUILTIN_TASTE_CLICHE_RULES["exposure_safety"]["safe_negative_prompt"]),
    )

    intent_flags = {
        "viral": is_viral,
        "contest_innovation": is_contest,
        "zero_ai_slop": is_zero_ai,
        "jp_anime": is_anime,
        "dialogue_heavy": is_dialogue,
        "action_heavy": is_action,
        "mystery_twist": is_mystery,
    }
    motion_matches = match_wish_motion_terms(
        raw_wish,
        domain="neural_video",
        forbidden_terms=rules["forbidden_ai_plastic_terms"],
    )
    resolved_motion_terms = tuple(m.to_dict() for m in motion_matches)

    return WishSpec(
        raw_wish=raw_wish,
        style=resolved_style,
        aspect=resolved_aspect,
        width=dims[0],
        height=dims[1],
        duration_s=resolved_duration,
        quality=resolved_quality,
        voice=resolved_voice,
        platform=resolved_platform,
        cast_ids=resolved_cast,
        intent_flags=intent_flags,
        hook_spec=hook_spec,
        optical_spec=optical_spec,
        cliche_blacklist=cliche_terms,
        target_block_count=len(block_frames),
        target_block_frames=block_frames,
        target_block_durations_s=block_durations,
        taste_rules_source=rules_src,
        taste_rules_id=str(rules.get("rules_id") or "builtin_taste_cliche_rules_v1"),
        resolution=resolved_resolution,
        target_width=target_dims[0],
        target_height=target_dims[1],
        upscaler=resolved_upscaler,
        steps=resolved_steps,
        block_count_override=block_count_override,
        backend=str(backend or "auto").strip().lower(),
        apache_only=bool(apache_only),
        detected_language=_detect_language(raw_wish),
        resolved_motion_terms=resolved_motion_terms,
    )
