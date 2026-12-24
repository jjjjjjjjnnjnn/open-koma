# SPDX-License-Identifier: Apache-2.0
"""Static anime acting grammar data, GT reference targets & sakuga combat tags."""

from __future__ import annotations

import re
from typing import Any

REAL_ANIME_GT_TARGETS: dict[str, dict[str, Any]] = {
    "Hyouka": {
        "on1s_pct": 15.72, "on2s_pct": 59.68, "on3s_pct": 1.37, "tome_hold_pct": 20.27,
        "eff_dps": 11.36, "flat_region_pct": 87.20,
        "source_ref": "refstudy:sakuga_8703:caa56aec", "license_guard": "ideas_only_do_not_copy",
    },
    "Yofukashi": {
        "on1s_pct": 17.92, "on2s_pct": 4.58, "on3s_pct": 74.38, "tome_hold_pct": 0.0,
        "eff_dps": 10.89, "flat_region_pct": 89.06,
        "source_ref": "refstudy:sakuga_205058:7cd37cce", "license_guard": "ideas_only_do_not_copy",
    },
    "Watanare": {
        "on1s_pct": 34.06, "on2s_pct": 15.38, "on3s_pct": 16.02, "tome_hold_pct": 30.33,
        "median_shot_s": 2.5, "eff_dps": 11.65, "flat_region_pct": 90.97, "line_thickness_px": 2.11,
        "j_cut_pct": 39.53, "l_cut_pct": 46.90, "highlight_bloom_tokako": 0.05675,
        "source_ref": "refstudy:watanare_s01e01_full:s1p0ep01", "license_guard": "ideas_only_do_not_copy",
    },
    "BV1eCCtzfEnS": {
        "shot_count": 65, "median_shot_s": 1.33, "eff_dps": 13.36,
        "dynamic_range_db": 34.7, "silent_below_m45db_pct": 10.9,
        "source_ref": "bv1ecctzfens_forensics", "license_guard": "ideas_only_do_not_copy",
    },
    "BV1TsUHzjE4g": {
        "shot_count": 194, "median_shot_s": 2.0, "mean_shot_s": 2.83, "eff_dps": 6.79,
        "hold4plus_pct": 71.53, "dynamic_range_db": 20.61, "silent_below_m45db_pct": 2.24,
        "true_bimodal_bw_impact_frames": 2,
        "source_ref": "bv1tsuhzje4g_forensics", "license_guard": "ideas_only_do_not_copy",
    },
}

EFF_DPS_TARGET_BAND: tuple[float, float] = (10.9, 13.4)
ATOMIC_SUBSHOT_S_RANGE: tuple[float, float] = (1.3, 2.2)
MAX_UNBROKEN_AI_SHOT_S: float = 3.0

MICRO_ACTING_BEAT_LIBRARY: dict[str, dict[str, Any]] = {
    "eye_lead": {
        "frames_lead_range": [2, 4],
        "prompt_cue": "eye-lead timing (pupils dart toward target 2-4 frames before head turn begins)",
        "purpose": "Avoids stiff robotic head-plus-eye lockstep turning.",
    },
    "blink_bridge": {
        "frames_duration_range": [2, 3],
        "prompt_cue": "blink-bridge transition (crisp 2-3 frame lid close conceals head angle pivot)",
        "purpose": "Prevents melted intermediate face frames on turn transitions.",
    },
    "hair_lag": {
        "frames_lag_range": [2, 5],
        "prompt_cue": "hair-lag follow-through (asymmetric bangs and collar strand swing 2-5 frames after head stops)",
        "purpose": "Adds grounded inertia to limited-animation on-2s/on-3s holds.",
    },
    "prop_inertia": {
        "frames_lag_range": [2, 4],
        "prompt_cue": "prop inertia lag (handheld prop and sleeve follow body movement 2-4 frames behind with damped wrist settle)",
        "purpose": "Couples body weight to physical props rather than rigid CG attachment.",
    },
    "tokako_bokeh": {
        "bloom_ratio_hint": 0.05675,
        "prompt_cue": "restrained Tokako highlight bloom on crisp specular edge and soft background bokeh masking shot cut",
        "purpose": "Preserves crisp cel ink contour while lifting atmosphere without washed haze.",
    },
    "post_title_silence_stinger": {
        "silence_duration_s_range": [0.3, 0.6],
        "max_dbfs": -45.0,
        "prompt_cue": "0.45s dead-silence drop (<-45 dBFS) right before crisp inhaled gasp and macro close-up cut",
        "purpose": "Heightens perceived dynamic range and resets viewer attention.",
    },
}

# Sakuga combat anti-slop tags grounded in "稳准狠快" simultaneous exchange choreography.
COMBAT_CHOREOGRAPHY_TAGS: dict[str, str] = {
    "steady_stance": "稳 (grounded weight shift and planted footwork throughout contact)",
    "precise_target": "准 (clean anatomical trajectory connecting directly onto guard or target)",
    "decisive_force": "狠 (complete kinetic force chain transferring hip torque into recoil and debris)",
    "fast_simultaneous": "快 (simultaneous attack and defense overlapping within the same beat with zero turn-taking)",
    "counter_move_required": "mandatory opponent counter-move triggered inside the clash frame",
    "impact_frame_bw": "1-3 high-contrast monochrome Impact Frames (黑白闪) strictly on the apex hit frame",
    "smear_frame": "2D hand-drawn Smear frame stretching limb/weapon arc across rapid swing frames",
}

PAINTED_2D_ANTI_CGI_GUARD = (
    "hand-drawn flat 2D cel animation, painted matte 2D backgrounds, crisp colored-ink linework, "
    "limited-fps held-frame timing"
)
CLEAN_UNADORNED_SIGNAGE_GUARD = "unmarked matte walls and surfaces, blank unadorned signs, zero text, zero letters, zero logos"
DEFAULT_FORBIDDEN_STATIC_CAMERA_PHRASES: tuple[str, ...] = (
    "locked camera",
    "locked steady camera",
    "static tripod shot",
)
DEFAULT_KINETIC_MOTION_VERBS: tuple[str, ...] = (
    "push-in",
    "whip-pan",
    "snap-zoom",
    "dolly-track",
    "shoulder-shift",
    "lantern-sway",
)

VISIBLE_MICRO_ACTING_MAP: dict[str, dict[str, Any]] = {
    "happy": {"physical_cues": ("outer eye corners crinkle slightly", "cheeks lift while breath opens through relaxed lips", "shoulders drop 1cm into easy posture"), "reads_min_hold_s": 0.45, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "sad": {"physical_cues": ("inner brows angle gently upward", "gaze lowers toward hands or tabletop before slow blink", "exhale drops chest softly with slack fingers"), "reads_min_hold_s": 0.65, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "angry": {"physical_cues": ("brows press flat over narrowed pupils", "jaw muscles tighten and chin tucks 2 degrees", "knuckles grip prop firmly while breath clips short"), "reads_min_hold_s": 0.40, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "shocked": {"physical_cues": ("upper eyelids snap wide revealing iris margin", "torso locks crisp stillness on 2-frame hold after intake breath", "fingertips freeze mid-gesture before 0.3s settle"), "reads_min_hold_s": 0.35, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "nervous": {"physical_cues": ("pupils dart laterally twice while head stays still", "thumb rubs prop edge with shallow quick chest rise", "lips press flat then part for silent swallow"), "reads_min_hold_s": 0.50, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "calm": {"physical_cues": ("unclenched jaw with steady horizontal eye line", "slow rhythmic breath lifts collarbone ~2%", "unhurried blink every ~3.3s with grounded shoulders"), "reads_min_hold_s": 0.60, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
    "smug": {"physical_cues": ("one lip corner tilts up 2mm while brows stay level", "eyelids lower half-beat before chin lifts slightly", "fingers tap prop rim once with relaxed wrist"), "reads_min_hold_s": 0.50, "living_hold_bounds": {"breath_pct": 2.0, "blink_interval_s": 3.3, "snap_hold_frames": 2}},
}

_ABSTRACT_EMOTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("happy", re.compile(r"\bhappy\b|\bjoyful\b|开心|高兴|喜悦", re.IGNORECASE)),
    ("sad", re.compile(r"\bsad\b|\bdepressed\b|\bgrief\b|悲伤|难过|伤心", re.IGNORECASE)),
    ("angry", re.compile(r"\bangry\b|\bfurious\b|愤怒|生气", re.IGNORECASE)),
    ("shocked", re.compile(r"\bshocked\b|\bstunned\b|震惊|惊呆", re.IGNORECASE)),
    ("nervous", re.compile(r"\bnervous\b|\banxious\b|紧张|焦虑", re.IGNORECASE)),
    ("calm", re.compile(r"\bcalm\b|\bcomposed\b|平静|冷静", re.IGNORECASE)),
    ("smug", re.compile(r"\bsmug\b|\barrogant\b|得意|自鸣得意", re.IGNORECASE)),
)

_SOUNDSCAPE_SPEECH_RE = re.compile(
    r"(?:close[- ]?mic\s+)?(?:dry\s+)?(?:mandarin\s+|chinese\s+|japanese\s+|english\s+)?"
    r"(?:speech|dialogue|voiceover|voice\s*line|voice\s*level|narration|spoken\s+word(?:s)?|dry\s+voice|vocals?|talking|whisper(?:ed)?\s+line)"
    r"|true[- ]?peak|\bdBTP\b|\bdBFS\b|\bgasp(?:s|ing|ed)?\b|\binhale(?:d|s)?\b"
    r"|台词|对白|旁白|人声|念白|说话声|干声|喘气声|倒吸",
    re.IGNORECASE,
)
_STATIC_CAM_RE = re.compile(r"\b(?:static|locked(?:[- ]off)?|tripod|fixed|stationary|still\s+frame|ken\s*burns|2d\s*zoom)\b", re.IGNORECASE)
_DYNAMIC_CAM_RE = re.compile(r"\b(?:pan|tilt|track(?:ing)?|dolly|push[- ]?in|pull[- ]?back|follow|arc|crane|parallax|ots|handheld|whip)\b", re.IGNORECASE)
_ACTIVE_ACTION_RE = re.compile(r"\b(?:turn|step|walk|run|bow|reach|lift|open|close|glance|blink|nod|point|gesture|swing|pivot|react|lean|drop|catch|jump|twist)\b|转身|拱手|鞠躬|迈步|走|跑|挥|眨眼|抬头|低头|抬手|晃|摇", re.IGNORECASE)
_SECONDARY_MOTION_RE = re.compile(r"\b(?:hair|cloth|sleeve|hem|ribbon|lantern|flame|smoke|dust|wind|leaf|leaves|shadow|curtain|parallax|crowd|silhouette)\b|衣袖|下摆|发丝|丝带|灯笼|火苗|烟|尘|风|树叶|帘|屋顶|剪影", re.IGNORECASE)
_KEN_BURNS_SPOOF_RE = re.compile(r"\b(?:ken\s*burns|digital\s*zoom|slow\s*zoom\s*on\s*still)\b", re.IGNORECASE)
