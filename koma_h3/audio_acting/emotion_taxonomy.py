"""Canonical emotion taxonomy unifying acting buckets, arc smoothing, and prosody targets.

Apache-2.0. Pure stdlib. Every emotion in `ACTING_BUCKET_PROFILES`, `EMOTION_ARC_TARGETS`,
and `EMOTION_PROSODY_TARGETS` resolves to its exact expressive bucket without silently
downgrading dramatic lines to `"neutral"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class ActingBucket(str, Enum):
    """Canonical expressive acting buckets across routing, directing, and voice synthesis."""

    WHISPER_SLY = "whisper_sly"
    SHOCK_GASP = "shock_gasp"
    PANICKED_BURST = "panicked_burst"
    SMUG_TEASE = "smug_tease"
    ANGRY = "angry"
    JOY = "joy"
    SAD = "sad"
    EXCITED = "excited"
    TENDER = "tender"
    RESTRAINED_TENSION = "restrained_tension"
    DEADPAN = "deadpan"
    CALM = "calm"


@dataclass(frozen=True)
class ActingBucketProfile:
    """Bilingual multidimensional acting cue bundle for one canonical emotion bucket."""

    name: str
    nominal_arousal: float
    aliases: tuple[str, ...]
    energy_zh: str
    energy_en: str
    pitch_zh: str
    pitch_en: str
    breath_zh: str
    breath_en: str
    pace_zh: str
    pace_en: str
    intent_zh: str
    intent_en: str


@dataclass(frozen=True)
class EmotionSpec:
    """Unified arc + prosody specification for one named emotion."""

    name: str
    bucket: ActingBucket
    arousal: float
    intensity: float
    pace: float
    f0_iqr_bonus_st: float
    min_pause_ratio: float
    max_pause_ratio: float
    target_rms_dbfs: float


# Ordered by classification precedence (specific beats before broad fallbacks).
ACTING_BUCKET_PROFILES: tuple[ActingBucketProfile, ...] = (
    ActingBucketProfile(
        name=ActingBucket.WHISPER_SLY.value,
        nominal_arousal=0.24,
        aliases=("whisper_sly", "whisper", "hushed", "sly", "polite_sly", "sneaky", "conspirator", "secret", "extreme_whisper_tremble", "耳语", "低语", "悄声", "狡黠", "试探"),
        energy_zh="极近距离压低音量的耳语",
        energy_en="intimate hushed close-mic whisper energy",
        pitch_zh="音区轻收偏低并微带试探尾挑",
        pitch_en="pitch tucked lower with a sly questioning tail lift",
        breath_zh="轻柔贴耳气声且咬字灵巧",
        breath_en="silky airy breath with nimble crisp diction",
        pace_zh="语速舒缓从容，关键转折前留细微停顿",
        pace_en="unhurried conspiratorial pace with delicate micro-pauses",
        intent_zh="透出暗自得意又刻意套话的狡黠俏皮张力",
        intent_en="carrying sly amused mischief and secretive intent",
    ),
    ActingBucketProfile(
        name=ActingBucket.SHOCK_GASP.value,
        nominal_arousal=0.80,
        aliases=("shock_gasp", "shock", "gasp", "surprise", "startled", "astonished", "disbelief", "stunned", "震惊", "惊愕", "倒吸", "愣住"),
        energy_zh="起音猛然轻吸后能量骤抬",
        energy_en="sudden caught-breath onset snapping into lifted energy",
        pitch_zh="音高陡然上扬并短暂悬停",
        pitch_en="pitch surging upward and hovering in disbelief",
        breath_zh="气息短促外泄，咬字脆亮靠前",
        breath_en="brief startled breath release with bright crisp articulation",
        pace_zh="前拍抢快脱口，尾拍略顿留反差",
        pace_en="quick startled launch easing into a stunned beat",
        intent_zh="满是措手不及的惊愕与反差喜剧感",
        intent_en="bursting with genuine stunned shock and comic contrast",
    ),
    ActingBucketProfile(
        name=ActingBucket.PANICKED_BURST.value,
        nominal_arousal=0.94,
        aliases=("panicked_burst", "panic", "panicked", "urgent", "frantic", "alarmed", "flustered", "chaotic", "breakdown", "overlapping_interrupt", "慌张", "急促", "抓狂", "破防"),
        energy_zh="音量饱满靠前的急促爆发",
        energy_en="urgent high-energy forward burst",
        pitch_zh="音区显著上抬且带紧张起伏弹性",
        pitch_en="pitch lifted bright with agile breathless swings",
        breath_zh="气息偏紧连贯，短句重音干脆咬实",
        breath_en="tight eager breath punching sharp stressed syllables",
        pace_zh="语速明显加快且紧凑连贯",
        pace_en="brisk racing tempo with tightly chained phrasing",
        intent_zh="充满手忙脚乱的慌张与强烈戏剧张力",
        intent_en="charged with frantic flustered urgency and dramatic stakes",
    ),
    ActingBucketProfile(
        name=ActingBucket.SMUG_TEASE.value,
        nominal_arousal=0.58,
        aliases=("smug_tease", "smug", "tease", "teasing", "playful", "mock", "deadpan_triumph", "sarcastic", "ironic", "wry", "proud", "得意", "调侃", "揶揄", "嘲弄", "戏谑"),
        energy_zh="松弛稳当且略带扬气的轻快音量",
        energy_en="relaxed self-assured mid-high teasing volume",
        pitch_zh="音调先稳后挑，起伏灵动鲜活",
        pitch_en="pitch steadying before a knowing playful upward swoop",
        breath_zh="共鸣明亮圆润，吐字干脆利落",
        breath_en="bright rounded resonance with crisp nimble diction",
        pace_zh="节奏略带弹性拖拍，卡点俏皮精准",
        pace_en="buoyant rhythmic pace with cheeky timed lifts",
        intent_zh="字里行间透出看穿一切的得意与调侃笑意",
        intent_en="brimming with wry triumphant amusement and playful tease",
    ),
    ActingBucketProfile(
        name=ActingBucket.ANGRY.value,
        nominal_arousal=0.88,
        aliases=("angry_shout", "angry", "shout", "furious", "rage", "indignant", "fierce", "suppressed_anger", "怒", "吼", "生气", "暴躁"),
        energy_zh="厚实凝实且果断向前推送的音量",
        energy_en="forceful grounded chest-driven projection",
        pitch_zh="音区沉稳收紧后在重音处果断上顶",
        pitch_en="taut compressed register driving sharply onto peaks",
        breath_zh="起音硬朗饱满，气息有力收放",
        breath_en="firm decisive attacks with brisk controlled breath",
        pace_zh="语速紧凑锐利，句尾干脆刹住",
        pace_en="brisk biting tempo landing with crisp stops",
        intent_zh="充满直率炽热的怒意与戏剧压迫感",
        intent_en="fueled by blazing indignation and dramatic conviction",
    ),
    ActingBucketProfile(
        name=ActingBucket.JOY.value,
        nominal_arousal=0.72,
        aliases=("burst_laugh", "joy", "happy", "cheerful", "laugh", "delighted", "bright", "喜悦", "开心", "欢快", "笑"),
        energy_zh="明亮轻盈充满跃动感的音量",
        energy_en="bright sunlit buoyant projection",
        pitch_zh="音区开朗偏高且富有弹性跳跃",
        pitch_en="lifted springy pitch contour dancing across phrases",
        breath_zh="气息通畅舒展，咬字圆润带笑意",
        breath_en="easy smiling breath with crisp warm articulation",
        pace_zh="语速活泼轻快，句尾自然上扬",
        pace_en="lively cheerful pace finishing on warm lifts",
        intent_zh="洋溢真诚爽朗的喜悦与感染力",
        intent_en="radiating genuine delighted warmth and playful sparkle",
    ),
    ActingBucketProfile(
        name=ActingBucket.SAD.value,
        nominal_arousal=0.20,
        aliases=("sad", "grief", "sobbing", "crying", "melancholy", "sorrow", "vulnerable", "heartbreak", "weary", "tired", "难过", "伤心", "悲伤", "低落", "哽咽"),
        energy_zh="克制轻柔的内敛音量",
        energy_en="softened restrained intimate volume",
        pitch_zh="音区缓慢下沉且尾音轻坠",
        pitch_en="gently falling pitch contour with fragile endings",
        breath_zh="气息偏浅微颤，吐字松缓留余气",
        breath_en="delicate airy breath softening phrase edges",
        pace_zh="语速放慢并在句间留下绵长停顿",
        pace_en="unhurried lingering tempo resting in long pauses",
        intent_zh="饱含细腻沉静的酸楚与温柔眷恋",
        intent_en="carrying quiet heartfelt ache and tender reflection",
    ),
    ActingBucketProfile(
        name=ActingBucket.EXCITED.value,
        nominal_arousal=0.84,
        aliases=("excited", "thrilled", "enthusiastic", "hype", "eager", "manic", "curious_lift", "curious", "激动", "兴奋", "热血", "雀跃"),
        energy_zh="活力饱满一路上扬的明亮音量",
        energy_en="sparkling upbeat forward energy",
        pitch_zh="音区跃升跳跃感鲜明",
        pitch_en="animated rising pitch leaps full of momentum",
        breath_zh="气息充沛利落，咬字清晰鲜明",
        breath_en="buoyant energetic breath with vivid crisp diction",
        pace_zh="语速轻快紧凑，推进感强烈",
        pace_en="lively spirited tempo leaning eagerly forward",
        intent_zh="满怀按捺不住的雀跃与热切期待",
        intent_en="brimming with eager thrilled enthusiasm",
    ),
    ActingBucketProfile(
        name=ActingBucket.TENDER.value,
        nominal_arousal=0.30,
        aliases=("tender", "warm", "gentle", "comfort", "intimate", "affectionate", "soft_plea", "soft", "shy", "hesitant", "hesitat", "sheepish", "温柔", "轻声", "安慰", "害羞", "亲昵"),
        energy_zh="温润亲昵贴近耳畔的轻柔音量",
        energy_en="warm velvety close-mic softness",
        pitch_zh="音区柔和圆润且线条平缓",
        pitch_en="gentle rounded register with smooth melodic flow",
        breath_zh="气流匀称丝滑，尾音轻轻托住",
        breath_en="soothing steady breath cradling softly landed endings",
        pace_zh="语速从容慢稳，停顿自然温和",
        pace_en="unhurried gentle tempo with calm breathing room",
        intent_zh="洋溢真诚安抚的暖意与细腻关怀",
        intent_en="radiating affectionate reassurance and quiet warmth",
    ),
    ActingBucketProfile(
        name=ActingBucket.RESTRAINED_TENSION.value,
        nominal_arousal=0.56,
        aliases=("restrained_tension", "tension", "tense", "wary_alert", "guarded", "suspense", "anxious", "alert", "trembling", "quiet_resolve", "紧绷", "警惕", "悬疑", "紧张"),
        energy_zh="压住音量蓄势绷紧的克制能量",
        energy_en="taut controlled hush holding coiled energy",
        pitch_zh="音区低稳略紧，起伏精准收束",
        pitch_en="low steady tight register with taut inflection",
        breath_zh="呼吸浅而克制，辅音干脆利落",
        breath_en="alert shallow breath with crisp focused consonants",
        pace_zh="语速略缓，句首留出警觉短顿",
        pace_en="cautious measured pace opening with watchful micro-pauses",
        intent_zh="透出暗流涌动的警觉与悬疑张力",
        intent_en="steeped in watchful suspense and coiled tension",
    ),
    ActingBucketProfile(
        name=ActingBucket.DEADPAN.value,
        nominal_arousal=0.42,
        aliases=("deadpan", "wary_flat", "ironic_calm", "cold_irony", "flat", "dry", "stoic", "cool", "understated_drop", "冷淡", "面瘫", "平淡", "冷静", "无奈"),
        energy_zh="平稳凝练且收放利落的中等音量",
        energy_en="crisp level poised mid volume",
        pitch_zh="音高起伏收窄在精准小幅内",
        pitch_en="compact controlled pitch with minimal dry inflection",
        breath_zh="吐字干净利落，尾音平直干脆",
        breath_en="clean economical diction with neat clipped landings",
        pace_zh="语速稳健，停顿卡点精准冷峻",
        pace_en="dry unhurried timing with exact ironic pauses",
        intent_zh="以冷面反差烘托一本正经的幽默分寸",
        intent_en="delivering deadpan contrast and understated comedic wit",
    ),
    ActingBucketProfile(
        name=ActingBucket.CALM.value,
        nominal_arousal=0.38,
        aliases=("calm", "neutral", "conversational_steady", "measured", "composed", "attentive_quiet", "平静", "从容", "自然"),
        energy_zh="舒展平和的自然交谈音量",
        energy_en="balanced relaxed conversational volume",
        pitch_zh="音调随语义柔和自然起伏",
        pitch_en="organic gentle rise-and-fall matching natural meaning",
        breath_zh="气息平稳通畅，咬字轻松清晰",
        breath_en="steady easy breath with clear unforced diction",
        pace_zh="语速适中从容，句间带自然呼吸",
        pace_en="comfortable medium tempo with natural breathing gaps",
        intent_zh="透出松弛真诚的日常陪伴感",
        intent_en="conveying candid grounded everyday warmth",
    ),
)

PROFILES_BY_NAME: dict[str, ActingBucketProfile] = {p.name: p for p in ACTING_BUCKET_PROFILES}

HIGH_COMPLEXITY_EMOTIONS = frozenset({
    "grief", "sobbing", "crying", "burst_laugh", "manic",
    "angry_shout", "breakdown", "overlapping_interrupt", "extreme_whisper_tremble",
})

NUANCED_EMOTIONS = frozenset({
    "restrained_tension", "whisper", "sarcastic", "cold_irony", "vulnerable",
    "hesitant", "urgent", "trembling", "soft_plea", "suppressed_anger",
})

# Single table: name -> (bucket, arousal, intensity, pace, f0_iqr_bonus_st, pause_lo, pause_hi, rms_dbfs)
_RAW_SPECS: tuple[tuple[str, ActingBucket, float, float, float, float, float, float, float], ...] = (
    ("neutral", ActingBucket.CALM, 0.30, 0.25, 1.00, 0.50, 0.08, 0.42, -18.0),
    ("calm", ActingBucket.CALM, 0.28, 0.28, 0.96, 0.30, 0.12, 0.48, -19.0),
    ("conversational_steady", ActingBucket.CALM, 0.35, 0.35, 1.00, 0.30, 0.10, 0.46, -18.5),
    ("attentive_quiet", ActingBucket.CALM, 0.38, 0.42, 0.94, 0.30, 0.14, 0.48, -19.5),
    ("warm", ActingBucket.TENDER, 0.40, 0.42, 0.95, 0.40, 0.12, 0.48, -18.5),
    ("gentle", ActingBucket.TENDER, 0.32, 0.38, 0.92, 0.30, 0.14, 0.50, -19.5),
    ("comfort", ActingBucket.TENDER, 0.30, 0.44, 0.91, 0.30, 0.15, 0.52, -20.0),
    ("tender", ActingBucket.TENDER, 0.30, 0.40, 0.92, 0.30, 0.14, 0.50, -19.5),
    ("shy", ActingBucket.TENDER, 0.40, 0.48, 0.92, 0.40, 0.16, 0.52, -21.0),
    ("warm_knowing", ActingBucket.TENDER, 0.42, 0.46, 0.95, 0.45, 0.12, 0.48, -19.0),
    ("whisper", ActingBucket.WHISPER_SLY, 0.24, 0.48, 0.86, 0.10, 0.18, 0.55, -24.0),
    ("whisper_sly", ActingBucket.WHISPER_SLY, 0.24, 0.50, 0.88, 0.20, 0.18, 0.55, -23.5),
    ("hushed_lingering", ActingBucket.WHISPER_SLY, 0.22, 0.50, 0.84, 0.15, 0.20, 0.56, -23.5),
    ("polite_sly", ActingBucket.WHISPER_SLY, 0.48, 0.46, 1.00, 0.60, 0.14, 0.48, -19.0),
    ("sad", ActingBucket.SAD, 0.20, 0.58, 0.85, 0.60, 0.18, 0.55, -20.5),
    ("grief", ActingBucket.SAD, 0.24, 0.72, 0.82, 1.50, 0.20, 0.58, -20.5),
    ("melancholy", ActingBucket.SAD, 0.22, 0.52, 0.87, 0.50, 0.18, 0.54, -20.5),
    ("tired", ActingBucket.SAD, 0.18, 0.40, 0.88, 0.20, 0.16, 0.54, -20.5),
    ("weary", ActingBucket.SAD, 0.20, 0.45, 0.87, 0.25, 0.16, 0.54, -20.5),
    ("tired_casual", ActingBucket.SAD, 0.26, 0.34, 0.94, 0.25, 0.14, 0.50, -19.5),
    ("understated_drop", ActingBucket.DEADPAN, 0.28, 0.42, 0.92, 0.25, 0.14, 0.48, -19.5),
    ("deadpan", ActingBucket.DEADPAN, 0.42, 0.45, 0.96, 0.30, 0.12, 0.46, -18.5),
    ("warm_deadpan", ActingBucket.DEADPAN, 0.36, 0.40, 0.95, 0.30, 0.12, 0.48, -19.0),
    ("ironic_calm", ActingBucket.DEADPAN, 0.42, 0.48, 0.96, 0.50, 0.12, 0.46, -18.5),
    ("wary_flat", ActingBucket.DEADPAN, 0.44, 0.48, 0.94, 0.40, 0.14, 0.50, -19.5),
    ("alert_deadpan", ActingBucket.DEADPAN, 0.54, 0.56, 1.00, 0.60, 0.12, 0.46, -18.5),
    ("curious", ActingBucket.EXCITED, 0.50, 0.48, 1.02, 0.80, 0.10, 0.44, -18.0),
    ("curious_lift", ActingBucket.EXCITED, 0.54, 0.50, 1.04, 0.90, 0.10, 0.44, -17.5),
    ("measured_curious", ActingBucket.EXCITED, 0.46, 0.44, 0.98, 0.60, 0.12, 0.46, -18.5),
    ("dry_curious", ActingBucket.DEADPAN, 0.44, 0.42, 0.97, 0.50, 0.12, 0.46, -18.5),
    ("excited", ActingBucket.EXCITED, 0.82, 0.78, 1.14, 1.80, 0.06, 0.32, -15.5),
    ("quiet_resolve", ActingBucket.RESTRAINED_TENSION, 0.44, 0.58, 0.93, 0.60, 0.16, 0.50, -19.5),
    ("restrained_tension", ActingBucket.RESTRAINED_TENSION, 0.64, 0.70, 0.96, 0.70, 0.16, 0.52, -20.0),
    ("guarded_alert", ActingBucket.RESTRAINED_TENSION, 0.58, 0.60, 1.02, 0.75, 0.12, 0.46, -18.5),
    ("wry_restrained", ActingBucket.SMUG_TEASE, 0.42, 0.46, 0.96, 0.60, 0.12, 0.46, -18.5),
    ("composed_irony", ActingBucket.SMUG_TEASE, 0.46, 0.52, 0.97, 0.70, 0.12, 0.46, -18.5),
    ("sarcastic", ActingBucket.SMUG_TEASE, 0.56, 0.56, 1.01, 1.30, 0.12, 0.45, -18.0),
    ("deadpan_triumph", ActingBucket.SMUG_TEASE, 0.52, 0.58, 0.98, 0.85, 0.12, 0.45, -18.0),
    ("smug_tease", ActingBucket.SMUG_TEASE, 0.58, 0.56, 1.01, 1.10, 0.12, 0.45, -18.0),
    ("smug_flat", ActingBucket.SMUG_TEASE, 0.50, 0.52, 0.99, 0.75, 0.12, 0.45, -18.0),
    ("mock_heroic", ActingBucket.SMUG_TEASE, 0.68, 0.68, 1.04, 1.50, 0.08, 0.38, -16.5),
    ("teasing_poised", ActingBucket.SMUG_TEASE, 0.56, 0.52, 1.03, 1.00, 0.10, 0.42, -17.5),
    ("sheepish_playful", ActingBucket.TENDER, 0.50, 0.48, 1.01, 0.80, 0.12, 0.44, -18.0),
    ("flustered_amused", ActingBucket.PANICKED_BURST, 0.62, 0.58, 1.06, 1.30, 0.08, 0.38, -16.5),
    ("proud", ActingBucket.SMUG_TEASE, 0.64, 0.62, 1.05, 1.15, 0.10, 0.42, -17.0),
    ("playful", ActingBucket.SMUG_TEASE, 0.68, 0.60, 1.08, 1.25, 0.10, 0.40, -16.8),
    ("joy", ActingBucket.JOY, 0.72, 0.64, 1.09, 1.40, 0.08, 0.36, -16.0),
    ("cheerful", ActingBucket.JOY, 0.72, 0.64, 1.09, 1.40, 0.08, 0.36, -16.0),
    ("bright_accent", ActingBucket.JOY, 0.76, 0.68, 1.10, 1.55, 0.08, 0.34, -15.8),
    ("burst_laugh", ActingBucket.JOY, 0.80, 0.74, 1.12, 2.10, 0.08, 0.35, -15.0),
    ("shock_gasp", ActingBucket.SHOCK_GASP, 0.80, 0.76, 1.08, 1.90, 0.08, 0.35, -15.5),
    ("surprise", ActingBucket.SHOCK_GASP, 0.86, 0.80, 1.14, 2.00, 0.06, 0.32, -15.0),
    ("urgent", ActingBucket.PANICKED_BURST, 0.90, 0.86, 1.18, 1.70, 0.06, 0.30, -15.5),
    ("panic", ActingBucket.PANICKED_BURST, 0.95, 0.92, 1.22, 2.10, 0.05, 0.28, -14.5),
    ("panicked_burst", ActingBucket.PANICKED_BURST, 0.94, 0.90, 1.20, 2.05, 0.05, 0.28, -14.5),
    ("angry", ActingBucket.ANGRY, 0.88, 0.88, 1.12, 2.10, 0.05, 0.28, -13.5),
    ("angry_shout", ActingBucket.ANGRY, 0.92, 0.94, 1.16, 2.40, 0.05, 0.28, -13.0),
)

EMOTION_SPECS: dict[str, EmotionSpec] = {
    row[0]: EmotionSpec(
        name=row[0], bucket=row[1], arousal=row[2], intensity=row[3], pace=row[4],
        f0_iqr_bonus_st=row[5], min_pause_ratio=row[6], max_pause_ratio=row[7], target_rms_dbfs=row[8],
    )
    for row in _RAW_SPECS
}

EMOTION_ARC_TARGETS: dict[str, tuple[float, float, float]] = {
    name: (spec.arousal, spec.intensity, spec.pace) for name, spec in EMOTION_SPECS.items()
}


def classify_emotion_bucket(
    emotion: str,
    *,
    delivery_note: str = "",
    strict: bool = False,
) -> str:
    """Map free-form emotion labels into a canonical expressive `ActingBucket` name."""
    emo_low = str(emotion or "").strip().lower()
    if emo_low in EMOTION_SPECS:
        return EMOTION_SPECS[emo_low].bucket.value
    if emo_low and emo_low not in ("dialogue", "default", "auto"):
        for prof in ACTING_BUCKET_PROFILES:
            if emo_low == prof.name or any(k in emo_low for k in prof.aliases):
                return prof.name
    note_low = str(delivery_note or "").strip().lower()
    if note_low:
        for prof in ACTING_BUCKET_PROFILES:
            if prof.name in note_low or any(k in note_low for k in prof.aliases):
                return prof.name
    if strict and emo_low not in ("", "dialogue", "default", "auto"):
        raise ValueError(f"Unmapped emotion label: {emotion!r}")
    return ActingBucket.CALM.value


def emotion_bucket_arousal(bucket: str) -> float:
    """Return nominal arousal target [0..1] for a canonical acting emotion bucket."""
    prof = PROFILES_BY_NAME.get(str(bucket or ActingBucket.CALM.value).strip().lower())
    return float(prof.nominal_arousal) if prof is not None else 0.42


def resolve_emotion_spec(emotion: str, *, delivery_note: str = "") -> EmotionSpec:
    """Resolve an emotion string into its canonical `EmotionSpec` (never degrades to `"neutral"`)."""
    emo_low = str(emotion or "").strip().lower()
    if emo_low in EMOTION_SPECS:
        return EMOTION_SPECS[emo_low]
    bucket_name = classify_emotion_bucket(emo_low, delivery_note=delivery_note)
    if bucket_name in EMOTION_SPECS:
        return EMOTION_SPECS[bucket_name]
    prof = PROFILES_BY_NAME[bucket_name]
    return EmotionSpec(
        name=bucket_name,
        bucket=ActingBucket(bucket_name),
        arousal=prof.nominal_arousal,
        intensity=max(0.25, min(0.95, prof.nominal_arousal)),
        pace=1.0,
        f0_iqr_bonus_st=0.40,
        min_pause_ratio=0.10,
        max_pause_ratio=0.48,
        target_rms_dbfs=-18.5,
    )


def emotion_to_prosody_targets(emotion: str, *, delivery_note: str = "") -> dict[str, float]:
    """Compute canonical prosody gate targets derived from `CANONICAL_*` thresholds."""
    from koma_h3.critic.thresholds import (
        CANONICAL_MAX_CLIP_RATIO,
        CANONICAL_MIN_F0_PITCH_IQR_ST,
    )

    spec = resolve_emotion_spec(emotion, delivery_note=delivery_note)
    min_iqr = round(float(CANONICAL_MIN_F0_PITCH_IQR_ST) + float(spec.f0_iqr_bonus_st), 3)
    return {
        "min_f0_pitch_iqr_st": min_iqr,
        "min_pause_ratio": float(spec.min_pause_ratio),
        "max_pause_ratio": float(spec.max_pause_ratio),
        "target_rms_dbfs": float(spec.target_rms_dbfs),
        "max_clip_ratio": float(CANONICAL_MAX_CLIP_RATIO),
        "max_lip_lag_ms": 40.0,
    }


def get_bucket_profile(bucket_or_emotion: str, *, delivery_note: str = "") -> ActingBucketProfile:
    """Return the `ActingBucketProfile` for any bucket or emotion label."""
    bucket = classify_emotion_bucket(bucket_or_emotion, delivery_note=delivery_note)
    return PROFILES_BY_NAME[bucket]


def export_taxonomy_summary() -> dict[str, Any]:
    """Return a JSON-safe summary covering all buckets and named emotion specs."""
    return {
        "buckets": [p.name for p in ACTING_BUCKET_PROFILES],
        "bucket_count": len(ACTING_BUCKET_PROFILES),
        "emotion_count": len(EMOTION_SPECS),
        "all_buckets_mapped": all(classify_emotion_bucket(p.name) == p.name for p in ACTING_BUCKET_PROFILES),
    }


__all__ = [
    "ACTING_BUCKET_PROFILES",
    "ActingBucket",
    "ActingBucketProfile",
    "EMOTION_ARC_TARGETS",
    "EMOTION_SPECS",
    "EmotionSpec",
    "HIGH_COMPLEXITY_EMOTIONS",
    "NUANCED_EMOTIONS",
    "PROFILES_BY_NAME",
    "classify_emotion_bucket",
    "emotion_bucket_arousal",
    "emotion_to_prosody_targets",
    "export_taxonomy_summary",
    "get_bucket_profile",
    "resolve_emotion_spec",
]
