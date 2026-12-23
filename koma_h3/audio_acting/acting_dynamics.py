"""Atomic emotion-disentangled voice acting directives, breath trimming & arc auditing.

Pure stdlib + NumPy (+ `koma_h3.contracts`). Zero top-level ML/audio/vision imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Any

import numpy as np

from koma_h3.contracts import FORBIDDEN_BIOMETRIC_ANCHOR_TAGS

_NESTED_PARENS_RE = re.compile(r"[()（）]+")
_MIN_F0_HZ = 70.0
_MAX_F0_HZ = 450.0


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


# Ordered by classification precedence (specific beats before broad fallbacks).
ACTING_BUCKET_PROFILES: tuple[ActingBucketProfile, ...] = (
    ActingBucketProfile(
        name="whisper_sly",
        nominal_arousal=0.24,
        aliases=("whisper_sly", "whisper", "hushed", "sly", "polite_sly", "sneaky", "conspirator", "secret", "耳语", "低语", "悄声", "狡黠", "试探"),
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
        name="shock_gasp",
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
        name="panicked_burst",
        nominal_arousal=0.94,
        aliases=("panicked_burst", "panic", "panicked", "urgent", "frantic", "alarmed", "flustered", "chaotic", "breakdown", "慌张", "急促", "抓狂", "破防"),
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
        name="smug_tease",
        nominal_arousal=0.58,
        aliases=("smug_tease", "smug", "tease", "teasing", "playful", "mock", "deadpan_triumph", "sarcastic", "ironic", "得意", "调侃", "揶揄", "嘲弄", "戏谑"),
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
        name="angry",
        nominal_arousal=0.88,
        aliases=("angry_shout", "angry", "shout", "furious", "rage", "indignant", "fierce", "怒", "吼", "生气", "暴躁"),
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
        name="joy",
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
        name="sad",
        nominal_arousal=0.20,
        aliases=("sad", "grief", "sobbing", "crying", "melancholy", "sorrow", "vulnerable", "heartbreak", "难过", "伤心", "悲伤", "低落", "哽咽"),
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
        name="excited",
        nominal_arousal=0.84,
        aliases=("excited", "thrilled", "enthusiastic", "hype", "eager", "manic", "激动", "兴奋", "热血", "雀跃"),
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
        name="tender",
        nominal_arousal=0.30,
        aliases=("tender", "warm", "gentle", "comfort", "intimate", "affectionate", "soft", "shy", "hesitat", "温柔", "轻声", "安慰", "害羞", "亲昵"),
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
        name="restrained_tension",
        nominal_arousal=0.56,
        aliases=("restrained_tension", "tension", "tense", "wary_alert", "guarded", "suspense", "anxious", "alert", "紧绷", "警惕", "悬疑", "紧张"),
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
        name="deadpan",
        nominal_arousal=0.42,
        aliases=("deadpan", "wary_flat", "ironic_calm", "cold_irony", "flat", "dry", "stoic", "cool", "冷淡", "面瘫", "平淡", "冷静", "无奈"),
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
        name="calm",
        nominal_arousal=0.38,
        aliases=("calm", "neutral", "conversational_steady", "measured", "composed", "平静", "从容", "自然"),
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

_PROFILES_BY_NAME: dict[str, ActingBucketProfile] = {p.name: p for p in ACTING_BUCKET_PROFILES}
_ARC_RATE_MIN_SPAN_SPS = 1.0
_ARC_RMS_MIN_SPAN_DB = 3.5
_ARC_F0_MIN_SPAN_ST = 2.0


def _finite_float(val: Any, default: float) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return float(default)
    return fv if math.isfinite(fv) else float(default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _strip_parens(text: str) -> str:
    cleaned = _NESTED_PARENS_RE.sub(" ", str(text or ""))
    return re.sub(r"\s{2,}", " ", cleaned).strip(" ，,；;、")


def _to_mono_f64(samples: Any) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr.reshape(-1)
    return np.nan_to_num(mono, nan=0.0, posinf=1.0, neginf=-1.0)


def _frame_voicing_peak(frame: np.ndarray, sr: int, min_lag: int, max_lag: int) -> float:
    n = frame.size
    if n <= max_lag + 2:
        return 0.0
    centered = frame - np.mean(frame)
    if float(np.dot(centered, centered)) <= 1e-10:
        return 0.0
    fft_len = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(centered * np.hanning(n), n=fft_len)
    ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[:n]
    r0 = float(ac[0])
    if r0 <= 1e-12:
        return 0.0
    seg = ac[min_lag : max_lag + 1] / r0
    return float(max(0.0, min(1.0, float(np.max(seg))))) if seg.size else 0.0


def classify_emotion_bucket(emotion: str, *, delivery_note: str = "") -> str:
    """Map free-form emotion labels into a canonical expressive acting bucket."""
    emo_low = str(emotion or "").strip().lower()
    if emo_low and emo_low not in ("neutral", "dialogue", "default", "auto"):
        for prof in ACTING_BUCKET_PROFILES:
            if any(k in emo_low for k in prof.aliases):
                return prof.name
    note_low = str(delivery_note or "").strip().lower()
    if note_low:
        for prof in ACTING_BUCKET_PROFILES:
            if any(k in note_low for k in prof.aliases):
                return prof.name
    return "calm"


def emotion_bucket_arousal(bucket: str) -> float:
    """Return nominal arousal target [0..1] for a canonical acting emotion bucket."""
    prof = _PROFILES_BY_NAME.get(str(bucket or "calm").strip().lower())
    return float(prof.nominal_arousal) if prof is not None else 0.42


def _resolve_pace_override(pace_hint: str, *, use_zh: bool) -> str:
    hint = str(pace_hint or "").strip().lower()
    if not hint:
        return ""
    if any(k in hint for k in ("fast", "brisk", "urgent", "punchy", "rapid", "quick", "快", "急", "紧凑")):
        return "语速轻快紧凑，咬字利落" if use_zh else "brisk punchy pacing with crisp articulation"
    if any(k in hint for k in ("slow", "unhurried", "linger", "decelerat", "relaxed_drop", "慢", "缓", "停顿")):
        return "语速舒缓放慢，句间留白充足" if use_zh else "unhurried spacious pacing with breathing room"
    if any(k in hint for k in ("measured", "balanced", "steady", "medium", "稳", "适中")):
        return "节奏稳健分明，层次清晰" if use_zh else "measured clear pacing with steady rhythm"
    return ""


def _resolve_arousal_nuance(bucket: str, arousal: float, *, use_zh: bool) -> str:
    ar = _clamp(_finite_float(arousal, emotion_bucket_arousal(bucket)), 0.0, 1.0)
    if bucket in ("whisper_sly", "sad", "tender"):
        if ar >= 0.72:
            return "压低音量但内在张力更集中" if use_zh else "quiet volume holding heightened inner tension"
        if ar <= 0.25:
            return "力度收轻更加贴耳松弛" if use_zh else "extra-delicate close-mic lightness"
        return ""
    if bucket in ("panicked_burst", "angry", "excited"):
        if ar >= 0.78:
            return "情绪张力进一步推高饱满" if use_zh else "heightened vivid emotional projection"
        if ar <= 0.30:
            return "收紧爆发幅值保持紧致推进" if use_zh else "tightly focused driven intensity"
        return ""
    if ar >= 0.76:
        return "能量明显抬升向前推进" if use_zh else "elevated forward-leaning energy"
    if ar <= 0.26:
        return "力度克制轻收留出余韵" if use_zh else "softly restrained energy with quiet poise"
    return ""


def compile_per_line_acting_directive(
    bible: Any,
    *,
    emotion: str,
    delivery_note: str = "",
    role: str = "",
    arousal: float = 0.5,
    pace_hint: str = "",
    language: str = "zh",
) -> str:
    """Compile a distinct, non-contradictory per-line acting directive from a CharacterVoiceBible.

    Preserves character identity/age/gender timbre core from `bible` while shifting vocal energy,
    pitch register, breathiness, pace, and comedic/dramatic intent. Strips nested parens and
    enforces positive-only non-biometric phrasing.
    """
    from koma_h3.audio_acting.voice_designer import sanitize_positive_voice_prompt

    is_map = isinstance(bible, Mapping)
    age_raw = bible.get("age_years", 20) if is_map else getattr(bible, "age_years", 20)
    try:
        age = max(5, min(100, int(age_raw)))
    except (TypeError, ValueError):
        age = 20
    role_arch = str(
        (bible.get("role_archetype", "") if is_map else getattr(bible, "role_archetype", ""))
        or role
        or "character"
    ).strip()
    gender_reg = str(
        (bible.get("gender_register", "") if is_map else getattr(bible, "gender_register", ""))
        or "natural voice register"
    ).strip()
    timbre_raw = str(
        (bible.get("timbre_texture", "") if is_map else getattr(bible, "timbre_texture", ""))
        or ""
    ).strip()

    lang_low = str(language or "zh").strip().lower()
    use_zh = lang_low.startswith("zh") or lang_low.startswith("chin")
    bucket = classify_emotion_bucket(emotion, delivery_note=delivery_note)
    prof = _PROFILES_BY_NAME[bucket]

    clean_role = _strip_parens(sanitize_positive_voice_prompt(role_arch, "原创角色" if use_zh else "original character"))
    clean_gender = _strip_parens(sanitize_positive_voice_prompt(gender_reg, "自然音区" if use_zh else "natural register"))
    timbre_clean = _strip_parens(sanitize_positive_voice_prompt(timbre_raw, ""))
    if len(timbre_clean) > 64:
        first_seg = re.split(r"[；;，,。.]", timbre_clean)[0].strip()
        timbre_clean = first_seg or timbre_clean[:64].strip()

    pace_clause = _resolve_pace_override(pace_hint, use_zh=use_zh) or (prof.pace_zh if use_zh else prof.pace_en)
    ar_nuance = _resolve_arousal_nuance(bucket, arousal, use_zh=use_zh)
    note_clean = _strip_parens(sanitize_positive_voice_prompt(delivery_note, ""))
    if use_zh and note_clean and note_clean.isascii():
        note_clean = ""

    if use_zh:
        core = f"{age}岁{clean_role}原创合成声线，音区归属{clean_gender}"
        if timbre_clean:
            core += f"，保留{timbre_clean}的音色底色"
        clauses = [core, prof.energy_zh, prof.pitch_zh, prof.breath_zh, pace_clause, prof.intent_zh]
        if ar_nuance:
            clauses.append(ar_nuance)
        if note_clean:
            clauses.append(note_clean)
        raw_out = "，".join(c for c in clauses if c) + "。"
        fallback = f"{age}岁原创合成声线，音色稳定清晰，{prof.energy_zh}，{prof.intent_zh}。"
    else:
        core = f"Original synthetic voice of a {age}-year-old {clean_role} in a {clean_gender}"
        if timbre_clean:
            core += f", keeping {timbre_clean} core timbre"
        clauses = [core, prof.energy_en, prof.pitch_en, prof.breath_en, pace_clause, prof.intent_en]
        if ar_nuance:
            clauses.append(ar_nuance)
        if note_clean:
            clauses.append(note_clean)
        raw_out = ", ".join(c for c in clauses if c) + "."
        fallback = f"Original synthetic voice of a {age}-year-old character, {prof.energy_en}, {prof.intent_en}."

    sanitized = _strip_parens(sanitize_positive_voice_prompt(raw_out, fallback)) or _strip_parens(fallback)
    low = sanitized.lower()
    if any(tag in low for tag in FORBIDDEN_BIOMETRIC_ANCHOR_TAGS):
        return _strip_parens(fallback)
    return sanitized


def detect_leading_breath_artifact(
    samples: Any,
    sample_rate_hz: int,
    *,
    max_trim_ms: float = 260.0,
) -> dict[str, Any]:
    """Detect an isolated low-voicing / high-ZCR / high-HF leading inhale or click burst.

    Requires a quiet valley (>= 30 ms) separating the burst from true voiced speech onset
    so clean vocal openings and normal consonant-vowel transitions remain untouched.
    """
    sr = max(1, int(sample_rate_hz))
    mono = _to_mono_f64(samples)
    max_trim_lim = max(0.0, float(max_trim_ms))
    base: dict[str, Any] = {
        "detected": False,
        "reason": "no_artifact_detected",
        "burst_start_ms": 0.0,
        "burst_end_ms": 0.0,
        "valley_ms": 0.0,
        "onset_ms": 0.0,
        "recommended_trim_samples": 0,
        "recommended_trim_ms": 0.0,
        "burst_voicing_median": 0.0,
        "burst_zcr": 0.0,
        "burst_hf_ratio": 0.0,
    }
    if mono.size < max(64, int(round(sr * 0.12))) or max_trim_lim < 20.0:
        base["reason"] = "too_short"
        return base

    win_len = max(32, int(round(sr * 0.016)))
    hop_len = max(16, int(round(sr * 0.005)))
    if mono.size < win_len:
        base["reason"] = "too_short"
        return base

    hop_ms = 1000.0 * float(hop_len) / float(sr)
    starts = np.arange(0, mono.size - win_len + 1, hop_len, dtype=np.int64)
    if starts.size < 8:
        base["reason"] = "too_short"
        return base

    rms = np.array(
        [math.sqrt(float(np.mean(mono[s : s + win_len] ** 2))) for s in starts],
        dtype=np.float64,
    )
    dbfs = 20.0 * np.log10(np.maximum(rms, 1e-6))
    speech_p90_db = float(np.percentile(dbfs, 90.0))
    if speech_p90_db < -55.0:
        base["reason"] = "too_quiet"
        return base

    scan_frames = min(int(starts.size), int(math.ceil((max_trim_lim + 240.0) * float(sr) / 1000.0 / float(hop_len))) + 1)
    max_trim_frames = max(1, int(math.floor((max_trim_lim * float(sr) / 1000.0) / float(hop_len))))
    max_trim_samples = min(mono.size, int(round(max_trim_lim * float(sr) / 1000.0)))
    burst_floor_db = max(-52.0, speech_p90_db - 36.0)
    quiet_floor_db = max(-58.0, speech_p90_db - 22.0)

    b_start = next((i for i in range(min(scan_frames, max_trim_frames)) if dbfs[i] >= burst_floor_db), -1)
    if b_start < 0:
        base["reason"] = "clean_opening"
        return base

    b_end = b_start
    dip_run = 0
    for idx in range(b_start, scan_frames):
        if dbfs[idx] >= burst_floor_db:
            b_end = idx
            dip_run = 0
        else:
            dip_run += 1
            if dip_run >= 2:
                break
    if (b_end + 1) * hop_ms > max_trim_lim:
        base["reason"] = "clean_opening"
        return base

    burst_peak_db = float(np.max(dbfs[b_start : b_end + 1]))
    valley_thresh_db = max(-58.0, min(speech_p90_db - 20.0, burst_peak_db - 6.0))
    if valley_thresh_db < quiet_floor_db - 14.0:
        valley_thresh_db = min(quiet_floor_db, burst_peak_db - 5.0)

    v_start = b_end + 1
    v_end = v_start
    while v_end < scan_frames and dbfs[v_end] < valley_thresh_db:
        v_end += 1
    valley_ms = float(v_end - v_start) * hop_ms
    if valley_ms < 30.0 or v_end >= scan_frames:
        base["reason"] = "no_quiet_valley"
        return base

    min_lag = max(2, int(math.floor(sr / _MAX_F0_HZ)))
    max_lag = min(win_len - 2, int(math.ceil(sr / _MIN_F0_HZ)))
    freqs = np.fft.rfftfreq(win_len, d=1.0 / float(sr))
    hf_mask = freqs >= 2000.0
    nz_mask = freqs > 20.0
    hann = np.hanning(win_len)

    b_voicing: list[float] = []
    b_zcr: list[float] = []
    b_hf: list[float] = []
    for idx in range(b_start, b_end + 1):
        seg = mono[int(starts[idx]) : int(starts[idx]) + win_len]
        centered = seg - np.mean(seg)
        b_voicing.append(_frame_voicing_peak(seg, sr, min_lag, max_lag))
        signs = np.signbit(centered)
        b_zcr.append(float(np.mean(signs[1:] != signs[:-1])) if centered.size > 1 else 0.0)
        pwr = np.abs(np.fft.rfft(centered * hann)) ** 2
        tot_p = float(np.sum(pwr[nz_mask])) if np.any(nz_mask) else 0.0
        b_hf.append(float(np.sum(pwr[hf_mask])) / tot_p if tot_p > 1e-12 else 0.0)

    v_med = float(np.median(b_voicing)) if b_voicing else 0.0
    v_max = float(np.max(b_voicing)) if b_voicing else 0.0
    zcr_mean = float(np.mean(b_zcr)) if b_zcr else 0.0
    hf_mean = float(np.mean(b_hf)) if b_hf else 0.0

    stats = {
        "burst_start_ms": round(float(b_start) * hop_ms, 2),
        "burst_end_ms": round(float(b_end + 1) * hop_ms, 2),
        "valley_ms": round(valley_ms, 2),
        "burst_voicing_median": round(v_med, 4),
        "burst_zcr": round(zcr_mean, 4),
        "burst_hf_ratio": round(hf_mean, 4),
    }
    if not ((v_med < 0.45 and v_max < 0.62) or zcr_mean >= 0.22 or hf_mean >= 0.40):
        return {**base, **stats, "reason": "voiced_opening_preserved"}

    onset_floor_db = max(-48.0, speech_p90_db - 24.0)
    onset_scan_end = min(int(starts.size), v_end + max(6, int(math.ceil(180.0 / hop_ms))))
    voiced_after = 0
    onset_idx = v_end
    found_onset = False
    for idx in range(v_end, onset_scan_end):
        if dbfs[idx] < onset_floor_db:
            continue
        if _frame_voicing_peak(mono[int(starts[idx]) : int(starts[idx]) + win_len], sr, min_lag, max_lag) >= 0.42:
            if not found_onset:
                onset_idx = idx
                found_onset = True
            voiced_after += 1
            if voiced_after >= 3:
                break
    if voiced_after < 2:
        return {**base, **stats, "reason": "no_voiced_onset_after_valley"}

    burst_end_sample = min(mono.size, int(starts[b_end]) + win_len)
    onset_sample = int(starts[onset_idx])
    trim_sample = min(max_trim_samples, max(0, onset_sample - int(round(sr * 0.010))))
    if trim_sample < burst_end_sample:
        trim_sample = min(max_trim_samples, burst_end_sample)
    if trim_sample <= 0 or (mono.size - trim_sample) < max(32, int(round(sr * 0.08))):
        return {**base, **stats, "reason": "unsafe_trim_window"}

    return {
        "detected": True,
        "reason": "leading_breath_artifact_detected",
        **stats,
        "onset_ms": round(1000.0 * float(onset_sample) / float(sr), 2),
        "recommended_trim_samples": int(trim_sample),
        "recommended_trim_ms": round(1000.0 * float(trim_sample) / float(sr), 2),
    }


def trim_leading_breath_artifact(
    mono: Any,
    sr: int,
    *,
    max_trim_ms: float = 260.0,
    fade_in_ms: float = 10.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Trim isolated leading inhale/click bursts before true voiced onset with cosine fade-in.

    Leaves normal clean speech openings untouched. Pure NumPy.
    """
    sample_rate = max(1, int(sr))
    arr_in = np.asarray(mono)
    out_dtype = arr_in.dtype if np.issubdtype(arr_in.dtype, np.floating) else np.float32
    work = _to_mono_f64(arr_in)

    info = detect_leading_breath_artifact(work, sample_rate, max_trim_ms=max_trim_ms)
    if not bool(info["detected"]):
        out_info = {"trimmed": False, "trimmed_ms": 0.0, "trimmed_samples": 0, "fade_in_ms": 0.0, **info}
        json.dumps(out_info, ensure_ascii=False, allow_nan=False)
        return work.astype(out_dtype, copy=True), out_info

    trim_n = int(info["recommended_trim_samples"])
    trimmed = work[trim_n:].copy()
    fade_n = min(trimmed.size, max(0, int(round(sample_rate * max(0.0, float(fade_in_ms)) / 1000.0))))
    if fade_n >= 2:
        trimmed[:fade_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float64)))
    out_info = {
        "trimmed": True,
        "trimmed_ms": round(1000.0 * float(trim_n) / float(sample_rate), 2),
        "trimmed_samples": trim_n,
        "fade_in_ms": round(1000.0 * float(fade_n) / float(sample_rate), 2),
        **info,
        "reason": "leading_breath_artifact_trimmed",
    }
    json.dumps(out_info, ensure_ascii=False, allow_nan=False)
    return trimmed.astype(out_dtype), out_info


def audit_dramatic_arc_contrast(
    line_wavs_with_sr: Sequence[tuple[np.ndarray, int]],
    line_texts: Sequence[str],
    *,
    expected_emotions: Sequence[str] = (),
    require_arc_contrast: bool = True,
) -> dict[str, Any]:
    """Separate timbre stability from monotone script-reading across dialogue lines.

    Measures `speech_rate_span_sps`, `active_rms_span_db`, `f0_shift_span_st`, and
    `leading_breath_spike_count`. Emits `flat_script_reading_monotony` when expected
    emotions diverge (>= 2 distinct) yet rate, loudness, and F0 shift stay flat, plus
    `leading_breath_artifact` when leading inhale/click bursts are detected.
    """
    from koma_h3.audio_acting.prosody_audit import (
        _CJK_RE,
        _DIGIT_RE,
        _compute_frame_rms,
        _count_latin_syllables,
        audit_pcm_array,
    )

    per_line: list[dict[str, Any]] = []
    rates: list[float] = []
    active_rms_vals: list[float] = []
    voiced_f0s: list[float] = []
    breath_spike_indices: list[int] = []

    for idx, (wav_arr, sr_raw) in enumerate(line_wavs_with_sr):
        sr = max(1, int(sr_raw))
        mono = _to_mono_f64(wav_arr)
        text = str(line_texts[idx] if idx < len(line_texts) else "").strip()
        emo = str(expected_emotions[idx] if idx < len(expected_emotions) else "").strip().lower()
        syllables = (
            len(_CJK_RE.findall(text)) + len(_DIGIT_RE.findall(text)) + _count_latin_syllables(text)
            if text
            else 0
        )

        audit = audit_pcm_array(mono, sr, min_f0_iqr_st=0.75)
        breath = detect_leading_breath_artifact(mono, sr)
        has_spike = bool(breath["detected"])
        if has_spike:
            breath_spike_indices.append(idx)

        win = max(16, int(round(sr * 0.020)))
        hop = max(8, int(round(sr * 0.010)))
        frame_rms = _compute_frame_rms(mono, win, hop)
        frame_dbfs = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
        sil_db = max(-48.0, (float(np.max(frame_dbfs)) if frame_dbfs.size else -120.0) - 28.0)
        active_mask = frame_dbfs >= sil_db
        active_s = float(np.sum(active_mask)) * (float(hop) / float(sr))
        if bool(np.any(active_mask)):
            act_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(frame_rms[active_mask] ** 2))), 1e-6))
            active_rms_vals.append(act_db)
        else:
            act_db = -120.0

        rate_sps = (float(syllables) / active_s) if (syllables > 0 and active_s >= 0.08) else 0.0
        if rate_sps > 0.0:
            rates.append(rate_sps)
        if audit.voiced_frame_count >= 3 and audit.f0_median_hz > 0.0:
            voiced_f0s.append(float(audit.f0_median_hz))

        per_line.append({
            "line_index": idx,
            "emotion": emo,
            "syllable_count": int(syllables),
            "active_speech_s": round(active_s, 4),
            "speech_rate_sps": round(rate_sps, 3),
            "active_rms_dbfs": round(act_db, 2),
            "f0_median_hz": round(float(audit.f0_median_hz), 2),
            "voiced_frame_count": int(audit.voiced_frame_count),
            "leading_breath_spike": has_spike,
            "leading_breath_ms": float(breath["recommended_trim_ms"]),
        })

    rate_span = (max(rates) - min(rates)) if len(rates) >= 2 else 0.0
    rms_span = (max(active_rms_vals) - min(active_rms_vals)) if len(active_rms_vals) >= 2 else 0.0
    f0_span_st = (
        12.0 * math.log2(max(voiced_f0s) / min(voiced_f0s))
        if len(voiced_f0s) >= 2 and min(voiced_f0s) > 0.0
        else 0.0
    )
    distinct_emotions = sorted({str(e).strip().lower() for e in expected_emotions if str(e).strip()})
    rate_flat = rate_span < _ARC_RATE_MIN_SPAN_SPS
    rms_flat = rms_span < _ARC_RMS_MIN_SPAN_DB
    f0_flat = f0_span_st < _ARC_F0_MIN_SPAN_ST

    defects: list[str] = []
    if (
        require_arc_contrast
        and len(distinct_emotions) >= 2
        and len(line_wavs_with_sr) >= 2
        and rate_flat
        and rms_flat
        and f0_flat
    ):
        defects.append("flat_script_reading_monotony")
    if breath_spike_indices:
        defects.append("leading_breath_artifact")

    result = {
        "passed": len(defects) == 0,
        "defect_codes": defects,
        "require_arc_contrast": bool(require_arc_contrast),
        "line_count": len(per_line),
        "distinct_emotion_count": len(distinct_emotions),
        "distinct_emotions": distinct_emotions,
        "speech_rate_span_sps": round(float(rate_span), 3),
        "active_rms_span_db": round(float(rms_span), 2),
        "f0_shift_span_st": round(float(f0_span_st), 3),
        "contrast_flat_flags": {
            "rate_flat": rate_flat,
            "rms_flat": rms_flat,
            "f0_flat": f0_flat,
        },
        "leading_breath_spike_count": len(breath_spike_indices),
        "leading_breath_spike_indices": breath_spike_indices,
        "per_line": per_line,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


__all__ = [
    "ACTING_BUCKET_PROFILES",
    "ActingBucketProfile",
    "audit_dramatic_arc_contrast",
    "classify_emotion_bucket",
    "compile_per_line_acting_directive",
    "detect_leading_breath_artifact",
    "emotion_bucket_arousal",
    "trim_leading_breath_artifact",
]
