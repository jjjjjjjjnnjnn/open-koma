"""MiniMax-H3 prompt compiler, canvas/frame grid math, and affirmative helpers.

Pure stdlib implementation (zero top-level heavy imports).
Note: MiniMax-H3 weights are governed by the MiniMax-H3 Community License
(opt-in only; excludes EU, UK, KR, and US territories).
"""

from __future__ import annotations

import math
import re
from typing import Any

H3_FPS = 24
H3_AUDIO_LATENT_FPS = 40
H3_CANVAS_MULTIPLE = 32
H3_BASE_SHORT_EDGE = 768
H3_MAX_PIXELS = 768 * 1344
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

MINIMAX_H3_LICENSE_ID = "MiniMax-H3 Community License"
MINIMAX_H3_EXCLUDED_TERRITORIES: tuple[str, ...] = ("EU", "UK", "KR", "US")
MINIMAX_H3_LICENSE_DISCLAIMER = (
    "MiniMax-H3 Community License (opt-in only): excluded territories include "
    "EU, UK, KR, and US unless a separate written waiver/license applies."
)

MINIMAX_EXTRA_TOKENS = (
    "<d>",
    "</d>",
    "<|cutoff|>",
    "<|lyrics_start|>",
    "<|lyrics_end|>",
    "<|caption_start|>",
    "<|caption_end|>",
)

REF2VA_SECTIONS = (
    "subject_definitions",
    "summary",
    "retention_analysis",
    "detailed_description",
    "overall_soundscape",
    "non_diegetic_music",
)

_SOUNDSCAPE_SPEECH_PATTERNS = (
    r"\b(?:close-mic\s+)?dry\s+(?:mandarin\s+|chinese\s+|japanese\s+|english\s+)?(?:speech|voice|vocals?)\b",
    r"\b(?:spoken\s+)?(?:dialogue|speech|voiceover|voice-over|narration|monologue|mandarin\s+voice|mandarin\s+speech|human\s+voice|vocals?)\b",
    r"\bclear(?:ly)?\s+above\s+the\s+rain\s+bed\b",
    r"(?:人声|对白|台词|旁白|干声|说话声|念白)",
)
_SOUNDSCAPE_SPEECH_RE = re.compile("|".join(_SOUNDSCAPE_SPEECH_PATTERNS), re.IGNORECASE)

_NEG_PREFIX = r"(?:no|avoid|don't|do\s+not|never|without)\s+"
_NEGATIVE_REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(_NEG_PREFIX + r"(?:flicker(?:ing)?|jitter(?:ing)?)\b", re.IGNORECASE), "steady temporal consistency"),
    (re.compile(_NEG_PREFIX + r"(?:blur(?:ry)?|motion\s+blur)\b", re.IGNORECASE), "crisp focused linework"),
    (re.compile(_NEG_PREFIX + r"(?:morph(?:ing)?|warping|distortion|deform(?:ed|ation)?)(?:\s+(?:hands?|faces?|bodies|anatomy))?\b", re.IGNORECASE), "consistent anatomy and geometry"),
    (re.compile(_NEG_PREFIX + r"(?:3d|cgi|volumetric)\b", re.IGNORECASE), "flat hand-drawn 2D cel animation"),
    (re.compile(_NEG_PREFIX + r"(?:text|watermark|subtitles?|logos?)\b", re.IGNORECASE), "clean unobstructed frame"),
    (re.compile(r"(?:不要|禁止|避免)(?:闪烁|抖动)", re.IGNORECASE), "画面稳定连贯"),
    (re.compile(r"(?:不要|禁止|避免)(?:变形|畸变|崩坏)", re.IGNORECASE), "五官与结构稳定"),
    (re.compile(r"(?:不要|禁止|避免)(?:模糊|虚焦)", re.IGNORECASE), "焦点锐利清晰"),
)
_NEGATIVE_CLAUSE_RE = re.compile(
    r"(?:\b(?:do\s+not|don't|never|avoid|without|no)\s+[a-z0-9_'-]+(?:\s+[a-z0-9_'-]+){0,3}\b"
    r"|(?:不要|禁止|避免|切勿|严禁|无)[^，。；,.!?！？\n]{1,12})",
    re.IGNORECASE,
)

_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_GERMAN_HINT_RE = re.compile(r"[äöüßÄÖÜ]|\b(?:und|nicht|ist|das|der|die|ich|ein|eine)\b")
_LEADING_LANG_TAG_RE = re.compile(r"^<d>\s*\[[^\]]+\]")


def find_soundscape_speech_terms(text: str) -> list[str]:
    """Return any speech/dialogue/dry-voice terms found inside overall_soundscape."""
    return [m.group(0) for m in _SOUNDSCAPE_SPEECH_RE.finditer(str(text or ""))]


def sanitize_soundscape_no_speech(text: str) -> str:
    """Strip speech/dialogue/dry-voice terms from overall_soundscape (Comfy-Org rule)."""
    cleaned = _SOUNDSCAPE_SPEECH_RE.sub("", str(text or ""))
    cleaned = re.sub(r"\s*[,;，；、]+\s*(?:and|与|和)?\s*(?=[.,;。；]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\band\s*(?=[.,;]|$)", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*[,;，；]{2,}", ", ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,;，；、")
    return cleaned or "Subtle natural room tone and environmental ambience."


def find_negative_prohibition_terms(text: str) -> list[str]:
    """Return negative-prohibition phrases that can backfire in MiniMax-H3 prompts."""
    return [m.group(0).strip() for m in _NEGATIVE_CLAUSE_RE.finditer(str(text or ""))]


def to_affirmative_prompt(text: str) -> str:
    """Rewrite or strip negative-prohibition bloat into affirmative H3 phrasing.

    Aligns with practitioner findings that prohibition lists (`no X`, `don't Y`,
    `avoid Z`) weaken adherence in MiniMax-H3 prompts compared to stating the
    desired positive state directly.
    """
    out = str(text or "")
    for pat, repl in _NEGATIVE_REWRITES:
        out = pat.sub(repl, out)
    out = _NEGATIVE_CLAUSE_RE.sub("", out)
    out = re.sub(r"(?:\s*[,;，；、]\s*){2,}", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;，；、")
    return out


def infer_dialogue_language(text: str) -> str:
    """Infer a concise spoken-language label for `<d>[Language] ...</d>` tags."""
    sample = str(text or "").strip()
    if not sample:
        return "English"
    if _JAPANESE_KANA_RE.search(sample):
        return "Japanese"
    if _HANGUL_RE.search(sample):
        return "Korean"
    if _CJK_RE.search(sample):
        return "Mandarin Chinese"
    if _GERMAN_HINT_RE.search(sample):
        return "German"
    return "English"


def align_h3_frames(n: int) -> int:
    """Snap frame count UP to MiniMax-H3's 17k+5 grid at 24 fps (minimum 5)."""
    count = max(5, int(n))
    while count % 17 != 5:
        count += 1
    return count


def video_latent_t(frame_count: int) -> int:
    """Return video latent temporal length matching nodes_minimax_h3.video_latent_t."""
    fc = int(frame_count)
    if fc <= 5:
        return 2
    return ((fc - 5) // 17) * 5 + 2


def h3_temporal_shape(length: int) -> dict[str, int | float]:
    """Return snapped frame count, video/audio latent lengths, and clip duration."""
    frame_count = align_h3_frames(length)
    duration_s = frame_count / float(H3_FPS)
    return {
        "frame_count": frame_count,
        "video_latent_t": video_latent_t(frame_count),
        "audio_latent_t": round(duration_s * H3_AUDIO_LATENT_FPS),
        "duration_s": round(duration_s, 6),
    }


def align_h3_canvas(width: int, height: int, *, max_pixels: int = H3_MAX_PIXELS) -> tuple[int, int]:
    """Round canvas dimensions to multiples of 32 and clamp area to max_pixels."""
    w = max(H3_CANVAS_MULTIPLE, int(width))
    h = max(H3_CANVAS_MULTIPLE, int(height))
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / float(w * h))
        w = max(H3_CANVAS_MULTIPLE, int(round((w * scale) / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
        h = max(H3_CANVAS_MULTIPLE, int(round((h * scale) / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
    else:
        w = max(H3_CANVAS_MULTIPLE, int(round(w / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
        h = max(H3_CANVAS_MULTIPLE, int(round(h / H3_CANVAS_MULTIPLE)) * H3_CANVAS_MULTIPLE)
    while w * h > max_pixels and max(w, h) > H3_CANVAS_MULTIPLE:
        if w >= h:
            w -= H3_CANVAS_MULTIPLE
        else:
            h -= H3_CANVAS_MULTIPLE
    return w, h


def _clean_line(text: str) -> str:
    return " ".join(str(text or "").strip().split())


def format_dialogue_utterance(
    speaker_label: str,
    text: str,
    *,
    tone: str = "",
    language: str = "",
    voice_label: str = "",
    auto_language: bool = False,
    cutoff: bool = False,
) -> str:
    """Wrap spoken dialogue with MiniMax-H3 `<d>` tags, optional `[Language]`, and `<|cutoff|>`.

    Pass `language="Mandarin Chinese"` (or `auto_language=True`) to emit the
    recommended `<d>[Language] ...</d>` (or `<d>[Language in Voice] ...</d>`) tag.
    Leaving both unset preserves bare `<d>...</d>` for legacy caller compatibility.
    """
    cleaned = _clean_line(text)
    if not cleaned:
        return ""

    lang = _clean_line(language) or (infer_dialogue_language(cleaned) if auto_language else "")
    voice = _clean_line(voice_label)
    lang_tag = f"[{lang} in {voice}]" if (lang and voice) else (f"[{lang}]" if lang else "")

    if cleaned.startswith("<d>"):
        inner = cleaned
        if lang_tag and not _LEADING_LANG_TAG_RE.match(inner):
            inner = "<d>" + lang_tag + " " + inner[3:].lstrip()
    else:
        inner = f"<d>{lang_tag} {cleaned}</d>" if lang_tag else f"<d>{cleaned}</d>"

    if cutoff and "<|cutoff|>" not in inner:
        inner = inner + "<|cutoff|>"
    spk = _clean_line(speaker_label)
    t_lbl = _clean_line(tone)
    prefix = f"{spk} ({t_lbl}) speaks: " if t_lbl else f"{spk} speaks: "
    return prefix + inner


def compile_h3_ref2va_prompt(
    *,
    subject_definitions: list[str] | str,
    summary: str,
    retention_analysis: list[str] | str,
    detailed_description: list[str] | str,
    overall_soundscape: str,
    non_diegetic_music: str = "None; pure diegetic ambience and dialogue.",
    dialogue_lines: list[dict[str, Any]] | None = None,
    use_cutoff_marker: bool = True,
    enforce_no_speech_in_soundscape: bool = True,
    affirmative_only: bool = False,
    auto_language: bool = False,
) -> str:
    """Compile the official 6-section MiniMax-H3 Ref2VA prompt protocol.

    Guarantees all 6 canonical sections appear in order, wraps `dialogue_lines`
    in `<d>` tags (with optional `[Language]` and `<|cutoff|>`), strips
    speech/dry-voice terms from `overall_soundscape`, and optionally converts
    negative prohibition clauses into affirmative phrasing.
    """

    def _join_block(value: list[str] | str) -> str:
        if isinstance(value, str):
            raw = value.strip()
            return to_affirmative_prompt(raw) if affirmative_only else raw
        lines = []
        for item in value:
            ln = _clean_line(item)
            if affirmative_only:
                ln = to_affirmative_prompt(ln)
            if ln:
                lines.append(ln)
        return "\n".join(lines)

    subj_text = _join_block(subject_definitions)
    sum_text = to_affirmative_prompt(_clean_line(summary)) if affirmative_only else _clean_line(summary)
    ret_text = _join_block(retention_analysis)
    det_text = _join_block(detailed_description)

    rendered_dialogues: list[str] = []
    for entry in dialogue_lines or []:
        speaker = str(entry.get("speaker") or "Speaker")
        line = str(entry.get("text") or "")
        tone = str(entry.get("tone") or "")
        language = str(entry.get("language") or "")
        voice_label = str(entry.get("voice_label") or "")
        cutoff = bool(entry.get("cutoff", False))
        t_start = entry.get("t_start_s")
        t_end = entry.get("t_end_s")
        utt = format_dialogue_utterance(
            speaker,
            line,
            tone=tone,
            language=language,
            voice_label=voice_label,
            auto_language=auto_language,
            cutoff=cutoff,
        )
        if not utt:
            continue
        if t_start is not None and t_end is not None:
            utt = f"[{float(t_start):.2f}s-{float(t_end):.2f}s] {utt}"
        rendered_dialogues.append(utt)

    if rendered_dialogues:
        det_text = (det_text + "\n" + "\n".join(rendered_dialogues)).strip()

    if use_cutoff_marker and "<d>" in det_text and "<|cutoff|>" not in det_text:
        det_text = det_text.rstrip() + "<|cutoff|>"

    sound_raw = _clean_line(overall_soundscape) or "Subtle natural room tone and environmental ambience."
    sound_text = sanitize_soundscape_no_speech(sound_raw) if enforce_no_speech_in_soundscape else sound_raw
    if affirmative_only:
        sound_text = to_affirmative_prompt(sound_text) or "Subtle natural room tone and environmental ambience."
    music_text = _clean_line(non_diegetic_music) or "None; pure diegetic ambience."
    if affirmative_only:
        music_text = to_affirmative_prompt(music_text) or "Pure diegetic ambience."

    sections = (
        ("subject_definitions", subj_text),
        ("summary", sum_text),
        ("retention_analysis", ret_text),
        ("detailed_description", det_text),
        ("overall_soundscape", sound_text),
        ("non_diegetic_music", music_text),
    )
    return "\n\n".join(f"{name}:\n{body}" for name, body in sections)
