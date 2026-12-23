# SPDX-License-Identifier: Apache-2.0
"""Local OpenAI-compatible creative LLM discovery, ranking, and client (pure stdlib)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from koma_h3.wish_brain._story_room_models import CreativeModelProfile, select_story_archetype

_DEFAULT_LOCAL_ENDPOINTS: tuple[str, ...] = ("http://127.0.0.1:1234/v1", "http://127.0.0.1:11434/v1")
_NON_GENERATIVE_TOKENS: tuple[str, ...] = ("embed", "embedding", "bge-", "e5-", "rerank", "whisper", "clip", "siglip", "asr", "tts", "ocr")
_DEFAULT_CREATIVE_BOOSTS: dict[str, int] = {
    "creative": 36, "story": 34, "writer": 34, "writer-author": 32, "humanizer": 30, "novel": 32,
    "fiction": 30, "roleplay": 28, "rp": 24, "literary": 28, "qwen3.5": 28, "qwen3_5": 28,
    "gemma-4": 26, "gemma4": 26, "gemma": 22, "qwen3": 22, "glm": 20, "mistral-nemo": 22,
    "deepseek-v3": 22, "llama-3.3": 20, "yi": 16, "chat": 10, "nemo": 12, "qwen": 8,
    "mistral": 8, "llama": 7, "deepseek": 7,
}
_DEFAULT_STEM_PENALTIES: dict[str, int] = {
    "coder": -85, "codellama": -95, "starcoder": -95, "codegemma": -90, "devstral": -80,
    "math": -80, "sql": -80, "embed": -140, "rerank": -140, "whisper": -150, "clip": -150,
    "siglip": -140, "guard": -60, "reward": -60, "r1": -12,
}


def _normalize_openai_base_url(raw_url: str) -> str | None:
    text = str(raw_url or "").strip().rstrip("/")
    if not text:
        return None
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return urllib.parse.urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/") or "/v1", "", "", ""))


def discover_local_creative_endpoint(
    explicit_url: str | None = None, *, offline_only: bool = False,
    allow_external_daemon: bool = False, timeout_s: float = 1.0,
) -> tuple[str, list[str]] | None:
    if offline_only or not allow_external_daemon:
        return None
    timeout = max(0.1, min(10.0, float(timeout_s)))
    raw_cands = ([explicit_url] if explicit_url else []) + ([os.environ["KOMA_CREATIVE_LLM_URL"]] if os.environ.get("KOMA_CREATIVE_LLM_URL") else []) + list(_DEFAULT_LOCAL_ENDPOINTS)
    candidates = list(dict.fromkeys(u for c in raw_cands if (u := _normalize_openai_base_url(c))))
    for base in candidates:
        req = urllib.request.Request(f"{base}/models", headers={"Accept": "application/json"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if getattr(resp, "status", 200) >= 400:
                    continue
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, json.JSONDecodeError):
            continue
        model_ids: list[str] = []
        if isinstance(payload, Mapping):
            for key, fld in (("data", "id"), ("models", "name")):
                items = payload.get(key)
                if not model_ids and isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                    for entry in items:
                        if isinstance(entry, Mapping) and entry.get(fld):
                            model_ids.append(str(entry[fld]).strip())
                        elif isinstance(entry, str) and entry.strip():
                            model_ids.append(entry.strip())
        deduped = list(dict.fromkeys(m for m in model_ids if m))
        if deduped:
            return (base, deduped)
    return None


def _is_non_generative_model(model_id_low: str) -> bool:
    return any(tok in model_id_low for tok in _NON_GENERATIVE_TOKENS)


def _token_matches_model(tok: str, model_id_low: str) -> bool:
    if len(tok) <= 3 and tok.isascii() and tok.isalpha():
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", model_id_low))
    return tok in model_id_low


def select_creative_model(model_ids: Sequence[str], profile: CreativeModelProfile | None = None) -> str | None:
    candidates = [str(m).strip() for m in model_ids if str(m).strip()]
    if not candidates:
        return None
    explicit_pref = str(getattr(profile, "preferred_model", "") or getattr(profile, "model_id", "") or "").strip()
    if explicit_pref and explicit_pref in candidates and not _is_non_generative_model(explicit_pref.lower()):
        return explicit_pref
    extra_boosts: list[str] = []
    extra_penalties: list[str] = []
    if profile is not None:
        for attr in ("preferred_creative_families", "preferred_families", "preferred_keywords", "creative_families"):
            vals = getattr(profile, attr, None)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                extra_boosts.extend(str(v).strip().lower() for v in vals if str(v).strip())
        for attr in ("deprioritized_stem_tokens", "penalized_tokens", "avoid_keywords", "excluded_tokens", "deprioritized_families"):
            vals = getattr(profile, attr, None)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                extra_penalties.extend(str(v).strip().lower() for v in vals if str(v).strip())
    scored: list[tuple[int, int, str]] = []
    for idx, mid in enumerate(candidates):
        low = mid.lower()
        if _is_non_generative_model(low):
            continue
        score = 0
        matched = {tok for tok, w in _DEFAULT_CREATIVE_BOOSTS.items() if _token_matches_model(tok, low) and ((score := score + w) is not None)}
        score += sum(20 for tok in extra_boosts if tok not in matched and _token_matches_model(tok, low))
        penalized = {tok for tok, p in _DEFAULT_STEM_PENALTIES.items() if _token_matches_model(tok, low) and ((score := score + p) is not None)}
        score -= sum(75 for tok in extra_penalties if tok not in penalized and _token_matches_model(tok, low))
        if re.search(r"\b(?:12|14|22|24|27|32|70)b\b", low):
            score += 3
        elif re.search(r"\b(?:7|8|9)b\b", low):
            score += 2
        elif re.search(r"\b(?:0\.5|1|1\.5)b\b", low):
            score -= 6
        scored.append((score, -idx, mid))
    if not scored:
        return None
    scored.sort(reverse=True)
    return scored[0][2]


def _profile_float(profile: CreativeModelProfile | None, name: str, default: float) -> float:
    raw = getattr(profile, name, None)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _profile_int(profile: CreativeModelProfile | None, name: str, default: int) -> int:
    raw = getattr(profile, name, None)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


class OpenAICompatibleCreativeWriter:
    """Creative prose writer for OpenAI-compatible servers (no tools, no rigid json_schema)."""

    def __init__(self, base_url: str, model: str, *, profile: CreativeModelProfile | None = None, timeout_s: float = 45.0, api_key: str | None = None) -> None:
        norm = _normalize_openai_base_url(base_url)
        if not norm or not str(model or "").strip():
            raise ValueError(f"Invalid creative LLM endpoint/model: {base_url!r}, {model!r}")
        self.base_url, self.model = norm, str(model).strip()
        self.profile = profile if profile is not None else CreativeModelProfile()
        self.timeout_s = max(1.0, min(180.0, float(timeout_s)))
        self.api_key = api_key

    @property
    def writer_kind(self) -> str:
        return "openai_compatible_creative"

    def build_request_payload(self, messages: Sequence[Mapping[str, str]], *, max_tokens: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model, "messages": [dict(m) for m in messages],
            "temperature": _profile_float(self.profile, "temperature", 0.90),
            "top_p": _profile_float(self.profile, "top_p", 0.92),
            "presence_penalty": _profile_float(self.profile, "presence_penalty", 0.35),
            "frequency_penalty": _profile_float(self.profile, "frequency_penalty", 0.25),
            "max_tokens": int(max_tokens if max_tokens is not None else _profile_int(self.profile, "max_tokens", 1600)),
        }
        if (urllib.parse.urlparse(self.base_url).hostname or "").lower() in ("127.0.0.1", "localhost", "::1"):
            payload["repeat_penalty"] = _profile_float(self.profile, "repeat_penalty", 1.08)
            payload["min_p"] = _profile_float(self.profile, "min_p", 0.05)
        return payload

    def _complete(self, messages: Sequence[Mapping[str, str]]) -> str:
        body = json.dumps(self.build_request_payload(messages), ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        choices = data.get("choices") if isinstance(data, Mapping) else None
        msg = choices[0].get("message") if (isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping)) else None
        content = msg.get("content") if isinstance(msg, Mapping) else ""
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Creative LLM returned empty content.")
        return content.strip()

    def complete(self, prompt: str, *, system_prompt: str = "") -> str:
        msgs = ([{"role": "system", "content": system_prompt.strip()}] if system_prompt.strip() else []) + [{"role": "user", "content": str(prompt or "").strip()}]
        return self._complete(msgs)

    def draft_creative_treatment(self, wish_text: str, *, archetype_hint: str = "", reflection_notes: str = "", archetype: str = "", block_count: int = 4, block_durations_s: Sequence[float] = (), language: str = "zh", constraints_brief: str = "") -> str:
        eff_arch = archetype or archetype_hint or select_story_archetype(wish_text)
        dur_hint = ", ".join(f"{float(d):.1f}s" for d in block_durations_s) if block_durations_s else f"{block_count} blocks"
        sys_p = "你是一名克制、有幽默感与画面感的动画编剧。只用自然散文创作，不要输出 JSON，不要套 AI 腔。单高潮原则：全片只保留一个核心反转高潮；前段埋道具或话头，后段回收。用轻量标题分段：【标题】【主题】【冲突】【道具】【伏笔】【反转】【高潮】【台词】【节拍】【结局】。"
        notes_line = f"\n编辑重点：{reflection_notes}" if reflection_notes.strip() else ""
        usr_p = f"用户愿望：{wish_text}\n叙事类型：{eff_arch} | 语言：{language} | 段落数：{block_count}（时长：{dur_hint}）\n约束精简：{constraints_brief or '贴合愿望本身，禁止编造与愿望无关的雨伞/雨夜/走廊模板。'}{notes_line}\n请自由发挥，写一版可直接拍成动画短片的故事梗概与带潜台词的短对白。"
        return self._complete([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}])

    def rewrite_with_editorial_notes(self, draft_text: str, editorial_notes: str, *, wish_text: str = "", archetype: str = "", block_count: int = 4, block_durations_s: Sequence[float] = (), language: str = "zh") -> str:
        del block_durations_s
        eff_arch = archetype or (select_story_archetype(wish_text) if wish_text else "")
        sys_p = "你是一名擅长二稿删改的动画总编。根据编辑意见重写上一稿，保留鲜活人味与画面动作，不要输出 JSON，禁用 AI 陈词滥调。继续使用【标题】【主题】【冲突】【道具】【伏笔】【反转】【高潮】【台词】【节拍】【结局】分段。"
        usr_p = (f"原愿望：{wish_text}\n" if wish_text else "") + (f"类型：{eff_arch} | 语言：{language} | 目标段落数：{block_count}\n" if eff_arch else "") + f"上一稿：\n{draft_text}\n\n编辑复盘意见：\n{editorial_notes}\n\n请直接输出修改后的完整故事稿，保证单一高潮、前后因果闭环、潜台词克制。"
        return self._complete([{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}])
