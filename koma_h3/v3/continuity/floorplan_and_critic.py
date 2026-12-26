# SPDX-License-Identifier: Apache-2.0
"""Wave 3 scene floorplan lock, multimodal video+audio critic loop, and unified room acoustics (pure stdlib at import; NumPy/audio DSP lazy)."""
from __future__ import annotations
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import json, math, re
from typing import Any, Protocol
from koma_h3.v3.ir.shot_graph_v3 import ShotGraphV3, ShotNodeV3, diff_shot_graphs
VALID_LIGHT_SIDES: tuple[str, ...] = ("screen-left", "screen-right", "center")
PROP_MASS_HPF_HZ: dict[str, float] = {"light_prop": 250.0, "medium_prop": 100.0, "heavy_impact": 35.0}
CRITIC_PATCH_WHITELIST: tuple[str, ...] = ("frame_count", "clean_visual_prompt", "keyframe_instant_prompt", "motion_process_prompt", "dialogue_text", "emotion_arc_tag", "cadence_mode", "trim_head_frames", "trim_tail_frames", "audio_in_offset_ms", "audio_out_tail_ms", "listener_silent_action", "end_state_ongoing_motion", "continuity_ambient_bed", "director_rationale", "seed")
CRITIC_AXES: tuple[str, ...] = ("freeze_and_stutter", "spatial_and_prop_continuity", "blocking_and_dialogue_alignment", "audio_gravity_and_space")
DIRECTOR_CRITIC_AXES: tuple[str, ...] = ("story_turn_and_stakes", "dialogue_subtext_and_voice", "cinematography_and_pacing", "acting_business_and_reaction")
ALL_CRITIC_AXES: tuple[str, ...] = CRITIC_AXES + DIRECTOR_CRITIC_AXES
def _reject_nonfinite(tok: str) -> Any: raise ValueError(f"Non-RFC8259 JSON constant rejected: {tok}")
def _strict_json_value(obj: Any) -> Any:
    try: raw = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc: raise ValueError(f"Value is not strict RFC-8259 JSON: {exc}") from exc
    return json.loads(raw, parse_constant=_reject_nonfinite)
def _nonempty(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip(): raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()
def _finite_bounded(val: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)): raise ValueError(f"{name} must be numeric, got {val!r}")
    out = float(val)
    if not (math.isfinite(out) and lo <= out <= hi): raise ValueError(f"{name} must be finite in [{lo}, {hi}], got {val!r}")
    return out
def _str_tuple(val: Any, name: str) -> tuple[str, ...]:
    if isinstance(val, (str, bytes)) or not isinstance(val, Sequence): raise ValueError(f"{name} must be a sequence of non-empty strings")
    if any(not isinstance(x, str) or not x.strip() for x in val): raise ValueError(f"{name} entries must be non-empty strings")
    return tuple(x.strip() for x in val)
_PATHISH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|[/\\]|\.(?:png|jpe?g|webp|mp4|wav|flac)\b|data:[a-z]+/)", re.IGNORECASE)
def _clean_frag(text: Any, *, allow_time_colon: bool = False) -> str:
    s = _PATHISH_RE.sub(" ", str(text or "").replace("_", " "))
    s = re.sub(r"(?<!\d):|:(?!\d)", " ", s) if allow_time_colon else s.replace(":", " ")
    return re.sub(r"\s+", " ", re.sub(r"[;；,，。!?！？\n\r\t]+", " ", s)).strip()
def _validate_uri(uri: Any, name: str) -> str:
    if not isinstance(uri, str) or not uri.strip() or uri != uri.strip(): raise ValueError(f"{name} must be a clean non-empty URI string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in uri): raise ValueError(f"{name} must not contain control characters")
    if any(p == ".." for p in uri.replace("\\", "/").split("/")) or "%2e%2e" in uri.lower(): raise ValueError(f"{name} must not contain '..' traversal segments")
    if re.match(r"^[A-Za-z]:[\\/]", uri) or uri.startswith("\\\\"): raise ValueError(f"{name} must not be an absolute local OS path")
    return uri
def _validate_patch_op(op: Any, idx: int = 0) -> dict[str, Any]:
    if not isinstance(op, Mapping): raise ValueError(f"targeted_patch_ops[{idx}] must be an object")
    clean = _strict_json_value(dict(op)); shot_id = clean.get("shot_id")
    if not isinstance(shot_id, str) or not shot_id.strip(): raise ValueError(f"targeted_patch_ops[{idx}] missing non-empty shot_id")
    fields = set(clean) - {"shot_id"}; bad = sorted(fields - set(CRITIC_PATCH_WHITELIST))
    if bad: raise ValueError(f"targeted_patch_ops[{idx}] contains non-whitelisted fields: {bad}")
    if not fields: raise ValueError(f"targeted_patch_ops[{idx}] has no patch fields")
    clean["shot_id"] = shot_id.strip(); return clean
def _resolve_room_fields(floorplan: SceneFloorplanLock | Mapping[str, Any] | None) -> tuple[str, float, float]:
    if floorplan is None: return "wooden_workshop", 0.38, 0.16
    if isinstance(floorplan, SceneFloorplanLock): return floorplan.acoustic_space_preset, floorplan.room_t60_s, floorplan.room_wet_mix
    if not isinstance(floorplan, Mapping): raise ValueError("floorplan must be SceneFloorplanLock, mapping, or None")
    name = floorplan.get("acoustic_space_preset", "wooden_workshop")
    if not isinstance(name, str) or not name.strip(): raise ValueError("floorplan.acoustic_space_preset must be a non-empty string")
    return name.strip(), _finite_bounded(floorplan.get("room_t60_s", 0.38), "room_t60_s", 0.08, 2.5), _finite_bounded(floorplan.get("room_wet_mix", 0.16), "room_wet_mix", 0.06, 0.40)
_CJK_CHUNK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
_ASCII_WORD_RE = re.compile(r"[a-z0-9]+")
_REQ_STOPWORDS = frozenset({"the", "a", "an", "of", "in", "on", "at", "to", "and", "or", "is", "be", "with", "shot", "frame"})
_VISUAL_FIELDS = ("clean_visual_prompt", "keyframe_instant_prompt", "motion_process_prompt", "listener_silent_action", "end_state_ongoing_motion")
_DIALOGUE_COMMAND_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"(?:把|将)?手(?:掌|指)?(?:举|抬|伸|亮|拿|放)(?:到|向|在)?.{0,8}(?:灯|光|亮)", r"举到灯下", r"(?:把手举|举起手|抬起手|伸出手|摊开手|手举起来)",
    r"(?:hold|raise|lift|show|extend|present)\s+(?:me\s+|out\s+)?(?:your|the|his|her|their)\s+hand", r"hand\s+(?:under|beneath|into)\s+(?:the\s+)?(?:lamp|light)",
    r"(?:show|present|reveal|produce)\s+(?:me\s+)?(?:the\s+)?(?:prop|evidence|watch|locket|item)", r"(?:出示|拿出|亮出|展示).{0,6}(?:道具|证据|怀表|表)",
))
_VISUAL_REVEAL_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\b(?:raises?|lifts?|holds?|extends?|shows?|presents?|outstretches?|offers?|turns?)\b[^.\n]{0,40}\b(?:hand|hands|palm|fingers|wrist)\b",
    r"\b(?:hand|hands|palm|fingers|wrist)\b[^.\n]{0,40}\b(?:raised|lifted|held\s+out|outstretched|extended|under\s+(?:the\s+)?(?:lamp|light)|beneath\s+(?:the\s+)?(?:lamp|light)|catches?\s+(?:the\s+)?light|turns?\s+(?:palm|hand))\b",
    r"\b(?:hand|palm|wrist)\s+(?:dips?|enters?|slides?|moves?)\s+(?:into|under|beneath)\s+(?:the\s+)?(?:lamp|light|glow)\b",
    r"\b(?:reveals?|revealed|shows?|shown|displays?|displayed|presents?|presented)\b[^.\n]{0,40}\b(?:evidence|prop|object|watches?|watch|locket|seal|token|item|clue|hands?|palm)\b",
    r"(?:伸手|举起|抬手|把手|摊开|伸出|举起手|抬起手|手掌|手指)[^。\n]{0,12}(?:灯下|灯前|灯光|亮处|展示|亮出|露出|摊开)", r"(?:展示|亮出|露出|呈现|举起|打开|摊开)[^。\n]{0,10}(?:怀表|道具|证据|手掌|手心|物件)",
    r"(?:另一只手|对方的手|画外的手|听者的手|目标的手|手部特写|手掌特写)",
))
_VISUAL_CONTRADICTION_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in (
    r"\bhands?\s+(?:stay|stays|remain|remains|rest|rests|kept|hidden)\s+(?:down|at\s+(?:his|her|their)\s+sides?|in\s+(?:his|her|their)\s+pockets?|out\s+of\s+sight|behind\s+(?:his|her|their)\s+back)\b",
    r"(?:双手|手|手掌)(?:始终|一直|仍然)?(?:垂下|放下|藏在|缩回|背在身后)",
))
def _requirement_matches(req: str, corpus_low: str) -> bool:
    norm = re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", str(req or "").lower())).strip()
    if not norm: return False
    if norm in corpus_low: return True
    words = [w for w in _ASCII_WORD_RE.findall(norm) if (len(w) >= 2 or w.isdigit()) and w not in _REQ_STOPWORDS]
    chunks = _CJK_CHUNK_RE.findall(norm)
    if not words and not chunks: return False
    for w in words:
        if not (w in corpus_low or (w.endswith("s") and w[:-1] in corpus_low) or (len(w) >= 4 and (w + "s") in corpus_low)): return False
    for chunk in chunks:
        if chunk in corpus_low: continue
        if len(chunk) <= 2: return False
        bigrams = [chunk[i:i + 2] for i in range(len(chunk) - 1)]
        if sum(1 for bg in bigrams if bg in corpus_low) < max(1, math.ceil(0.6 * len(bigrams))) and sum(1 for ch in chunk if ch in corpus_low) < 0.8 * len(chunk): return False
    return True
def _shot_field(shot: Any, key: str) -> Any: return shot.get(key, "") if isinstance(shot, Mapping) else getattr(shot, key, "")
def _visual_corpus_low(shots: Sequence[Any]) -> str:
    return "\n".join(str(_shot_field(s, k)) for s in shots for k in _VISUAL_FIELDS if _shot_field(s, k)).lower()
@dataclass(frozen=True)
class SceneFloorplanLock:
    """Scene-level spatial, prop-continuity, and acoustic floorplan lock for v3 shots."""
    scene_id: str
    axis_180_camera_side: str
    practical_light_anchor: str
    practical_light_side: str = "screen-left"
    prop_state_machine: dict[str, dict[str, str]] = field(default_factory=dict)
    forbidden_clutter_props: tuple[str, ...] = ()
    visual_evidence_requirements: tuple[str, ...] = ()
    acoustic_space_preset: str = "wooden_workshop"
    room_t60_s: float = 0.38
    room_wet_mix: float = 0.16
    def __post_init__(self) -> None:
        for f in ("scene_id", "axis_180_camera_side", "practical_light_anchor"): object.__setattr__(self, f, _nonempty(getattr(self, f), f"SceneFloorplanLock.{f}"))
        if self.practical_light_side not in VALID_LIGHT_SIDES: raise ValueError(f"practical_light_side must be one of {VALID_LIGHT_SIDES}, got {self.practical_light_side!r}")
        if not isinstance(self.prop_state_machine, Mapping): raise ValueError("prop_state_machine must be a mapping of prop -> state mapping")
        psm: dict[str, dict[str, str]] = {}
        for prop, state in self.prop_state_machine.items():
            pn = _nonempty(prop, "prop_state_machine key")
            if not isinstance(state, Mapping): raise ValueError(f"prop_state_machine[{pn!r}] must be a mapping")
            clean: dict[str, str] = {}
            for sk, sv in state.items():
                if not isinstance(sk, str) or not sk.strip(): raise ValueError("prop state keys must be non-empty strings")
                if isinstance(sv, bool) or not isinstance(sv, (str, int, float)) or (isinstance(sv, float) and not math.isfinite(sv)): raise ValueError(f"prop state {pn}.{sk} must be a finite string/number")
                clean[sk.strip()] = str(sv).strip()
            psm[pn] = clean
        object.__setattr__(self, "prop_state_machine", psm)
        object.__setattr__(self, "forbidden_clutter_props", _str_tuple(self.forbidden_clutter_props, "forbidden_clutter_props"))
        object.__setattr__(self, "visual_evidence_requirements", _str_tuple(self.visual_evidence_requirements, "visual_evidence_requirements"))
        object.__setattr__(self, "acoustic_space_preset", _nonempty(self.acoustic_space_preset, "SceneFloorplanLock.acoustic_space_preset"))
        object.__setattr__(self, "room_t60_s", _finite_bounded(self.room_t60_s, "SceneFloorplanLock.room_t60_s", 0.08, 2.5))
        object.__setattr__(self, "room_wet_mix", _finite_bounded(self.room_wet_mix, "SceneFloorplanLock.room_wet_mix", 0.06, 0.40))
    def to_dict(self) -> dict[str, Any]:
        return {"scene_id": self.scene_id, "axis_180_camera_side": self.axis_180_camera_side, "practical_light_anchor": self.practical_light_anchor, "practical_light_side": self.practical_light_side, "prop_state_machine": {k: dict(v) for k, v in self.prop_state_machine.items()}, "forbidden_clutter_props": list(self.forbidden_clutter_props), "visual_evidence_requirements": list(self.visual_evidence_requirements), "acoustic_space_preset": self.acoustic_space_preset, "room_t60_s": self.room_t60_s, "room_wet_mix": self.room_wet_mix}
    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | str) -> "SceneFloorplanLock":
        if isinstance(raw, str):
            try: data = json.loads(raw.lstrip("\ufeff"), parse_constant=_reject_nonfinite)
            except json.JSONDecodeError as exc: raise ValueError(f"SceneFloorplanLock.from_dict invalid JSON: {exc}") from exc
        elif isinstance(raw, Mapping): data = _strict_json_value(dict(raw))
        else: raise ValueError("SceneFloorplanLock.from_dict expects a mapping or JSON object string")
        if not isinstance(data, dict): raise ValueError("SceneFloorplanLock JSON root must be an object")
        for key in ("scene_id", "axis_180_camera_side", "practical_light_anchor"):
            if key not in data: raise ValueError(f"SceneFloorplanLock.{key} is required")
        known = ("scene_id", "axis_180_camera_side", "practical_light_anchor", "practical_light_side", "prop_state_machine", "forbidden_clutter_props", "visual_evidence_requirements", "acoustic_space_preset", "room_t60_s", "room_wet_mix")
        return cls(**{k: data[k] for k in known if k in data})
    def to_prompt_lock_clause(self, shot_id: str = "", prop_overrides: Mapping[str, Mapping[str, str]] | None = None, *, active_props: Sequence[str] | None = None) -> str:
        """Return an affirmative, path-free spatial lock clause for H3 prompts."""
        axis, anchor = _clean_frag(self.axis_180_camera_side) or "camera-left", _clean_frag(self.practical_light_anchor) or "practical lamp"
        allowed_props = {str(p).strip() for p in active_props if str(p).strip()} if active_props is not None else None
        props: dict[str, dict[str, str]] = {}
        for k, v in self.prop_state_machine.items():
            if allowed_props is not None and k not in allowed_props:
                continue
            nk = _clean_frag(k)
            if nk and isinstance(v, Mapping): props[nk] = {str(sk).strip(): str(sv).strip() for sk, sv in v.items()}
        if prop_overrides:
            if not isinstance(prop_overrides, Mapping): raise ValueError("prop_overrides must be a mapping")
            for pkey, pstate in prop_overrides.items():
                if not isinstance(pstate, Mapping): raise ValueError(f"prop_overrides[{pkey!r}] must be a mapping")
                np_name = _clean_frag(pkey)
                if np_name: props[np_name] = {**props.get(np_name, {}), **{str(sk).strip(): str(sv).strip() for sk, sv in pstate.items()}}
        prop_bits: list[str] = []
        for name_p, state in props.items():
            bits: list[str] = []
            for key, val in state.items():
                k, v = _clean_frag(key).lower(), _clean_frag(val, allow_time_colon=True)
                if not v or k in ("mass class", "mass"): continue
                if k == "lid": bits.append(f"{v} lid")
                elif k in ("hands time", "time"): bits.append(f"hands at {v}")
                elif k == "holder": bits.append(f"{'resting on' if v.lower() in {'desk', 'table', 'workbench', 'bench', 'pedestal', 'floor', 'shelf', 'ground'} else 'held by'} {v}")
                else: bits.append(f"{k} {v}")
            if bits: prop_bits.append(f"{name_p} locked with " + " and ".join(bits))
        sid = _clean_frag(shot_id)
        segments = [(f"Shot {sid} " if sid else "The ") + f"camera stays on the {axis} side of the 180-degree axis", f"the practical light from {anchor} glows from {self.practical_light_side}"]
        if prop_bits: segments.append("prop continuity keeps " + " and ".join(prop_bits))
        segments.append("the setting stays clean and uncluttered with open breathing room")
        return ", ".join(segments) + "."
    def audit_shot_script_evidence(self, shots: Sequence[Any], *, observed_prop_counts: Mapping[str, int] | None = None, max_prop_count: int = 2) -> dict[str, Any]:
        """Audit shot visual/motion prompts for required evidence, dialogue-command blocking, and optional visual prop counts."""
        shot_list = list(shots or ()); corpus = _visual_corpus_low(shot_list)
        missing = [req for req in self.visual_evidence_requirements if not _requirement_matches(req, corpus)]
        defects: list[str] = []
        if missing: defects.append("missing_visual_evidence_shot")
        has_command = any(str(_shot_field(s, "dialogue_text") or "").strip() and any(p.search(str(_shot_field(s, "dialogue_text"))) for p in _DIALOGUE_COMMAND_PATTERNS) for s in shot_list)
        if has_command and (any(p.search(corpus) for p in _VISUAL_CONTRADICTION_PATTERNS) or not any(p.search(corpus) for p in _VISUAL_REVEAL_PATTERNS)):
            defects.append("blocking_dialogue_mismatch")
        prop_violations: list[dict[str, Any]] = []
        if observed_prop_counts is not None:
            for key, raw_cnt in observed_prop_counts.items():
                if isinstance(raw_cnt, bool) or not isinstance(raw_cnt, int) or raw_cnt < 0:
                    raise ValueError(f"observed_prop_counts[{key!r}] must be a non-bool int >= 0")
                psm_entry = self.prop_state_machine.get(str(key), {})
                cap = int(psm_entry["max_count"]) if "max_count" in psm_entry and str(psm_entry["max_count"]).isdigit() else int(max_prop_count)
                if raw_cnt > cap:
                    prop_violations.append({"key": str(key), "observed": raw_cnt, "max_expected": cap})
            if prop_violations:
                defects.append("visual_prop_count_overflow")
        result: dict[str, Any] = {"passed": not defects, "defects": defects, "missing_evidence": missing, "checked_shots": len(shot_list)}
        if observed_prop_counts is not None:
            result["prop_count_violations"] = prop_violations
        json.dumps(result, ensure_ascii=False, allow_nan=False); return result
class MultimodalCriticProtocol(Protocol):
    """Protocol for critics that watch draft video and listen to draft audio directly."""
    def evaluate_draft(self, review_packet: Mapping[str, Any]) -> Mapping[str, Any]: ...
@dataclass(frozen=True)
class MultimodalCriticVerdict:
    """Validated multimodal critic verdict with whitelist-guarded patch ops."""
    overall_pass: bool
    axis_scores: dict[str, dict[str, Any]]
    defects: tuple[str, ...]
    targeted_patch_ops: tuple[dict[str, Any], ...]
    critic_backend: str
    draft_uri: str = ""
    summary: str = ""
    def __post_init__(self) -> None:
        if not isinstance(self.overall_pass, bool): raise ValueError("MultimodalCriticVerdict.overall_pass must be a bool")
        if not isinstance(self.axis_scores, Mapping): raise ValueError("MultimodalCriticVerdict.axis_scores must be a mapping")
        axes: dict[str, dict[str, Any]] = {}
        for name, entry in self.axis_scores.items():
            if not isinstance(name, str) or not isinstance(entry, Mapping): raise ValueError("axis_scores must map axis names to objects")
            axes[name] = _strict_json_value(dict(entry))
        object.__setattr__(self, "axis_scores", axes)
        if isinstance(self.defects, (str, bytes)) or not isinstance(self.defects, Sequence) or any(not isinstance(x, str) or not x.strip() for x in self.defects): raise ValueError("defects must be a sequence of non-empty strings")
        object.__setattr__(self, "defects", tuple(x.strip() for x in self.defects))
        if isinstance(self.targeted_patch_ops, (str, bytes)) or not isinstance(self.targeted_patch_ops, Sequence) or any(not isinstance(x, Mapping) for x in self.targeted_patch_ops): raise ValueError("targeted_patch_ops must be a sequence of objects")
        object.__setattr__(self, "targeted_patch_ops", tuple(_strict_json_value(dict(x)) for x in self.targeted_patch_ops))
        backend = str(self.critic_backend or "").strip() or "qwen25_omni_7b"; uri = str(self.draft_uri or "").strip()
        if uri: uri = _validate_uri(uri, "draft_uri")
        object.__setattr__(self, "critic_backend", backend); object.__setattr__(self, "draft_uri", uri)
        if not isinstance(self.summary, str): raise ValueError("MultimodalCriticVerdict.summary must be a string")
    def to_dict(self) -> dict[str, Any]:
        payload = {"passed": self.overall_pass, "overall_pass": self.overall_pass, "axis_scores": {k: dict(v) for k, v in self.axis_scores.items()}, "defects": list(self.defects), "targeted_patch_ops": [dict(op) for op in self.targeted_patch_ops], "critic_backend": self.critic_backend, "draft_uri": self.draft_uri, "summary": self.summary}
        json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload
def _strip_json_fences(raw: str) -> str:
    text = raw.strip().lstrip("\ufeff")
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip() == "```": lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text
def parse_multimodal_critic_response(raw: str | Mapping[str, Any], *, critic_backend: str = "qwen25_omni_7b", draft_uri: str = "", require_director_axes: bool = False) -> MultimodalCriticVerdict:
    """Strict fail-closed parser for 4-axis technical or 8-axis director+technical critic JSON responses."""
    if isinstance(raw, Mapping): payload = _strict_json_value(dict(raw))
    elif isinstance(raw, str):
        text = _strip_json_fences(raw)
        if not text: raise ValueError("critic response is empty")
        try: payload = json.loads(text, parse_constant=_reject_nonfinite)
        except json.JSONDecodeError as exc: raise ValueError(f"critic response is not strict RFC-8259 JSON: {exc}") from exc
    else: raise ValueError("critic response must be a JSON string or mapping")
    if not isinstance(payload, dict): raise ValueError("critic response root must be a JSON object")
    overall_raw = payload.get("overall_pass")
    if not isinstance(overall_raw, bool): raise ValueError("critic response requires boolean overall_pass")
    axes_raw = payload.get("axis_scores")
    if not isinstance(axes_raw, Mapping): raise ValueError("critic response requires axis_scores object")
    check_director = bool(require_director_axes or any(a in axes_raw for a in DIRECTOR_CRITIC_AXES))
    req_axes = ALL_CRITIC_AXES if check_director else CRITIC_AXES
    axis_scores: dict[str, dict[str, Any]] = {}
    for axis in req_axes:
        entry = axes_raw.get(axis)
        if not isinstance(entry, Mapping): raise ValueError(f"critic response missing axis {axis!r}")
        if not isinstance(entry.get("passed"), bool): raise ValueError(f"critic axis {axis!r} requires boolean passed")
        axis_scores[axis] = _strict_json_value(dict(entry))
    defects_raw = payload.get("defects", [])
    if not isinstance(defects_raw, list) or not all(isinstance(d, str) and d.strip() for d in defects_raw): raise ValueError("critic response defects must be a list of non-empty strings")
    ops_raw = payload.get("targeted_patch_ops", [])
    if not isinstance(ops_raw, list): raise ValueError("critic response targeted_patch_ops must be a list")
    ops = [_validate_patch_op(op, idx) for idx, op in enumerate(ops_raw)]
    defects = tuple(d.strip() for d in defects_raw)
    overall = bool(overall_raw and all(axis_scores[a]["passed"] is True for a in req_axes) and not defects)
    backend = str(critic_backend or payload.get("critic_backend") or "qwen25_omni_7b").strip() or "qwen25_omni_7b"
    uri = str(draft_uri or payload.get("draft_uri") or "").strip()
    if uri: uri = _validate_uri(uri, "draft_uri")
    summary = payload.get("summary", "")
    if not isinstance(summary, str): raise ValueError("critic response summary must be a string")
    return MultimodalCriticVerdict(overall, axis_scores, defects, tuple(ops), backend, uri, summary)
def build_qwen_omni_critic_prompt(graph_dict: Mapping[str, Any], floorplan: SceneFloorplanLock | Mapping[str, Any] | None = None, physics_report: Mapping[str, Any] | None = None, *, include_director_axes: bool = True, drama_bible: Mapping[str, Any] | None = None, cinema_plan: Sequence[Mapping[str, Any]] | None = None) -> str:
    """Build the 4- or 8-axis director-critic prompt instructing Qwen2.5-Omni-7B / host VLM to watch and listen."""
    g = graph_dict.to_dict() if hasattr(graph_dict, "to_dict") else dict(graph_dict)
    keys = ("shot_id", "beat_role", "frame_count", "cadence_mode", "has_dialogue", "speaker_id", "dialogue_text", "clean_visual_prompt", "keyframe_instant_prompt", "motion_process_prompt", "blocking_geometry", "practical_light_source", "continuity_ambient_bed")
    shots = [{k: (str(s.get(k, ""))[:400] if isinstance(s.get(k, ""), str) else s.get(k)) for k in keys} for s in (g.get("shots") or []) if isinstance(s, Mapping)]
    if isinstance(floorplan, SceneFloorplanLock): fp: Any = floorplan.to_dict()
    elif isinstance(floorplan, Mapping): fp = _strict_json_value(dict(floorplan))
    elif floorplan is None: fp = None
    else: raise ValueError("floorplan must be SceneFloorplanLock, mapping, or None")
    if physics_report is None: pr: Any = None
    elif isinstance(physics_report, Mapping): pr = _strict_json_value(dict(physics_report))
    else: raise ValueError("physics_report must be a mapping or None")
    context: dict[str, Any] = {"graph": {"graph_id": g.get("graph_id", ""), "title": g.get("title", ""), "contract_hash": g.get("contract_hash", ""), "fps": g.get("fps"), "shots": shots}, "floorplan": fp, "physics_report": pr}
    if drama_bible is not None: context["drama_bible"] = _strict_json_value(dict(drama_bible))
    if cinema_plan is not None: context["cinema_plan"] = _strict_json_value([dict(p) for p in cinema_plan])
    req_axes = ALL_CRITIC_AXES if include_director_axes else CRITIC_AXES
    axis_guide = (
        "1. freeze_and_stutter: watch for frozen mouth/eyes during speech, dead freeze frames, looped or stuttering motion, cadence hold_ma abuse.\n"
        "2. spatial_and_prop_continuity: verify 180-degree camera side, practical light anchor/side, locked prop state machine, clean background, depth handover, zero double fixtures/rubbery hands.\n"
        "3. blocking_and_dialogue_alignment: match lip-sync/dialogue timing, listener silent action, and command/reaction blocking without self-contradictions.\n"
        "4. audio_gravity_and_space: listen directly for room T60/wet unity across dialogue and foley, prop mass weight, grounded contact foley, pan, intelligibility, clipping/true-peak, and Ma silence pocket.\n"
    )
    if include_director_axes:
        axis_guide += (
            "5. story_turn_and_stakes: verify clear setup, escalating push-pull tension, and an earned polarity reversal/reveal.\n"
            "6. dialogue_subtext_and_voice: judge natural spoken Mandarin, subtext gap (surface vs hidden want), zero AI epigrams, and distinct character age/pitch contrast.\n"
            "7. cinematography_and_pacing: verify varied shot scales (WS/MS -> OTS-A/OTS-B -> INSERT -> ECU), J/L-cut or match-on-action bridges, no slam-cuts, and closing slow push-in micro-motion.\n"
            "8. acting_business_and_reaction: verify concrete physical prop business and readable listener (Uke) micro-reactions matching spoken beats.\n"
        )
    schema = {"overall_pass": False, "axis_scores": {a: {"passed": False, "timestamps_s": [0.0], "evidence": ["..."], "notes": ""} for a in req_axes}, "defects": ["axis_or_shot@timestamp: concrete defect"], "targeted_patch_ops": [{"shot_id": "S01", "clean_visual_prompt": "..."}], "summary": "..."}
    return (
        "You are the open-koma Wave 4 director-critic (Qwen2.5-Omni-7B or MCP host multimodal model).\n"
        "WATCH the draft video directly and LISTEN to the draft audio track directly. Base every axis verdict on concrete observed timestamps and visual/audio evidence, not on prompt text alone.\n"
        f"Judge all {len(req_axes)} mandatory axes independently:\n" + axis_guide +
        "overall_pass is true ONLY when every axis passed is true and defects is empty.\n"
        "Return ONLY one strict RFC-8259 JSON object (no markdown fences, no NaN/Infinity) with keys overall_pass, axis_scores, defects, targeted_patch_ops, summary.\n"
        "Schema example:\n" + json.dumps(schema, ensure_ascii=False, allow_nan=False) + "\n"
        "Each targeted_patch_ops entry MUST have shot_id plus one or more of these whitelisted fields only: " + ", ".join(CRITIC_PATCH_WHITELIST) + ".\n"
        "Never propose backend_id, license_policy, engine_tier, speaker_id, or any field outside the whitelist.\n"
        "REVIEW CONTEXT (strict JSON):\n" + json.dumps(context, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
def build_draft_review_packet(graph: Any, *, draft_video_uri: str, physics_report: Mapping[str, Any], floorplan: SceneFloorplanLock | Mapping[str, Any] | None = None, review_strip_uris: Sequence[str] = (), drama_bible: Mapping[str, Any] | None = None, cinema_plan: Sequence[Mapping[str, Any]] | None = None, include_director_axes: bool = True) -> dict[str, Any]:
    """Build a strict RFC-8259 JSON review bundle for a multimodal critic."""
    g = graph.to_dict() if hasattr(graph, "to_dict") else _strict_json_value(dict(graph))
    if not isinstance(g, Mapping): raise ValueError("graph must serialize to a mapping")
    g = dict(g); graph_id, contract_hash = _nonempty(g.get("graph_id"), "graph_id"), _nonempty(g.get("contract_hash"), "contract_hash")
    video_uri = _validate_uri(draft_video_uri, "draft_video_uri")
    if isinstance(review_strip_uris, (str, bytes)) or not isinstance(review_strip_uris, Sequence): raise ValueError("review_strip_uris must be a sequence of URI strings")
    strips = [_validate_uri(u, f"review_strip_uris[{i}]") for i, u in enumerate(review_strip_uris)]
    fp_lock: SceneFloorplanLock | None = None
    if floorplan is not None:
        if isinstance(floorplan, SceneFloorplanLock): fp_lock = floorplan
        elif isinstance(floorplan, Mapping): fp_lock = SceneFloorplanLock.from_dict(floorplan)
        else: raise ValueError("floorplan must be SceneFloorplanLock, mapping, or None")
    if not isinstance(physics_report, Mapping): raise ValueError("physics_report must be a mapping")
    clean_phys = _strict_json_value(dict(physics_report))
    packet = {"graph_id": graph_id, "contract_hash": contract_hash, "draft_video_uri": video_uri, "review_strip_uris": strips, "floorplan": fp_lock.to_dict() if fp_lock is not None else None, "physics_report": clean_phys, "critic_prompt": build_qwen_omni_critic_prompt(g, floorplan=fp_lock, physics_report=clean_phys, include_director_axes=include_director_axes, drama_bible=drama_bible, cinema_plan=cinema_plan), "patch_whitelist": list(CRITIC_PATCH_WHITELIST), "critic_axes": list(ALL_CRITIC_AXES if include_director_axes else CRITIC_AXES)}
    json.dumps(packet, ensure_ascii=False, allow_nan=False); return packet
def apply_critic_patches_to_graph(graph: Any, verdict: MultimodalCriticVerdict | Mapping[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Apply whitelist-validated critic patch ops to a ShotGraphV3 via immutable replaces."""
    if not isinstance(graph, ShotGraphV3): raise TypeError("graph must be a ShotGraphV3 instance")
    if isinstance(verdict, MultimodalCriticVerdict): v = verdict
    elif isinstance(verdict, Mapping): v = parse_multimodal_critic_response(verdict, critic_backend=str(verdict.get("critic_backend") or "qwen25_omni_7b"), draft_uri=str(verdict.get("draft_uri") or ""))
    else: raise ValueError("verdict must be MultimodalCriticVerdict or mapping")
    shots = list(graph.shots); index = {s.shot_id: i for i, s in enumerate(shots)}; applied: list[dict[str, Any]] = []
    int_fields = {"frame_count", "trim_head_frames", "trim_tail_frames", "audio_in_offset_ms", "audio_out_tail_ms"}
    for pos, raw_op in enumerate(v.targeted_patch_ops):
        op = _validate_patch_op(raw_op, pos); sid = op["shot_id"]
        if sid not in index: raise ValueError(f"targeted_patch_ops[{pos}] references unknown shot_id {sid!r}")
        patch = {k: val for k, val in op.items() if k != "shot_id"}; cur = shots[index[sid]]
        for fname, val in patch.items():
            if fname == "seed":
                if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0): raise ValueError(f"patch field seed for shot {sid!r} must be None or non-bool int >= 0")
            elif fname in int_fields and (isinstance(val, bool) or not isinstance(val, int)): raise ValueError(f"patch field {fname} for shot {sid!r} must be a non-bool int")
            elif fname not in int_fields and not isinstance(val, str): raise ValueError(f"patch field {fname} for shot {sid!r} must be a string")
        try: shots[index[sid]] = replace(cur, **patch)
        except ValueError as exc: raise ValueError(f"patch op {pos} for shot {sid!r} rejected: {exc}") from exc
        applied.append({"shot_id": sid, "fields": sorted(patch)})
    patched = replace(graph, shots=tuple(shots)); diff = diff_shot_graphs(graph, patched)
    report = {"changed": list(diff.get("changed", [])), "unchanged": list(diff.get("unchanged", [])), "applied_ops": applied, "base_contract_hash": graph.contract_hash, "patched_contract_hash": patched.contract_hash}
    json.dumps(report, ensure_ascii=False, allow_nan=False); return patched, report
def apply_unified_room_acoustics_plan(dx_stereo: Any, fx_stereo: Any, sr: int, *, floorplan: SceneFloorplanLock | Mapping[str, Any] | None = None, speaker_cx: float = 0.5, prop_mass_class: str = "light_prop", fx_target_dbfs: float = -28.0) -> tuple[Any, Any, dict[str, Any]]:
    """Place DX and mass-filtered FX inside one shared physical room preset (zero-bypass DSP)."""
    import numpy as np
    from koma_h3.audio_acting.adr_dsp import AcousticPreset, apply_acoustic_preset_to_array
    from koma_h3.audio_acting.stem_beds import blend_native_h3_foley_stem
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0: raise ValueError(f"sr must be a non-bool positive int, got {sr!r}")
    if isinstance(speaker_cx, bool) or not isinstance(speaker_cx, (int, float)) or not math.isfinite(float(speaker_cx)): raise ValueError(f"speaker_cx must be a finite number, got {speaker_cx!r}")
    if prop_mass_class not in PROP_MASS_HPF_HZ: raise ValueError(f"Unknown prop_mass_class {prop_mass_class!r}; expected one of {sorted(PROP_MASS_HPF_HZ)}")
    if isinstance(fx_target_dbfs, bool) or not isinstance(fx_target_dbfs, (int, float)) or not math.isfinite(float(fx_target_dbfs)): raise ValueError(f"fx_target_dbfs must be a finite number, got {fx_target_dbfs!r}")
    space_name, t60_s, wet_mix = _resolve_room_fields(floorplan)
    pan = max(-0.28, min(0.28, (float(speaker_cx) - 0.5) * 0.6)); scale = t60_s / 0.25
    early_taps = tuple((round(ms * scale, 3), amp) for ms, amp in ((12.0, 0.56), (24.0, 0.40), (38.0, 0.26)))
    preset = AcousticPreset(name=f"unified_room_{space_name}", peaking_hz=3450.0, peaking_db=-2.2, peaking_q=1.4, high_shelf_hz=10800.0, high_shelf_db=-1.8, early_taps_ms=early_taps, t60_s=t60_s, bandpass_hz=(220.0, 6200.0), wet_mix=wet_mix, default_pan=pan)
    dx_room, dx_report = apply_acoustic_preset_to_array(dx_stereo, sr, preset, pan=pan)
    fx_hp, fx_hp_report = blend_native_h3_foley_stem(fx_stereo, sr, highpass_hz=PROP_MASS_HPF_HZ[prop_mass_class], target_dbfs=float(fx_target_dbfs))
    fx_pan = 0.0; fx_room, fx_room_report = apply_acoustic_preset_to_array(fx_hp, sr, preset, pan=fx_pan)
    dx_out, fx_out = np.asarray(dx_room, dtype=np.float32), np.asarray(fx_room, dtype=np.float32)
    report = {"space_name": space_name, "room_t60_s": t60_s, "room_wet_mix": wet_mix, "prop_mass_class": prop_mass_class, "prop_highpass_hz": PROP_MASS_HPF_HZ[prop_mass_class], "speaker_cx": round(float(speaker_cx), 4), "dx_pan": round(pan, 4), "fx_pan": fx_pan, "preset": {"name": preset.name, "peaking_hz": preset.peaking_hz, "peaking_db": preset.peaking_db, "peaking_q": preset.peaking_q, "high_shelf_hz": preset.high_shelf_hz, "high_shelf_db": preset.high_shelf_db, "early_taps_ms": [[t, a] for t, a in preset.early_taps_ms], "t60_s": preset.t60_s, "bandpass_hz": list(preset.bandpass_hz), "wet_mix": preset.wet_mix, "default_pan": preset.default_pan}, "shared_room_preset_for_dx_and_fx": True, "dx_report": dx_report, "fx_highpass_report": fx_hp_report, "fx_room_report": fx_room_report, "dx_samples": int(dx_out.shape[0]), "fx_samples": int(fx_out.shape[0])}
    json.dumps(report, ensure_ascii=False, allow_nan=False); return dx_out, fx_out, report
def extract_first_json_object(raw: str) -> tuple[str, bool]:
    """Extract first balanced JSON object from raw model text, flagging any trailing garbage."""
    text = _strip_json_fences(raw)
    start = text.find("{")
    if start < 0:
        return text, False
    depth = 0; in_str = False; esc = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if esc: esc = False
            elif ch == "\\": esc = True
            elif ch == '"': in_str = False
            continue
        if ch == '"': in_str = True
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                blob = text[start:idx + 1]
                trailing = text[idx + 1:].strip()
                if trailing == "```":
                    trailing = ""
                return blob, bool(trailing)
    return text[start:], True
def build_per_shot_vlm_audit_prompt(shot_spec: Mapping[str, Any], *, expected_headcount: int, character_wardrobes: Mapping[str, str], required_props: Sequence[str] = (), forbidden_props: Sequence[str] = ()) -> str:
    """Build a focused binary per-shot VLM inspection prompt preventing 30s overload & hallucinations."""
    sid = _nonempty(shot_spec.get("shot_id"), "shot_spec.shot_id")
    schema = {"shot_id": sid, "observed_headcount": int(expected_headcount), "wardrobe_match": True, "sleeve_color_bleed": False, "footwear_match": True, "night_bg_consistent": True, "prop_state_valid": True, "defects": [], "summary": ""}
    ctx = {"shot_id": sid, "scale": str(shot_spec.get("scale", "")), "dialogue_text": str(shot_spec.get("dialogue_text", "")), "expected_headcount": int(expected_headcount), "character_wardrobes": {str(k): str(v) for k, v in character_wardrobes.items()}, "required_props": [str(p) for p in required_props], "forbidden_props": [str(p) for p in forbidden_props]}
    return (
        f"Inspect ONLY shot {sid} from the attached frames/clip. Do NOT mention or invent any other shot ID.\n"
        "Answer concretely: count visible human figures (observed_headcount), verify each character's gender/hair/outfit matches character_wardrobes (wardrobe_match), check if one character's sleeve color bleeds onto the other character (sleeve_color_bleed), verify visible footwear matches dialogue/wardrobe (footwear_match), verify the background remains consistent night lighting across all frames (night_bg_consistent), and verify required/forbidden props & states such as sealed cans not steaming (prop_state_valid).\n"
        "Return ONLY one strict RFC-8259 JSON object and STOP immediately after the closing brace:\n"
        + json.dumps(schema, ensure_ascii=False, allow_nan=False) + "\nCONTEXT:\n" + json.dumps(ctx, ensure_ascii=False, allow_nan=False)
    )
__all__ = ["ALL_CRITIC_AXES", "CRITIC_AXES", "CRITIC_PATCH_WHITELIST", "DIRECTOR_CRITIC_AXES", "PROP_MASS_HPF_HZ", "VALID_LIGHT_SIDES", "MultimodalCriticProtocol", "MultimodalCriticVerdict", "SceneFloorplanLock", "apply_critic_patches_to_graph", "apply_unified_room_acoustics_plan", "build_draft_review_packet", "build_per_shot_vlm_audit_prompt", "build_qwen_omni_critic_prompt", "extract_first_json_object", "parse_multimodal_critic_response"]
