# SPDX-License-Identifier: Apache-2.0
"""Wave 4 cinema camera grammar, acting business, ref-image sanity, cut smoothness & Ma acoustics (lazy NumPy/DSP)."""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
import re
from typing import Any

SHOT_SCALES: tuple[str, ...] = ("TITLE", "EWS", "WS", "MS", "MCU", "OTS_A", "OTS_B", "INSERT", "CU", "ECU")
CAMERA_MOVES: tuple[str, ...] = ("static_hold", "slow_push_in", "slow_pull_out", "pan_follow", "rack_focus", "handheld_micro_breath")
EDIT_BRIDGES: tuple[str, ...] = ("hard_cut", "j_cut", "l_cut", "match_on_action")
EYELINE_DIRS: tuple[str, ...] = ("look_right", "look_left", "look_down_prop", "look_lens", "none")
_SIDES: tuple[str, ...] = ("screen-left", "screen-right", "center", "two_shot")
_CLOSING_MOTION_MOVES: frozenset[str] = frozenset({"slow_push_in", "handheld_micro_breath", "rack_focus"})
_FORBID_TOUCH_RE = re.compile(r"(?:别|不要|不许|别去|勿)(?:再)?(?:碰|触|摸|动|按|抓)|\b(?:don't|do not|hands off)\s+(?:touch|grab|move|press)\b", re.IGNORECASE)
_SELF_TOUCH_RE = re.compile(r"(?:主角|他|她|少年|少女|boy|girl|speaker).{0,18}(?:按住|按在|握住|攥住|触碰|摸着|抓着|presses?|holds?|touches?|grabs?)|(?:^|[，,。\s])(?:按住|触碰|握住).{0,8}(?:表|杯|罐|道具|prop|watch|can)", re.IGNORECASE)
_STOP_OTHER_RE = re.compile(r"(?:画外|对方|阻止|挡开|拦截|offscreen|other person|blocks?|stops?)", re.IGNORECASE)


def _nonempty(val: Any, name: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be a non-empty string, got {val!r}")
    return val.strip()


def _num(val: Any, name: str, *, lo: float = 0.0, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite numeric, got {val!r}")
    out = float(val)
    if out < lo or (hi is not None and out > hi):
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {val!r}")
    return out


@dataclass(frozen=True)
class CinemaShotPlan:
    """Directed cinema framing, camera move, acting business, Uke reaction, and edit bridge."""
    shot_id: str
    scale: str
    camera_move: str
    subject_screen_side: str
    eyeline_direction: str
    duration_s: float
    acting_business: str = ""
    listener_uke_reaction: str = ""
    edit_in_bridge: str = "hard_cut"
    audio_bridge_ms: int = 0
    pre_line_ma_s: float = 0.0
    is_closing_shot: bool = False
    closing_micro_motion: str = ""
    dialogue_text: str = ""
    visual_prompt: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _nonempty(self.shot_id, "CinemaShotPlan.shot_id"))
        if self.scale not in SHOT_SCALES: raise ValueError(f"Unknown scale {self.scale!r}")
        if self.camera_move not in CAMERA_MOVES: raise ValueError(f"Unknown camera_move {self.camera_move!r}")
        if self.subject_screen_side not in _SIDES: raise ValueError(f"Unknown subject_screen_side {self.subject_screen_side!r}")
        if self.eyeline_direction not in EYELINE_DIRS: raise ValueError(f"Unknown eyeline_direction {self.eyeline_direction!r}")
        if self.edit_in_bridge not in EDIT_BRIDGES: raise ValueError(f"Unknown edit_in_bridge {self.edit_in_bridge!r}")
        dur = _num(self.duration_s, "duration_s", lo=1e-4)
        object.__setattr__(self, "duration_s", dur)
        if isinstance(self.audio_bridge_ms, bool) or not isinstance(self.audio_bridge_ms, int):
            raise ValueError("audio_bridge_ms must be a non-bool int")
        object.__setattr__(self, "pre_line_ma_s", _num(self.pre_line_ma_s, "pre_line_ma_s", lo=0.0))
        for fn in ("acting_business", "listener_uke_reaction", "closing_micro_motion", "dialogue_text", "visual_prompt"):
            object.__setattr__(self, fn, str(getattr(self, fn) or "").strip())

    def to_dict(self) -> dict[str, Any]:
        payload = {"shot_id": self.shot_id, "scale": self.scale, "camera_move": self.camera_move, "subject_screen_side": self.subject_screen_side, "eyeline_direction": self.eyeline_direction, "duration_s": self.duration_s, "acting_business": self.acting_business, "listener_uke_reaction": self.listener_uke_reaction, "edit_in_bridge": self.edit_in_bridge, "audio_bridge_ms": self.audio_bridge_ms, "pre_line_ma_s": self.pre_line_ma_s, "is_closing_shot": self.is_closing_shot, "closing_micro_motion": self.closing_micro_motion, "dialogue_text": self.dialogue_text, "visual_prompt": self.visual_prompt}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload

    def to_prompt_clause(self) -> str:
        parts = [f"{self.scale.replace('_', ' ')} framing", f"{self.camera_move.replace('_', ' ')} camera", f"subject positioned {self.subject_screen_side.replace('_', ' ')}"]
        if self.eyeline_direction != "none": parts.append(f"eyeline {self.eyeline_direction.replace('_', ' ')}")
        if self.acting_business: parts.append(self.acting_business.rstrip(".。"))
        if self.listener_uke_reaction: parts.append(f"listener reacts with {self.listener_uke_reaction.rstrip('.。')}")
        if self.closing_micro_motion: parts.append(self.closing_micro_motion.rstrip(".。"))
        return ", ".join(parts) + "."


def _coerce_plan(item: CinemaShotPlan | Mapping[str, Any]) -> CinemaShotPlan:
    return item if isinstance(item, CinemaShotPlan) else CinemaShotPlan(**dict(item))


def audit_action_dialogue_contradiction(dialogue_text: str, visual_prompt: str, acting_business: str = "") -> dict[str, Any]:
    """Detect speaker forbidding prop contact while visibly pressing/grabbing the prop themselves."""
    dlg = str(dialogue_text or "").strip()
    vis = f"{visual_prompt or ''} {acting_business or ''}".strip()
    flagged = bool(dlg and vis and _FORBID_TOUCH_RE.search(dlg) and _SELF_TOUCH_RE.search(vis) and not _STOP_OTHER_RE.search(vis))
    res = {"passed": not flagged, "defects": ["blocked_prop_self_touch_contradiction"] if flagged else []}
    json.dumps(res, ensure_ascii=False, allow_nan=False)
    return res


def audit_cinema_grammar(shot_plans: Sequence[CinemaShotPlan | Mapping[str, Any]], *, max_dialogue_shot_s: float = 5.8) -> dict[str, Any]:
    """Audit shot-scale progression, OTS eyelines, J/L/match bridges, business/Uke, contradictions, duration cap & closing micro-motion."""
    plans = [_coerce_plan(p) for p in (shot_plans or ())]
    narrative = [p for p in plans if p.scale != "TITLE"]
    if not narrative:
        return {"passed": False, "defects": ["empty_narrative_shots"], "contradictions": [], "overlong_shots": [], "scales_used": []}
    defects: list[str] = []
    scales = [p.scale for p in narrative]
    if len(narrative) >= 4 and len(set(scales)) < 3: defects.append("monotonous_shot_scale")
    ots_a = [p for p in narrative if p.scale == "OTS_A"]
    ots_b = [p for p in narrative if p.scale == "OTS_B"]
    if ots_a and ots_b and {ots_a[0].eyeline_direction, ots_b[0].eyeline_direction} != {"look_right", "look_left"}:
        defects.append("ots_eyeline_axis_mismatch")
    has_bridge = any(p.edit_in_bridge == "match_on_action" or (p.edit_in_bridge == "j_cut" and p.audio_bridge_ms <= -180) or (p.edit_in_bridge == "l_cut" and p.audio_bridge_ms >= 180) or abs(p.audio_bridge_ms) >= 180 for p in plans)
    if not has_bridge: defects.append("missing_jl_or_match_bridge")
    if any(not p.acting_business for p in narrative): defects.append("missing_acting_business")
    dlg_like = [p for p in narrative if p.dialogue_text or p.scale in ("OTS_A", "OTS_B") or p.subject_screen_side == "two_shot"]
    if dlg_like and not any(p.listener_uke_reaction for p in dlg_like): defects.append("missing_listener_uke_reaction")
    contradictions: list[str] = []
    for p in narrative:
        if not audit_action_dialogue_contradiction(p.dialogue_text, p.visual_prompt, p.acting_business)["passed"]:
            contradictions.append(p.shot_id)
    if contradictions: defects.append("action_dialogue_contradiction")
    cap_s = _num(max_dialogue_shot_s, "max_dialogue_shot_s", lo=1.0)
    overlong = [p.shot_id for p in narrative if (p.dialogue_text or p.scale in ("OTS_A", "OTS_B", "MS", "WS")) and p.duration_s > cap_s]
    if overlong: defects.append("overlong_dialogue_shot_freeze_risk")
    closing = next((p for p in reversed(narrative) if p.is_closing_shot), narrative[-1])
    if closing.camera_move not in _CLOSING_MOTION_MOVES and not closing.closing_micro_motion:
        defects.append("static_dead_closing_shot")
    rep = {"passed": not defects, "defects": defects, "contradictions": contradictions, "overlong_shots": overlong, "scales_used": sorted(set(scales)), "has_jl_or_match_bridge": has_bridge, "closing_shot_id": closing.shot_id}
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def _to_img_f32(image: Any) -> Any:
    import numpy as np
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4) or arr.shape[0] < 8 or arr.shape[1] < 8:
        raise ValueError(f"Expected image [H>=8, W>=8, 3|4], got {tuple(arr.shape)}")
    f = arr[..., :3].astype(np.float32)
    if not np.all(np.isfinite(f)): raise ValueError("image contains non-finite values")
    return np.clip(f * 255.0 if (np.issubdtype(arr.dtype, np.floating) and float(f.max()) <= 1.5) else f, 0.0, 255.0)


def _count_components(mask: Any, min_cells: int = 2) -> int:
    h, w = mask.shape
    seen = [[False] * w for _ in range(h)]
    count = 0
    for r in range(h):
        for c in range(w):
            if not mask[r, c] or seen[r][c]: continue
            q: deque[tuple[int, int]] = deque([(r, c)]); seen[r][c] = True; size = 0
            while q:
                rr, cc = q.popleft(); size += 1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = rr + dr, cc + dc
                    if 0 <= nr < h and 0 <= nc < w and mask[nr, nc] and not seen[nr][nc]:
                        seen[nr][nc] = True; q.append((nr, nc))
            if size >= min_cells: count += 1
    return count


def audit_ref_image_craft(image: Any, *, expected_light_side: str | None = None, check_night_shadow_chroma: bool = False, min_night_shadow_chroma: float = 0.24, max_fixture_peaks: int = 1) -> dict[str, Any]:
    """Pre-render ref sanity: double fixtures, light-side mismatch, crushed dead-black shadows & border blowout."""
    import numpy as np
    img = _to_img_f32(image); h, w = img.shape[:2]
    luma = (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]) / 255.0
    hot = luma > (225.0 / 255.0)
    sh, sw = min(32, h), min(56, w)
    ys, xs = np.linspace(0, h - 1, sh).astype(int), np.linspace(0, w - 1, sw).astype(int)
    peaks = _count_components(hot[np.ix_(ys, xs)], min_cells=2)
    defects: list[str] = []
    if peaks > int(max_fixture_peaks): defects.append("double_practical_fixture_suspected")
    light_cx = None
    if float(hot.mean()) >= 0.001:
        hy, hx = np.nonzero(hot); light_cx = float(hx.mean()) / max(w - 1, 1)
        if expected_light_side == "screen-left" and light_cx > 0.58: defects.append("ref_light_side_mismatch")
        elif expected_light_side == "screen-right" and light_cx < 0.42: defects.append("ref_light_side_mismatch")
    shadow_chroma = None; crushed_pct = float((luma < 0.03).mean())
    if check_night_shadow_chroma:
        cmax = img.max(axis=-1) / 255.0; cmin = img.min(axis=-1) / 255.0
        sat = np.where(cmax > 1e-5, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
        sh_mask = (luma >= 0.04) & (luma <= 0.30)
        shadow_chroma = float(sat[sh_mask].mean()) if np.any(sh_mask) else 0.0
        if shadow_chroma < float(min_night_shadow_chroma) or crushed_pct > 0.28:
            defects.append("crushed_dead_black_shadows")
    b = max(1, min(4, h // 8, w // 8))
    strips = (luma[:b, :], luma[-b:, :], luma[:, :b], luma[:, -b:])
    if any(float(s.mean()) > (245.0 / 255.0) or float(s.mean()) < (4.0 / 255.0) for s in strips):
        defects.append("border_blowout_margin")
    rep = {"passed": not defects, "defects": defects, "fixture_peaks": peaks, "light_cx": None if light_cx is None else round(light_cx, 4), "shadow_chroma_mean": None if shadow_chroma is None else round(shadow_chroma, 4), "crushed_black_pct": round(crushed_pct, 4)}
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def audit_cut_transition_smoothness(last_frame_a: Any, first_frame_b: Any, *, is_motivated_insert: bool = False, max_luma_jump: float = 38.0, max_edge_slam_ratio: float = 2.8) -> dict[str, Any]:
    """Detect unmotivated harsh luminance or edge-energy slam-cuts between adjacent shots."""
    import numpy as np
    fa, fb = _to_img_f32(last_frame_a), _to_img_f32(first_frame_b)
    la = 0.2126 * fa[..., 0] + 0.7152 * fa[..., 1] + 0.0722 * fa[..., 2]
    lb = 0.2126 * fb[..., 0] + 0.7152 * fb[..., 1] + 0.0722 * fb[..., 2]
    jump = abs(float(lb.mean()) - float(la.mean()))
    ea = float(np.mean(np.abs(np.diff(la, axis=1))) + np.mean(np.abs(np.diff(la, axis=0))))
    eb = float(np.mean(np.abs(np.diff(lb, axis=1))) + np.mean(np.abs(np.diff(lb, axis=0))))
    ratio = max(ea, eb) / max(min(ea, eb), 1.0)
    bad = (not is_motivated_insert) and (jump > float(max_luma_jump) or ratio > float(max_edge_slam_ratio))
    rep = {"passed": not bad, "defects": ["abrupt_slam_cut"] if bad else [], "luma_jump": round(jump, 2), "edge_energy_ratio": round(ratio, 3), "is_motivated_insert": bool(is_motivated_insert)}
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def _apply_scale_distance_acoustics(dx_dry: Any, dx_wet: Any, sr: int, spans: Sequence[Mapping[str, Any]]) -> tuple[Any, bool]:
    import numpy as np
    if not spans:
        return dx_wet, False
    n = len(dx_dry); wet_arr = np.asarray(dx_wet, dtype=np.float64); dry_arr = np.asarray(dx_dry, dtype=np.float64)
    out = wet_arr.copy(); gain_env = np.ones(n, dtype=np.float64); mix_env = np.full(n, 0.20, dtype=np.float64)
    prof = {"EWS": (-3.2, 0.36), "WS": (-3.0, 0.34), "MS": (0.0, 0.18), "OTS_A": (0.0, 0.18), "OTS_B": (0.0, 0.18), "MCU": (0.2, 0.16), "INSERT": (0.6, 0.12), "CU": (0.8, 0.10), "ECU": (0.8, 0.10)}
    for sp in spans:
        s0 = max(0, min(n, int(round(_num(sp["start_s"], "span.start_s", lo=0.0) * sr))))
        s1 = max(s0, min(n, int(round(_num(sp["end_s"], "span.end_s", lo=0.0) * sr))))
        g_db, w_mix = prof.get(str(sp.get("scale") or "MS").upper(), (0.0, 0.18))
        gain_env[s0:s1] = 10.0 ** (g_db / 20.0); mix_env[s0:s1] = w_mix
    win = max(1, int(round(0.04 * sr)))
    if win > 1 and n > win:
        k = np.ones(win, dtype=np.float64) / float(win)
        gain_env = np.convolve(np.pad(gain_env, (win // 2, win - 1 - win // 2), mode="edge"), k, mode="valid")
        mix_env = np.convolve(np.pad(mix_env, (win // 2, win - 1 - win // 2), mode="edge"), k, mode="valid")
    wet_only = (wet_arr - dry_arr * 0.78) * 1.4
    out = (dry_arr * (1.0 - mix_env)[:, None] + (dry_arr + wet_only) * mix_env[:, None]) * gain_env[:, None]
    return out, True

def apply_wave4_dialogue_ma_and_room_mix(dx_a_stereo: Any, dx_b_stereo: Any, fx_stereo: Any, bgm_stereo: Any, amx_stereo: Any, sr: int, *, floorplan: Any = None, ma_pockets_s: Sequence[tuple[float, float]] = (), pan_a: float = -0.16, pan_b: float = 0.16, prop_mass_class: str = "light_prop", shot_scale_spans: Sequence[Mapping[str, Any]] = ()) -> tuple[Any, dict[str, Any]]:
    """Place dual voices + mass-filtered FX in one shared room IR (optionally distance-coupled by shot scale), carve Ma pockets, and true-peak limit."""
    import numpy as np
    from koma_h3.audio_acting.adr_dsp import AcousticPreset, apply_acoustic_preset_to_array, apply_true_peak_ceiling
    from koma_h3.audio_acting.stem_beds import apply_layered_ma_pocket, blend_native_h3_foley_stem
    from koma_h3.v3.continuity.floorplan_and_critic import PROP_MASS_HPF_HZ, _resolve_room_fields
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0: raise ValueError("sr must be a positive int")
    space_name, t60_s, wet_mix = _resolve_room_fields(floorplan)
    sc = t60_s / 0.25
    preset = AcousticPreset(name=f"unified_room_{space_name}", peaking_hz=3450.0, peaking_db=-2.2, peaking_q=1.4, high_shelf_hz=10800.0, high_shelf_db=-1.8, early_taps_ms=tuple((round(m * sc, 3), a) for m, a in ((12.0, 0.56), (24.0, 0.40), (38.0, 0.26))), t60_s=t60_s, bandpass_hz=(220.0, 6200.0), wet_mix=wet_mix, default_pan=0.0)
    da, ra = apply_acoustic_preset_to_array(dx_a_stereo, sr, preset, pan=pan_a)
    db, rb = apply_acoustic_preset_to_array(dx_b_stereo, sr, preset, pan=pan_b)
    fx_hp, fxhp_r = blend_native_h3_foley_stem(fx_stereo, sr, highpass_hz=PROP_MASS_HPF_HZ[prop_mass_class], target_dbfs=-28.0)
    fx_rm, fxrm_r = apply_acoustic_preset_to_array(fx_hp, sr, preset, pan=0.0)
    n = min(len(da), len(db), len(fx_rm), len(bgm_stereo), len(amx_stereo))
    dx_sum = np.asarray(da[:n], dtype=np.float64) + np.asarray(db[:n], dtype=np.float64)
    # Apply optional scale-coupled distance acoustics (WS far/wet vs ECU close/dry)
    da_dry = np.asarray(dx_a_stereo[:n], dtype=np.float64); db_dry = np.asarray(dx_b_stereo[:n], dtype=np.float64)
    if da_dry.ndim == 1: da_dry = np.stack([da_dry, da_dry], axis=1)
    if db_dry.ndim == 1: db_dry = np.stack([db_dry, db_dry], axis=1)
    pan_a_vec = np.array([math.sqrt(max(0.0, 1.0 - pan_a)), math.sqrt(max(0.0, 1.0 + pan_a))], dtype=np.float64)
    pan_b_vec = np.array([math.sqrt(max(0.0, 1.0 - pan_b)), math.sqrt(max(0.0, 1.0 + pan_b))], dtype=np.float64)
    dx_dry_panned = da_dry * pan_a_vec[None, :] + db_dry * pan_b_vec[None, :]
    dx_sum, dist_applied = _apply_scale_distance_acoustics(dx_dry_panned, dx_sum, sr, shot_scale_spans)
    stems, ma_rep = apply_layered_ma_pocket(dx_sum, np.asarray(bgm_stereo[:n], dtype=np.float64), np.asarray(fx_rm[:n], dtype=np.float64), np.asarray(amx_stereo[:n], dtype=np.float64), sr, ma_pockets_s, dx_mx_floor_db=-54.0, amx_floor_db=-46.0, fade_ms=22.0)
    mix = apply_true_peak_ceiling(stems["dx"] + stems["mx"] + stems["fx"] + stems["amx"], limit_dbfs=-1.5, sample_rate_hz=sr).astype(np.float32)
    report = {"space_name": space_name, "room_t60_s": t60_s, "room_wet_mix": wet_mix, "pan_a": pan_a, "pan_b": pan_b, "prop_highpass_hz": PROP_MASS_HPF_HZ[prop_mass_class], "ma_pockets_applied": ma_rep["pockets_applied"], "dx_a_peak_dbfs": ra["output_stats"]["peak_dbfs"], "dx_b_peak_dbfs": rb["output_stats"]["peak_dbfs"], "fx_after_rms_dbfs": fxhp_r["after_rms_dbfs"], "fx_room_preset": fxrm_r["preset"], "distance_acoustics_applied": dist_applied, "samples": int(mix.shape[0])}
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return mix, report


def audit_ma_silence_pocket(audio_pcm: Any, sr: int, pocket_s: tuple[float, float], *, min_drop_db: float = 10.0, max_pocket_dbfs: float = -34.0) -> dict[str, Any]:
    """Verify carved Ma silence pocket dips below surrounding context and ceiling."""
    import numpy as np
    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0: raise ValueError("sr must be positive int")
    st, en = _num(pocket_s[0], "pocket_start", lo=0.0), _num(pocket_s[1], "pocket_end", lo=0.0)
    if en <= st: raise ValueError("pocket end must exceed start")
    arr = np.asarray(audio_pcm, dtype=np.float64)
    mono = arr.mean(axis=1) if (arr.ndim == 2 and arr.shape[1] <= 2) else (arr.mean(axis=0) if arr.ndim == 2 else arr)
    n = mono.size; s0, s1 = min(n, int(round(st * sr))), min(n, int(round(en * sr)))
    pad = int(round(0.40 * sr)); pre = mono[max(0, s0 - pad): s0]; post = mono[s1: min(n, s1 + pad)]
    def _db(x: Any) -> float:
        return 20.0 * math.log10(max(float(np.sqrt(np.mean(x * x))) if x.size else 0.0, 1e-12))
    p_db = _db(mono[s0:s1]); ctx_db = _db(np.concatenate([pre, post])) if (pre.size + post.size) else p_db
    drop = ctx_db - p_db
    defects: list[str] = []
    if p_db > float(max_pocket_dbfs): defects.append("ma_pocket_too_loud")
    if drop < float(min_drop_db): defects.append("ma_pocket_insufficient_drop")
    rep = {"passed": not defects, "defects": defects, "pocket_dbfs": round(p_db, 2), "context_dbfs": round(ctx_db, 2), "drop_db": round(drop, 2), "pocket_s": [round(st, 3), round(en, 3)]}
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


__all__ = ["CAMERA_MOVES", "EDIT_BRIDGES", "EYELINE_DIRS", "SHOT_SCALES", "CinemaShotPlan", "apply_wave4_dialogue_ma_and_room_mix", "audit_action_dialogue_contradiction", "audit_cinema_grammar", "audit_cut_transition_smoothness", "audit_ma_silence_pocket", "audit_ref_image_craft"]
