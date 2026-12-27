# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib chained H3/Apache window planner, marker adapter, session barrier planner, and continuity ledger validator."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import json, math, posixpath, re
from typing import Any

from koma_h3.v3.ir import assert_backend_allowed

__all__ = [
    "ChainedWindowSpec",
    "adapt_h3_ref_markers_for_comfyui",
    "plan_chained_h3_windows",
    "build_chained_edit_timeline_plan",
    "plan_comfyui_multi_model_session",
    "validate_continuity_ledger",
]

_REF_MARKER_RE = re.compile(r"<(?:Image|Picture)\s+(-?\d+)\s*>", re.IGNORECASE)
_H3_GRID: tuple[int, ...] = (56, 73, 90, 107, 124, 141)
_VALID_LIGHT_SIDES = frozenset({"screen-left", "screen-right", "center"})
_FORBIDDEN_VRAM_FLAGS = frozenset({"--highvram", "--normalvram"})

def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False); return payload

def _fin(v: Any, name: str, *, lo: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)): raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if lo is not None and (fv <= lo if strict_lo else fv < lo): raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {v!r}")
    return fv

def _strict_int(v: Any, name: str, *, lo: int = 0, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi): raise ValueError(f"{name} must be int in [{lo}, {hi}], got {v!r}")
    return v

def _norm_ref(path: str) -> str:
    return posixpath.normpath(re.sub(r"/+", "/", path.strip().replace("\\", "/"))).casefold().lstrip("/")

def _iter_refs(val: Any) -> list[str]:
    if isinstance(val, str): return [val]
    if isinstance(val, Mapping): return [s for v in val.values() for s in _iter_refs(v)]
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)): return [s for x in val for s in _iter_refs(x)]
    return []

def _seq_not_str(v: Any, name: str) -> Sequence[Any]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence): raise ValueError(f"{name} must be a sequence")
    return v

@dataclass(frozen=True)
class ChainedWindowSpec:
    """Single diffusion window within a contiguous shot (Frame-0 chained when `window_index > 0`)."""
    window_id: str; shot_id: str; window_index: int; workflow_mode: str; frame0_source: str
    raw_frames: int; trim_start: int; trim_end_excl: int; kept_frames: int
    handoff_raw_frame_idx: int; duration_s: float; expected_seam_mad_max: float
    def to_dict(self) -> dict[str, Any]: return asdict(self)

def adapt_h3_ref_markers_for_comfyui(
    prompt: str, *, ref_count: int | None = None, target_dialect: str = "comfyui_picture",
) -> dict[str, Any]:
    """Rewrite `<Image N>` / `<Picture N>` markers cleanly while validating slot bounds and preserving H3 control tags."""
    if not isinstance(prompt, str): raise ValueError("prompt must be a string")
    if target_dialect not in ("comfyui_picture", "canonical_image"): raise ValueError(f"target_dialect invalid: {target_dialect!r}")
    vcount = _strict_int(ref_count, "ref_count", lo=0) if ref_count is not None else None
    tag = "Picture" if target_dialect == "comfyui_picture" else "Image"
    slots: set[int] = set(); rewrites = 0
    def _repl(m: re.Match[str]) -> str:
        nonlocal rewrites
        idx = int(m.group(1))
        if idx < 1 or idx > 9: raise ValueError(f"Reference slot index out of [1, 9] bounds: {idx}")
        if vcount is not None and idx > vcount: raise ValueError(f"Reference slot <{tag} {idx}> exceeds ref_count={vcount}")
        slots.add(idx); rep = f"<{tag} {idx}>"
        if m.group(0) != rep: rewrites += 1
        return rep
    out = _REF_MARKER_RE.sub(_repl, prompt)
    return _dump({"prompt": out, "target_dialect": target_dialect, "slots_referenced": sorted(slots), "rewrite_count": rewrites, "ref_count_validated": vcount})

def plan_chained_h3_windows(
    shot_id: str, target_duration_s: float, *, backend_id: str = "minimax_h3_a2",
    license_policy: str = "regional_community_opt_in", region: str = "", fps: int = 24,
    vram_gb: float = 8.0, brake_tail_frames: int = 24, initial_frame0: str = "",
    prefer_fast_cutaway_56f: bool = True, max_windows: int = 4,
) -> dict[str, Any]:
    """Plan single-window or Frame-0 chained contiguous diffusion windows snapped to backend temporal grids."""
    cap = assert_backend_allowed(backend_id, license_policy, region)
    sid = shot_id.strip() if isinstance(shot_id, str) else ""
    if not sid: raise ValueError("shot_id must be a non-empty string")
    dur_s = _fin(target_duration_s, "target_duration_s", lo=0.0, strict_lo=True)
    vram = _fin(vram_gb, "vram_gb", lo=0.0, strict_lo=True)
    fps_i = _strict_int(fps, "fps", lo=24, hi=30)
    if fps_i not in (24, 30): raise ValueError(f"fps must be 24 or 30, got {fps_i}")
    brake = _strict_int(brake_tail_frames, "brake_tail_frames", lo=0)
    max_win = _strict_int(max_windows, "max_windows", lo=1, hi=8)
    if not isinstance(initial_frame0, str) or not isinstance(prefer_fast_cutaway_56f, bool):
        raise ValueError("initial_frame0 must be str and prefer_fast_cutaway_56f must be bool")
    f0_init = initial_frame0.strip(); is_h3 = backend_id.startswith("minimax_h3_")
    if is_h3:
        max_raw = 107 if vram <= 10.0 else 141
        grid = tuple(g for g in _H3_GRID if g <= max_raw)
    else:
        max_raw = 81 if vram <= 10.0 else 121
        grid = tuple(4 * n + 1 for n in range(8, (max_raw - 1) // 4 + 1))
    target_f = max(1, int(round(dur_s * float(fps_i))))
    w0_cap, wk_cap = max_raw - brake, max_raw - 1 - brake
    if w0_cap <= 0: raise ValueError(f"brake_tail_frames={brake} leaves no usable frames on max_raw={max_raw}")
    fast_cut = False; windows: list[ChainedWindowSpec] = []
    if is_h3 and prefer_fast_cutaway_56f and target_f <= 30 and 56 >= target_f + brake:
        fast_cut = True; ts = max(0, min(14, (56 - brake - target_f) // 2)); te = ts + target_f
        windows.append(ChainedWindowSpec(
            f"{sid}_W0", sid, 0, "ref2va_frame0_guide" if f0_init else "ref2va", f0_init,
            56, ts, te, target_f, te - 1, round(target_f / float(fps_i), 6), 0.0,
        ))
    else:
        if target_f > w0_cap and wk_cap <= 0: raise ValueError(f"brake_tail_frames={brake} leaves no chained capacity on max_raw={max_raw}")
        max_total = w0_cap + max(0, max_win - 1) * max(0, wk_cap)
        if target_f > max_total: raise ValueError(f"target_duration_s={dur_s} ({target_f}f) exceeds max_windows={max_win} capacity ({max_total}f)")
        rem, prev_ho, k = target_f, 0, 0
        while rem > 0:
            ts = 0 if k == 0 else 1; keep_k = min(rem, max_raw - ts - brake)
            raw_k = next(g for g in grid if g >= ts + keep_k + brake); te = ts + keep_k
            wf = ("ref2va_frame0_guide" if f0_init else "ref2va") if k == 0 else "ref2va_frame0_guide"
            src = f0_init if k == 0 else f"{sid}_W{k - 1}:raw_frame[{prev_ho}]"
            windows.append(ChainedWindowSpec(
                f"{sid}_W{k}", sid, k, wf, src, raw_k, ts, te, keep_k, te - 1,
                round(keep_k / float(fps_i), 6), 0.0 if k == 0 else 18.0,
            ))
            prev_ho, rem, k = te - 1, rem - keep_k, k + 1
    kept = sum(w.kept_frames for w in windows)
    return _dump({
        "shot_id": sid, "backend_id": backend_id, "license_spdx": cap["spdx"], "vram_gb": vram, "fps": fps_i,
        "target_frames": target_f, "total_kept_frames": kept, "total_duration_s": round(kept / float(fps_i), 6),
        "is_chained": len(windows) > 1, "window_count": len(windows), "fast_cutaway_used": fast_cut,
        "estimated_frame_reduction_vs_107f": round(107 / 56, 3) if fast_cut else 1.0,
        "zero_mid_shot_jump_cut": True, "windows": [w.to_dict() for w in windows],
        "chained_from": [f"{w.window_id}[{w.trim_start}:{w.trim_end_excl}]" for w in windows],
    })

def build_chained_edit_timeline_plan(
    shot_plans: Sequence[Mapping[str, Any]], *, origin: str = "local_rtx5060_q4k",
    act_break_after_shot_id: str = "", act_break_duration_s: float = 0.9167,
) -> dict[str, Any]:
    """Build an edit timeline skeleton from chained shot plans and preflight it with `audit_edit_timeline_continuity`."""
    from koma_h3.v3.qa.continuity_edit_gate import audit_edit_timeline_continuity
    plans = _seq_not_str(shot_plans, "shot_plans")
    if not plans: raise ValueError("shot_plans must be non-empty")
    orig = origin.strip() if isinstance(origin, str) else ""
    if not orig: raise ValueError("origin must be a non-empty string")
    ab_dur = _fin(act_break_duration_s, "act_break_duration_s", lo=0.0, strict_lo=True)
    ab_after = act_break_after_shot_id.strip() if isinstance(act_break_after_shot_id, str) else ""
    timeline: list[dict[str, Any]] = []; seen_ids: set[str] = set(); ab_inserted = False
    for idx, sp in enumerate(plans):
        if not isinstance(sp, Mapping): raise ValueError(f"shot_plans[{idx}] must be a mapping")
        sid = str(sp.get("shot_id") or "").strip()
        if not sid: raise ValueError(f"shot_plans[{idx}] missing shot_id")
        if sid in seen_ids: raise ValueError(f"Duplicate shot_id in shot_plans: {sid!r}")
        seen_ids.add(sid)
        kept = _strict_int(sp.get("total_kept_frames"), f"shot_plans[{idx}].total_kept_frames", lo=1)
        dur = _fin(sp.get("total_duration_s"), f"shot_plans[{idx}].total_duration_s", lo=0.0, strict_lo=True)
        entry: dict[str, Any] = {
            "id": sid, "kind": "story_shot", "source_path": f"assets/{sid}.mp4",
            "source_segments_excl": [[0, kept]], "first_src_frame": 0, "last_src_frame": kept - 1,
            "duration_s": round(dur, 6), "origin": orig, "backend_id": str(sp.get("backend_id") or ""),
            "render_source": "video_diffusion", "used_fallback": False,
        }
        if sp.get("chained_from"): entry["chained_from"] = list(sp["chained_from"])
        timeline.append(entry)
        if ab_after and sid == ab_after:
            timeline.append({"id": "Act_Break_Card", "kind": "non_diffusion_bridge", "color_hex": "#0A0C12", "duration_s": round(ab_dur, 6), "purpose": "motivated_act_break_reset"})
            ab_inserted = True
    if ab_after and not ab_inserted: raise ValueError(f"act_break_after_shot_id not found in shot_plans: {ab_after!r}")
    return _dump({"schema_version": "1.0", "timeline": timeline, "edit_continuity_preflight": audit_edit_timeline_continuity(timeline)})

def plan_comfyui_multi_model_session(
    stages: Sequence[Mapping[str, Any]], *, vram_budget_gb: float = 8.0, reserve_vram_gb: float = 2.0,
    comfyui_url: str = "http://127.0.0.1:8188", settle_s: float = 3.0,
    comfyui_args: Sequence[str] = ("--reserve-vram", "2", "--disable-pinned-memory"), is_windows: bool = True,
) -> dict[str, Any]:
    """Plan a sequential multi-model ComfyUI session with `/free` unload barriers, VRAM flag checks, and exit assertions."""
    from koma_h3.v3.continuity.structured_critic_v3 import ExclusiveGpuLeaseSpec, evaluate_gpu_lease
    st_seq = _seq_not_str(stages, "stages")
    if not st_seq: raise ValueError("stages must be non-empty")
    vram = _fin(vram_budget_gb, "vram_budget_gb", lo=0.0, strict_lo=True)
    res_vram = _fin(reserve_vram_gb, "reserve_vram_gb", lo=0.0); stl = _fin(settle_s, "settle_s", lo=0.0)
    url = comfyui_url.strip().rstrip("/") if isinstance(comfyui_url, str) else ""
    if not url: raise ValueError("comfyui_url must be a non-empty string")
    args_list = [str(a) for a in _seq_not_str(comfyui_args, "comfyui_args")]
    if not isinstance(is_windows, bool): raise ValueError("is_windows must be bool")
    defects: list[str] = []
    if vram <= 10.0 and any(a.split("=", 1)[0].strip().lower() in _FORBIDDEN_VRAM_FLAGS for a in args_list):
        defects.append("forbidden_vram_mode_flag")
    actions: list[dict[str, Any]] = []; origins: list[str] = []; upscales: list[str] = []
    prev_fam: str | None = None; barriers = 0
    for idx, st in enumerate(st_seq):
        if not isinstance(st, Mapping): raise ValueError(f"stages[{idx}] must be a mapping")
        st_id = str(st.get("stage_id") or f"stage_{idx}").strip(); fam = str(st.get("model_family") or "default").strip()
        req = _fin(st.get("required_vram_gb", 5.0), f"stages[{idx}].required_vram_gb", lo=0.0)
        llm_gb = _fin(st.get("llm_loaded_vram_gb", 0.0), f"stages[{idx}].llm_loaded_vram_gb", lo=0.0)
        spill = _fin(st.get("shared_gpu_mem_used_mb", 0.0), f"stages[{idx}].shared_gpu_mem_used_mb", lo=0.0)
        orig, ups = str(st.get("render_origin") or "").strip(), str(st.get("upscale_pipeline") or "").strip()
        if orig and orig not in origins: origins.append(orig)
        if ups and ups not in upscales: upscales.append(ups)
        if prev_fam is not None and fam != prev_fam and vram <= 12.0:
            actions.append({"action": "http_post_free", "method": "POST", "url": f"{url}/free", "body": {"unload_models": True, "free_memory": True}, "settle_s": stl, "reason": f"model_family_switch:{prev_fam}->{fam}"})
            barriers += 1
        lease = evaluate_gpu_lease(ExclusiveGpuLeaseSpec(owner_engine=fam or st_id, vram_budget_gb=vram, reserve_vram_gb=res_vram), llm_loaded_vram_gb=llm_gb, required_vram_gb=req, shared_gpu_mem_used_mb=spill, is_windows=is_windows)
        defects.extend(d for d in lease["defects"] if d not in defects)
        actions.append({"action": "run_stage", "stage_id": st_id, "model_family": fam, "lease": lease}); prev_fam = fam
    if len(origins) > 1: defects.append("mixed_render_origin_in_session")
    if len(upscales) > 1: defects.append("mixed_upscale_pipeline_in_session")
    return _dump({
        "passed": not defects, "defects": defects, "vram_budget_gb": vram, "reserve_vram_gb": res_vram,
        "comfyui_args": args_list, "barrier_count": barriers, "actions": actions, "render_origins": origins,
        "upscale_pipelines": upscales, "exit_assertion": {"listen_port_closed": True, "max_idle_vram_mib": 1500},
    })

def validate_continuity_ledger(
    ledger: Mapping[str, Any], *, shot_ref_bindings: Mapping[str, Sequence[str]] | None = None, min_duration_cv: float = 0.35,
) -> dict[str, Any]:
    """Validate canonical or v2-style continuity ledgers for light sides, axis, props, banned refs, and rhythm CV."""
    if not isinstance(ledger, Mapping): raise ValueError("ledger must be a mapping")
    min_cv = _fin(min_duration_cv, "min_duration_cv", lo=0.0); defects: list[str] = []
    def _add(code: str) -> None:
        if code not in defects: defects.append(code)
    fp = ledger.get("floorplan"); room_count = 0
    if not isinstance(fp, Mapping) or not fp: _add("floorplan_empty_or_missing")
    else:
        if "practical_light_side" in fp and fp["practical_light_side"] not in _VALID_LIGHT_SIDES: _add("invalid_practical_light_side")
        nested = [v for v in fp.values() if isinstance(v, Mapping)]
        if nested:
            room_count = len(nested)
            for room in nested:
                if not room: _add("floorplan_empty_room")
                elif "practical_light_side" in room and room["practical_light_side"] not in _VALID_LIGHT_SIDES: _add("invalid_practical_light_side")
        else: room_count = 1
    axis = ledger.get("screen_axis")
    if axis is None or (isinstance(axis, str) and not axis.strip()) or (isinstance(axis, (Mapping, Sequence)) and not axis): _add("missing_screen_axis")
    props = ledger.get("prop_ledger"); prop_count = 0
    if props is not None:
        if not isinstance(props, Mapping): raise ValueError("prop_ledger must be a mapping")
        prop_count = len(props)
        for pspec in props.values():
            if not isinstance(pspec, Mapping): continue
            for ak, fk in (("allowed_scenes", "forbidden_scenes"), ("allowed_shots", "forbidden_shots")):
                if {str(x).strip().casefold() for x in _seq_not_str(pspec.get(ak) or (), ak)} & {str(x).strip().casefold() for x in _seq_not_str(pspec.get(fk) or (), fk)}:
                    _add("prop_scene_contradiction")
    banned_raw = [str(x) for x in _seq_not_str(ledger.get("banned_base_refs") or (), "banned_base_refs") if str(x).strip()]
    crefs = ledger.get("continuity_refs")
    if isinstance(crefs, Mapping) and crefs.get("banned_refs"):
        banned_raw.extend(str(x) for x in _seq_not_str(crefs["banned_refs"], "continuity_refs.banned_refs") if str(x).strip())
    norm_banned = [_norm_ref(x) for x in dict.fromkeys(banned_raw)]
    def _is_banned(cand: str) -> bool:
        nc = _norm_ref(cand); base = posixpath.basename(nc)
        return any((base == b if "/" not in b else (nc == b or nc.endswith("/" + b))) for b in norm_banned)
    if norm_banned and isinstance(crefs, Mapping):
        if any(_is_banned(s) for rk, rv in crefs.items() if rk != "banned_refs" for s in _iter_refs(rv)): _add("contaminated_base_ref_used")
    if norm_banned and shot_ref_bindings is not None:
        if not isinstance(shot_ref_bindings, Mapping): raise ValueError("shot_ref_bindings must be a mapping")
        if any(_is_banned(str(r)) for srefs in shot_ref_bindings.values() for r in _seq_not_str(srefs, "shot_ref_bindings entry")):
            _add("contaminated_base_ref_used")
    planned_cv: float | None = None; pdurs = ledger.get("planned_durations_s")
    if pdurs is not None:
        vals = [_fin(x, "planned_durations_s entry", lo=0.0, strict_lo=True) for x in _seq_not_str(pdurs, "planned_durations_s")]
        if vals:
            mean_d = sum(vals) / float(len(vals))
            planned_cv = round(math.sqrt(sum((d - mean_d) ** 2 for d in vals) / float(len(vals))) / mean_d, 4)
            if len(vals) >= 4 and planned_cv < min_cv: _add("planned_rhythm_low_cv")
    return _dump({"passed": not defects, "defects": defects, "room_count": room_count, "prop_count": prop_count, "banned_ref_count": len(norm_banned), "planned_duration_cv": planned_cv})
