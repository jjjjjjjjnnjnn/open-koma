# SPDX-License-Identifier: Apache-2.0
"""Phase 2B/3 Mode A two-stage funnel (`--draft -> --hero`) over QDCreativeBrain + HybridShotGraphCompiler."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import argparse
import json
from pathlib import Path
from typing import Any

from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.design.asset_sheets import run_graph_design_preflight
from koma_h3.v3.ir.capabilities import assert_backend_allowed, normalize_region
from koma_h3.v3.ir.continuity_state import ActionPhysicsSpec, VisualStateHandover, VoiceIdentitySpec
from koma_h3.v3.ir.shot_graph_v3 import (
    STYLE_PRESETS, CanonicalAssetLock, DependencyEdgeV3, DiegeticSignageSpec, ShotGraphV3, ShotNodeV3,
)
from koma_h3.v3.profiles import RUNTIME_PROFILES, resolve_runtime_profile
from koma_h3.v3.reroll_helpers import add_reroll_cli_args, apply_shot_seed_overrides, parse_reroll_shots, parse_shot_seeds

__all__ = ["ModeAFunnelRunner", "audit_mono_phone_compat", "rehearse_shot_graph_pacing", "run_v3_cli", "shot_graph_v3_from_dict"]
_H3_BLOCKED_REGIONS = frozenset({"EU", "UK", "US", "KR"})


def _reject_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a JSON object")
    return value


def _fields(raw: Any, where: str, *, required: tuple[str, ...], optional: tuple[str, ...] = (), ignored: tuple[str, ...] = ()) -> dict[str, Any]:
    obj = _mapping(raw, where)
    allowed = set(required) | set(optional)
    ignored_set = set(ignored)
    unknown = sorted(str(k) for k in obj if k not in allowed and k not in ignored_set)
    if unknown:
        raise ValueError(f"{where} has unknown field(s): {unknown}")
    missing = [k for k in required if k not in obj]
    if missing:
        raise ValueError(f"{where} missing required field(s): {missing}")
    return {k: obj[k] for k in obj if k in allowed}


def _opt(raw: Any, conv: Callable[[Any], Any]) -> Any:
    return None if raw is None else conv(raw)


def _asset_from_dict(raw: Any) -> CanonicalAssetLock:
    f = _fields(raw, "asset_vault[]", required=("asset_id", "kind", "label", "anchor_prompt", "sha256"), optional=("ref_sheet_uri", "storyboard_grid_uri", "voice_ref_uri"))
    return CanonicalAssetLock(**f)


def _signage_from_dict(raw: Any) -> DiegeticSignageSpec:
    f = _fields(raw, "signage_overlays[]", required=("signage_id", "text", "corner_quad_norm"), optional=("style_hint", "prompt_isolated"))
    quad_raw = f["corner_quad_norm"]
    if not isinstance(quad_raw, (list, tuple)) or len(quad_raw) != 4:
        raise ValueError("DiegeticSignageSpec.corner_quad_norm must contain exactly 4 [x, y] points")
    quad: list[tuple[float, float]] = []
    for pt in quad_raw:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in pt):
            raise ValueError("DiegeticSignageSpec.corner_quad_norm points must be numeric [x, y] pairs")
        quad.append((float(pt[0]), float(pt[1])))
    f["corner_quad_norm"] = tuple(quad)
    return DiegeticSignageSpec(**f)


def _handover_from_dict(raw: Any) -> VisualStateHandover:
    f = _fields(raw, "visual_handover_in", required=("source_shot_id", "screen_layout_depth", "body_support_posture", "eyeline_target", "prop_state", "residual_env_effect"), optional=("end_frame_sha256",))
    return VisualStateHandover(**f)


def _voice_from_dict(raw: Any) -> VoiceIdentitySpec:
    f = _fields(raw, "voice_identity", required=("speaker_id", "fixed_voiceprint_descriptor"), optional=("language_dialect", "synthetic_only", "delivery_style", "acoustic_environment", "emotion_intensity"))
    return VoiceIdentitySpec(**f)


def _physics_from_dict(raw: Any) -> ActionPhysicsSpec:
    return ActionPhysicsSpec(**_fields(raw, "action_physics", required=("windup", "contact_point", "environment_consequence", "recovery_balance")))


def _edge_from_dict(raw: Any) -> DependencyEdgeV3:
    return DependencyEdgeV3(**_fields(raw, "edges[]", required=("src_shot_id", "dst_shot_id", "edge_kind")))


_SHOT_REQUIRED = ("shot_id", "beat_role", "frame_count", "engine_tier", "backend_id", "clean_visual_prompt")
_SHOT_OPTIONAL = ("cadence_mode", "impact_frame_at_ms", "hitstop_frames", "has_dialogue", "speaker_id", "dialogue_text", "emotion_arc_tag", "audio_in_offset_ms", "audio_out_tail_ms", "blocking_geometry", "practical_light_source", "callback_prop_id", "signage_overlays", "code_scene_spec", "director_rationale", "keyframe_instant_prompt", "motion_process_prompt", "visual_handover_in", "voice_identity", "action_physics", "trim_head_frames", "trim_tail_frames", "listener_silent_action", "end_state_ongoing_motion", "continuity_ambient_bed", "seed")
_SHOT_STR_FIELDS = ("shot_id", "beat_role", "engine_tier", "backend_id", "clean_visual_prompt", "cadence_mode", "speaker_id", "dialogue_text", "emotion_arc_tag", "blocking_geometry", "practical_light_source", "callback_prop_id", "director_rationale", "keyframe_instant_prompt", "motion_process_prompt", "listener_silent_action", "end_state_ongoing_motion", "continuity_ambient_bed")
_SHOT_INT_FIELDS = ("frame_count", "hitstop_frames", "audio_in_offset_ms", "audio_out_tail_ms", "trim_head_frames", "trim_tail_frames")


def _shot_from_dict(raw: Any) -> ShotNodeV3:
    f = _fields(raw, "shots[]", required=_SHOT_REQUIRED, optional=_SHOT_OPTIONAL, ignored=("content_hash",))
    for key in _SHOT_STR_FIELDS:
        if key in f and not isinstance(f[key], str):
            raise ValueError(f"shots[].{key} must be a string")
    for key in _SHOT_INT_FIELDS:
        if key in f and (isinstance(f[key], bool) or not isinstance(f[key], int)):
            raise ValueError(f"shots[].{key} must be an int")
    if "seed" in f and f["seed"] is not None and (isinstance(f["seed"], bool) or not isinstance(f["seed"], int) or f["seed"] < 0):
        raise ValueError("shots[].seed must be None or an int >= 0")
    if "has_dialogue" in f and not isinstance(f["has_dialogue"], bool):
        raise ValueError("shots[].has_dialogue must be a bool")
    if "impact_frame_at_ms" in f:
        vals = f["impact_frame_at_ms"]
        if not isinstance(vals, (list, tuple)) or any(isinstance(v, bool) or not isinstance(v, int) for v in vals):
            raise ValueError("shots[].impact_frame_at_ms must be a list of ints")
        f["impact_frame_at_ms"] = tuple(vals)
    if "signage_overlays" in f:
        overlays = f["signage_overlays"]
        if not isinstance(overlays, (list, tuple)):
            raise ValueError("shots[].signage_overlays must be a list")
        f["signage_overlays"] = tuple(_signage_from_dict(o) for o in overlays)
    for key, conv in (("visual_handover_in", _handover_from_dict), ("voice_identity", _voice_from_dict), ("action_physics", _physics_from_dict)):
        if key in f:
            f[key] = _opt(f[key], conv)
    if "code_scene_spec" in f:
        f["code_scene_spec"] = dict(_mapping(f["code_scene_spec"], "shots[].code_scene_spec"))
    try:
        shot = ShotNodeV3(**f)
    except TypeError as exc:
        raise ValueError(f"invalid shot payload: {exc}") from None
    stored = raw.get("content_hash")
    if stored is not None and (not isinstance(stored, str) or stored.strip().lower() != shot.content_hash):
        raise ValueError(f"Shot {shot.shot_id!r} content_hash mismatch")
    return shot


def shot_graph_v3_from_dict(payload: Mapping[str, Any]) -> ShotGraphV3:
    """Strictly rebuild a `ShotGraphV3` (and continuity IR children) from its canonical JSON dict."""
    raw = _mapping(payload, "graph")
    f = _fields(raw, "graph", required=("graph_id", "title", "wish_raw", "license_policy", "style_preset_id", "shots"), optional=("region", "target_canvas", "fps", "asset_vault", "edges", "retry_budget"), ignored=("schema_version", "contract_hash", "template_id", "license_spdx"))
    if "schema_version" in raw and raw["schema_version"] != "3.0":
        raise ValueError(f"Unsupported graph schema_version {raw['schema_version']!r}; expected '3.0'")
    for name in ("shots", "asset_vault", "edges"):
        seq = f.get(name, [])
        if not isinstance(seq, (list, tuple)):
            raise ValueError(f"graph.{name} must be a list")
        f[name] = tuple(seq)
    if "region" in f and not isinstance(f["region"], str):
        raise ValueError("graph.region must be a string")
    if "fps" in f and (isinstance(f["fps"], bool) or not isinstance(f["fps"], (int, float))):
        raise ValueError("graph.fps must be numeric")
    if "target_canvas" in f:
        tc = f["target_canvas"]
        if not isinstance(tc, (list, tuple)) or len(tc) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in tc):
            raise ValueError("graph.target_canvas must be two ints")
        f["target_canvas"] = (int(tc[0]), int(tc[1]))
    if "retry_budget" in f:
        f["retry_budget"] = dict(_mapping(f["retry_budget"], "graph.retry_budget"))
    f["shots"] = tuple(_shot_from_dict(s) for s in f["shots"])
    f["asset_vault"] = tuple(_asset_from_dict(a) for a in f["asset_vault"])
    f["edges"] = tuple(_edge_from_dict(e) for e in f["edges"])
    try:
        graph = ShotGraphV3(**f)
    except TypeError as exc:
        raise ValueError(f"invalid graph payload: {exc}") from None
    stored_hash = raw.get("contract_hash")
    if stored_hash is not None and (not isinstance(stored_hash, str) or stored_hash.strip().lower() != graph.contract_hash):
        raise ValueError("graph contract_hash mismatch (payload was altered)")
    return graph


def _write_json(path: Path, payload: Any) -> None:
    path.write_bytes((json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))


def _read_json(path: Path) -> Any:
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"{path.name} must be UTF-8 without BOM")
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)


def _playability_passed(report: Mapping[str, Any]) -> bool:
    if not isinstance(report, Mapping) or not report:
        return False
    for key in ("passed", "playability_passed", "ok"):
        if key in report:
            return bool(report[key])
    found = False
    for key in ("issues", "violations"):
        issues = report.get(key)
        if issues is not None:
            if not isinstance(issues, (list, tuple, set, frozenset)) or len(issues) != 0:
                return False
            found = True
    return found


def _extract_plan(planned: Any) -> tuple[ShotGraphV3, dict[str, Any]]:
    if isinstance(planned, ShotGraphV3):
        graph, report = planned, {}
    elif isinstance(planned, Mapping):
        graph = planned.get("graph") or planned.get("shot_graph") or planned.get("draft_graph")
        report = planned.get("playability_report") or planned.get("playability") or {}
    else:
        graph = getattr(planned, "graph", None) or getattr(planned, "shot_graph", None)
        report = getattr(planned, "playability_report", None) or getattr(planned, "playability", None) or {}
    if isinstance(graph, Mapping):
        graph = shot_graph_v3_from_dict(graph)
    if not isinstance(graph, ShotGraphV3):
        raise TypeError("QDCreativeBrain.plan() must yield a ShotGraphV3 graph")
    if isinstance(report, Mapping):
        report_dict = dict(report)
    elif callable(getattr(report, "to_dict", None)):
        report_dict = dict(report.to_dict())
    else:
        report_dict = {"passed": bool(getattr(report, "passed", False)), "issues": list(getattr(report, "issues", []) or [])}
    json.dumps(report_dict, ensure_ascii=False, allow_nan=False)
    return graph, report_dict


def _funnel_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    graph, hero, draft = result["graph"], result["hero_ledger"], result.get("draft_ledger")
    summary = {
        "schema_version": "3.0", "mode": "mode_a", "status": result.get("status"),
        "hero_executed": bool(result.get("hero_executed")), "profile": result.get("profile"),
        "seed": result.get("seed"), "style": result.get("style", "auto"), "dry_run": bool(result.get("dry_run", True)),
        "graph_id": graph["graph_id"], "contract_hash": graph["contract_hash"], "shot_count": len(graph.get("shots", [])),
        "playability_passed": bool(result.get("playability_passed", _playability_passed(result.get("playability_report") or {}))),
        "design_preflight_passed": (result.get("design_preflight") or {}).get("passed") is True,
        "hero_plan_hash": hero["plan_hash"], "hero_diff": hero["diff"], "shot_seeds": dict(result.get("shot_seeds") or hero.get("shot_seeds") or {}),
        "hero_rendered_shots": list(hero["rendered_shots"]), "hero_cached_shots": list(hero["cached_shots"]),
        "artifacts": {"draft_graph": "draft_graph_v3.json", "draft_ledger": "draft_ledger.json", "hero_ledger": "hero_ledger.json", "funnel_report": "funnel_report.json"},
    }
    if isinstance(draft, Mapping):
        summary["draft_plan_hash"] = draft.get("plan_hash")
    return summary


class ModeAFunnelRunner:
    """Mode A funnel: Stage 1 draft (fast/cheap) then Stage 2 hero (optional pause / patched resume)."""

    def __init__(self, *, brain_factory: Callable[[], Any] | None = None, compiler_factory: Callable[..., HybridShotGraphCompiler] | None = None) -> None:
        self._brain_factory = brain_factory
        self._compiler_factory = compiler_factory or HybridShotGraphCompiler

    def _create_brain(self) -> Any:
        if self._brain_factory is not None:
            return self._brain_factory()
        from koma_h3.v3.brain import QDCreativeBrain
        return QDCreativeBrain(llm_writer=None)

    def _create_compiler(self, handlers: Mapping[str, Any] | None) -> HybridShotGraphCompiler:
        return self._compiler_factory(handlers=handlers)

    def run(self, wish: str, *, out_dir: Path | str | None = None, profile: str = "local-8gb", apache_only: bool = False, region: str = "", style: str = "auto", pause_after_draft: bool = False, draft_only: bool = False, dry_run: bool = True, seed: int = 42, reroll_shots: Sequence[str] = (), shot_seeds: Mapping[str, int] | None = None, render_code_pixels: bool = False, handlers: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Run Mode A: Stage 1 draft, pause if requested, otherwise auto-continue into Stage 2 hero."""
        if not isinstance(wish, str) or not wish.strip(): raise ValueError("wish must be a non-empty string")
        if isinstance(seed, bool) or not isinstance(seed, int): raise ValueError("seed must be an int")
        if style not in ("", "auto") and style not in STYLE_PRESETS: raise ValueError(f"Unknown style {style!r}; expected 'auto' or one of {tuple(STYLE_PRESETS)}")
        pcfg = resolve_runtime_profile(profile, apache_only=bool(apache_only), region=region)
        eff_region, eff_apache = str(pcfg["region"]), pcfg["license_policy"] == "apache_only"
        planned = self._create_brain().plan(wish.strip(), license_policy=pcfg["license_policy"], region=eff_region, style_override="auto" if style in ("", "auto") else style, seed=seed)
        graph, playability = _extract_plan(planned)
        graph, resolved_seeds = apply_shot_seed_overrides(graph, reroll_shots=reroll_shots, shot_seeds=shot_seeds, base_seed=seed)
        preflight = run_graph_design_preflight(graph)
        compiler = self._create_compiler(handlers)
        draft_ledger = compiler.compile(graph, apache_only=eff_apache, region=eff_region, render_code_pixels=False)
        out_path = None if out_dir is None else Path(out_dir)
        checkpoint_dir = None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True); checkpoint_dir = str(out_path)
            _write_json(out_path / "draft_graph_v3.json", graph.to_dict())
            _write_json(out_path / "draft_ledger.json", draft_ledger)
            _write_json(out_path / "checkpoint_meta.json", {"schema_version": "3.0", "mode": "mode_a", "profile": profile, "wish": wish.strip(), "style": style, "seed": seed, "shot_seeds": resolved_seeds, "playability_report": playability, "design_preflight": preflight, "dry_run": bool(dry_run)})
        base = {"schema_version": "3.0", "mode": "mode_a", "profile": profile, "runtime_profile": pcfg, "seed": seed, "shot_seeds": resolved_seeds, "style": style, "dry_run": bool(dry_run), "graph": graph.to_dict(), "draft_ledger": draft_ledger, "playability_report": playability, "playability_passed": _playability_passed(playability), "design_preflight": preflight, "checkpoint_dir": checkpoint_dir}
        if pause_after_draft or draft_only:
            return {**base, "status": "paused_after_draft", "hero_executed": False}
        hero_ledger = compiler.compile(graph, apache_only=eff_apache, region=eff_region, render_code_pixels=bool(render_code_pixels))
        result: dict[str, Any] = {**base, "status": "completed_draft_and_hero", "hero_executed": True, "render_code_pixels": bool(render_code_pixels), "hero_ledger": hero_ledger}
        if out_path is not None:
            _write_json(out_path / "hero_ledger.json", hero_ledger)
            _write_json(out_path / "funnel_report.json", _funnel_summary(result))
        return result

    def resume_hero_from_checkpoint(self, checkpoint_dir: Path | str, *, patched_graph: ShotGraphV3 | None = None, prev_graph: ShotGraphV3 | None = None, cached_results: Mapping[str, Mapping[str, Any]] | None = None, apache_only: bool | None = None, region: str = "", reroll_shots: Sequence[str] = (), shot_seeds: Mapping[str, int] | None = None, render_code_pixels: bool = False, handlers: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Resume Hero from a paused draft checkpoint; PaperContract only re-renders changed shots."""
        ckpt = Path(checkpoint_dir); graph_path = ckpt / "draft_graph_v3.json"
        if not graph_path.is_file(): raise FileNotFoundError(f"checkpoint missing draft_graph_v3.json: {ckpt.name}")
        draft_graph = shot_graph_v3_from_dict(_mapping(_read_json(graph_path), "draft_graph_v3"))
        dl_path, meta_path = ckpt / "draft_ledger.json", ckpt / "checkpoint_meta.json"
        draft_ledger = dict(_mapping(_read_json(dl_path), "draft_ledger")) if dl_path.is_file() else {}
        meta = dict(_mapping(_read_json(meta_path), "checkpoint_meta")) if meta_path.is_file() else {}
        ckpt_apache = (draft_graph.license_policy == "apache_only") or (draft_ledger.get("license_policy") == "apache_only")
        eff_apache = ckpt_apache or bool(apache_only)
        caller_region, ledger_region, graph_region = normalize_region(region), normalize_region(str(draft_ledger.get("region") or "")), normalize_region(draft_graph.region)
        ckpt_region = ledger_region if ledger_region in _H3_BLOCKED_REGIONS else (graph_region if graph_region in _H3_BLOCKED_REGIONS else (ledger_region or graph_region))
        eff_region = ckpt_region if ckpt_region in _H3_BLOCKED_REGIONS else (caller_region or ckpt_region)
        target = patched_graph if patched_graph is not None else draft_graph
        if not isinstance(target, ShotGraphV3): raise TypeError("patched_graph must be a ShotGraphV3")
        base_seed = int(meta.get("seed") if isinstance(meta.get("seed"), int) and not isinstance(meta.get("seed"), bool) else 42)
        target, resolved_seeds = apply_shot_seed_overrides(target, reroll_shots=reroll_shots, shot_seeds=shot_seeds, base_seed=base_seed)
        eff_policy = "apache_only" if eff_apache else target.license_policy
        for _shot in target.shots: assert_backend_allowed(_shot.backend_id, eff_policy, eff_region)
        effective_prev = prev_graph if prev_graph is not None else draft_graph
        raw_cached = draft_ledger.get("shot_results")
        effective_cached = dict(cached_results) if cached_results is not None else (dict(raw_cached) if isinstance(raw_cached, Mapping) else {})
        preflight = run_graph_design_preflight(target)
        hero_ledger = self._create_compiler(handlers).compile(target, prev_graph=effective_prev, cached_results=effective_cached, apache_only=eff_apache, region=eff_region, render_code_pixels=bool(render_code_pixels))
        playability = dict(meta.get("playability_report") or {})
        result: dict[str, Any] = {
            "schema_version": "3.0", "mode": "mode_a", "status": "completed_draft_and_hero", "resumed_from_draft": True,
            "hero_executed": True, "profile": meta.get("profile"), "wish": meta.get("wish", target.wish_raw), "seed": meta.get("seed"), "shot_seeds": resolved_seeds,
            "style": meta.get("style", "auto"), "license_policy": eff_policy, "region": eff_region,
            "dry_run": bool(meta.get("dry_run", True)), "render_code_pixels": bool(render_code_pixels),
            "playability_report": playability, "playability_passed": _playability_passed(playability), "design_preflight": preflight, "graph": target.to_dict(),
            "draft_ledger": draft_ledger, "hero_ledger": hero_ledger, "checkpoint_dir": str(ckpt),
        }
        _write_json(ckpt / "hero_ledger.json", hero_ledger)
        _write_json(ckpt / "funnel_report.json", _funnel_summary(result))
        return result


def rehearse_shot_graph_pacing(
    graph: ShotGraphV3 | Mapping[str, Any],
    *,
    target_cps_max: float = 5.0,
    hard_cps_max: float = 8.0,
    min_handle_s: float = 2.0,
    max_handle_s: float = 3.0,
) -> dict[str, Any]:
    """$0 text-only pacing rehearsal computing shot durations, dialogue CPS, CV, and edit handles."""
    import math
    from koma_h3.v3.brain.drama_architect import audit_shot_edit_handles

    data = graph.to_dict() if hasattr(graph, "to_dict") else dict(graph)
    fps = float(data.get("fps") or 24.0)
    shots = list(data.get("shots") or ())
    if fps <= 0.0 or not math.isfinite(fps):
        raise ValueError("graph fps must be finite and > 0")
    durs: list[float] = []
    per_shot: list[dict[str, Any]] = []
    defects: list[str] = []
    warnings: list[str] = []
    for s in shots:
        raw_f = int(s.get("frame_count") or 0)
        t_in = int(s.get("trim_head_frames") or 0)
        t_out = int(s.get("trim_tail_frames") or 0)
        net_f = max(0, raw_f - t_in - t_out)
        dur_s = net_f / fps if fps else 0.0
        durs.append(dur_s)
        dlg = "".join(str(s.get("dialogue_text") or "").split())
        cps = (len(dlg) / dur_s) if (dlg and dur_s > 1e-6) else 0.0
        if cps > hard_cps_max:
            defects.append("dialogue_cps_exceeds_hard_ceiling")
        elif cps > target_cps_max:
            warnings.append(f"dialogue_cps_above_target:{s.get('shot_id')}")
        per_shot.append({"shot_id": str(s.get("shot_id")), "net_frames": net_f, "duration_s": round(dur_s, 3), "dialogue_chars": len(dlg), "cps": round(cps, 3)})
    mean_d = sum(durs) / len(durs) if durs else 0.0
    cv = (math.sqrt(sum((d - mean_d) ** 2 for d in durs) / len(durs)) / mean_d) if (len(durs) >= 2 and mean_d > 1e-6) else 0.0
    handles = audit_shot_edit_handles(shots, fps=fps, min_handle_s=min_handle_s, max_handle_s=max_handle_s)
    rep = {
        "passed": not defects, "defects": list(dict.fromkeys(defects)), "warnings": warnings,
        "cost_usd": 0.0, "mode": "text_only_rehearsal", "total_duration_s": round(sum(durs), 3),
        "duration_cv": round(cv, 4), "target_cps_max": float(target_cps_max), "hard_cps_max": float(hard_cps_max),
        "edit_handles": handles, "per_shot": per_shot,
    }
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def audit_mono_phone_compat(
    audio_pcm: Any,
    sr: int = 48000,
    *,
    max_phase_cancel_db: float = 3.0,
    min_correlation: float = 0.20,
) -> dict[str, Any]:
    """Check stereo-to-mono phone speaker downmix compatibility for destructive phase cancellation."""
    import math
    import numpy as np

    if isinstance(sr, bool) or not isinstance(sr, int) or sr <= 0:
        raise ValueError("sr must be a positive int")
    arr = np.asarray(audio_pcm, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("audio_pcm must be non-empty and finite")
    if arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape):
        rms = float(np.sqrt(np.mean(arr.reshape(-1) ** 2)))
        return {"passed": True, "defects": [], "is_stereo": False, "stereo_rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2), "mono_rms_dbfs": round(20.0 * math.log10(max(rms, 1e-12)), 2), "phase_loss_db": 0.0, "lr_correlation": 1.0}
    if arr.ndim != 2 or 2 not in arr.shape:
        raise ValueError(f"Expected 1D mono or 2D stereo PCM, got {tuple(arr.shape)}")
    left, right = (arr[:, 0], arr[:, 1]) if arr.shape[1] == 2 else (arr[0], arr[1])
    stereo_rms = float(np.sqrt(0.5 * (np.mean(left * left) + np.mean(right * right))))
    mono = 0.5 * (left + right)
    mono_rms = float(np.sqrt(np.mean(mono * mono)))
    st_db = 20.0 * math.log10(max(stereo_rms, 1e-12))
    mn_db = 20.0 * math.log10(max(mono_rms, 1e-12))
    loss_db = max(0.0, st_db - mn_db)
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    corr = float(np.dot(left, right) / denom) if denom > 1e-12 else 1.0
    defects: list[str] = []
    if stereo_rms > 1e-6 and loss_db > float(max_phase_cancel_db):
        defects.append("mono_phone_phase_cancellation")
    if stereo_rms > 1e-6 and corr < float(min_correlation):
        defects.append("mono_phone_low_lr_correlation")
    rep = {
        "passed": not defects, "defects": defects, "is_stereo": True,
        "stereo_rms_dbfs": round(st_db, 2), "mono_rms_dbfs": round(mn_db, 2),
        "phase_loss_db": round(loss_db, 2), "lr_correlation": round(corr, 4),
    }
    json.dumps(rep, ensure_ascii=False, allow_nan=False)
    return rep


def run_v3_cli(argv: Sequence[str]) -> int:
    """CLI handler for `open-koma run "<wish>"` (Mode A `--draft -> --hero` funnel)."""
    ap = argparse.ArgumentParser(prog="open-koma run", description="Run the v3 Mode A (--draft -> --hero) funnel.")
    ap.add_argument("wish", nargs="?", default="", help="Natural-language creative wish (or omit when using --resume-checkpoint).")
    ap.add_argument("--profile", default="local-8gb", choices=tuple(RUNTIME_PROFILES), help="Hardware runtime profile.")
    ap.add_argument("--apache-only", action="store_true", help="Restrict backends strictly to Apache-2.0/MIT permissive weights.")
    ap.add_argument("--region", default="", help="ISO region code (e.g. DE, EU, US, UK, KR, CN).")
    ap.add_argument("--style", default="auto", help="Style preset ID or 'auto'.")
    ap.add_argument("--draft", action="store_true", help="Run Stage 1 (--draft) only and pause at checkpoint.")
    ap.add_argument("--hero", action="store_true", help="Explicitly run Stage 2 (--hero); default Mode A runs --draft -> --hero.")
    ap.add_argument("--pause-after-draft", action="store_true", help="Pause after Stage 1 draft for human or MCP rough-cut inspection.")
    ap.add_argument("--resume-checkpoint", type=Path, default=None, help="Resume Stage 2 (--hero) from a paused draft checkpoint directory.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for v3 draft/hero JSON ledgers.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    add_reroll_cli_args(ap)
    ap.add_argument("--dry-run", action="store_true", help="Deterministic offline CPU plan/compile mode (zero GPU).")
    ap.add_argument("--render-code-pixels", action="store_true", help="Rasterize Tier-1 HyperFrames frames during Hero.")
    ap.add_argument("--json", action="store_true", help="Print strict RFC-8259 JSON summary to stdout.")
    args = ap.parse_args(list(argv))
    runner, rerolls, s_seeds = ModeAFunnelRunner(), parse_reroll_shots(args.reroll_shots), parse_shot_seeds(args.shot_seed)
    if args.resume_checkpoint is not None:
        res = runner.resume_hero_from_checkpoint(args.resume_checkpoint, apache_only=(True if args.apache_only else None), region=args.region, reroll_shots=rerolls, shot_seeds=s_seeds, render_code_pixels=bool(args.render_code_pixels))
    else:
        if not str(args.wish or "").strip(): ap.error("wish is required unless --resume-checkpoint is provided")
        pause = bool(args.pause_after_draft or (args.draft and not args.hero))
        res = runner.run(str(args.wish).strip(), out_dir=args.out_dir, profile=args.profile, apache_only=bool(args.apache_only), region=args.region, style=args.style, pause_after_draft=pause, dry_run=bool(args.dry_run or not args.render_code_pixels), seed=int(args.seed), reroll_shots=rerolls, shot_seeds=s_seeds, render_code_pixels=bool(args.render_code_pixels))
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        g = res["graph"]
        print(f"[open-koma run] status={res['status']} profile={res.get('profile')} shots={len(g.get('shots', []))} contract_hash={g.get('contract_hash', '')[:12]}")
    return 0
