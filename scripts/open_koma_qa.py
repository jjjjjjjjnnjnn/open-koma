#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone pluggable validator for open-koma ShotGraphV3, VideoDesignCapsule, and preset packs."""
from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_HOME_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/]+" + "Users" + r"[\\/]+[A-Za-z0-9_.\-]|"
    + "file" + ":///|/" + "home" + r"/[A-Za-z0-9_.\-]|/" + "Users" + r"/[A-Za-z0-9_.\-])"
)
_BANNED_BIOMETRIC_RE = re.compile("insightface" + "_det|det_10g|2d106det", re.IGNORECASE)


def _finite_num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _reject_const(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")


def _load_strict_text(path: Path) -> tuple[str | None, list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return None, [f"missing_file:{path.name}"]
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("utf8_bom_forbidden")
    if b"\r" in raw:
        errors.append("crlf_forbidden")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        return None, errors + [f"utf8_decode_error:{exc}"]
    if _HOME_PATH_RE.search(text):
        errors.append("pii_home_path_leak")
    if _BANNED_BIOMETRIC_RE.search(text):
        errors.append("banned_biometric_token")
    return text, errors


def _load_strict_json(path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    text, errors = _load_strict_text(path)
    if text is None:
        return None, errors
    try:
        data = json.loads(text, parse_constant=_reject_const)
    except ValueError as exc:
        return None, errors + [f"invalid_json:{exc}"]
    if not isinstance(data, dict):
        return None, errors + ["json_root_must_be_object"]
    return data, errors


def _validate_dialogue(path: Path) -> dict[str, Any]:
    from koma_h3.v3.brain.dialogue_naturalness import audit_dialogue_naturalness

    text, errors = _load_strict_text(path)
    if text is None:
        return {"kind": "dialogue", "target": path.name, "passed": False, "errors": errors}
    payload: Any = text
    if path.suffix.lower() == ".json":
        try:
            payload = json.loads(text, parse_constant=_reject_const)
        except ValueError as exc:
            return {"kind": "dialogue", "target": path.name, "passed": False, "errors": errors + [f"invalid_json:{exc}"]}
    try:
        nat = audit_dialogue_naturalness(payload)
        if not nat["passed"]:
            errors.extend(f"dialogue:{d}" for d in nat["defects"])
        return {
            "kind": "dialogue",
            "target": path.name,
            "passed": not errors,
            "errors": errors,
            "warnings": list(nat.get("warnings") or ()),
            "turn_count": nat["turn_count"],
            "turn_length_cv": nat["turn_length_cv"],
            "cadence_marker_count": nat["cadence_marker_count"],
        }
    except (ValueError, TypeError) as exc:
        return {"kind": "dialogue", "target": path.name, "passed": False, "errors": errors + [f"dialogue_validation_error:{exc}"]}


def _validate_graph(path: Path, *, apache_only: bool = False) -> dict[str, Any]:
    from koma_h3.v3.design.asset_sheets import run_graph_design_preflight
    from koma_h3.v3.funnel import rehearse_shot_graph_pacing, shot_graph_v3_from_dict
    from koma_h3.v3.ir.capabilities import assert_backend_allowed

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "graph", "target": path.name, "passed": False, "errors": errors}
    try:
        graph = shot_graph_v3_from_dict(data)
        if not graph.shots:
            errors.append("graph_has_no_shots")
        if apache_only:
            for shot in graph.shots:
                assert_backend_allowed(shot.backend_id, "apache_only", graph.region)
                bid = shot.backend_id.lower()
                if not (
                    bid.startswith("wan22")
                    or bid in (
                        "hyperframes_html",
                        "svg_canvas_2d",
                        "liveportrait_silent",
                        "google_flow_veo",
                        "framepack_local",
                        "byo_multishot_api",
                    )
                ):
                    errors.append(f"non_apache_backend:{shot.backend_id}")
        preflight = run_graph_design_preflight(graph)
        pacing = rehearse_shot_graph_pacing(graph)
        if not preflight.get("passed", False):
            errors.extend(f"preflight:{d}" for d in (preflight.get("defects") or ()))
        if not pacing.get("passed", False):
            errors.extend(f"pacing:{d}" for d in (pacing.get("defects") or ()))
    except (PermissionError, ValueError, TypeError) as exc:
        errors.append(f"graph_validation_error:{exc}")
    return {"kind": "graph", "target": path.name, "passed": not errors, "errors": errors}


def _validate_capsule(path: Path) -> dict[str, Any]:
    from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "capsule", "target": path.name, "passed": False, "errors": errors}
    try:
        cap = VideoDesignCapsule.from_dict(data)
        if not cap.display_name.strip():
            errors.append("capsule_missing_display_name")
        if not cap.mood_axis.strip():
            errors.append("capsule_missing_mood_axis")
    except (ValueError, TypeError) as exc:
        errors.append(f"capsule_validation_error:{exc}")
    return {"kind": "capsule", "target": path.name, "passed": not errors, "errors": errors}


def _validate_preset(path: Path, *, apache_only: bool = False) -> dict[str, Any]:
    from koma_h3.v3.design.capsule_recipe import VideoDesignCapsule

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "preset", "target": path.name, "passed": False, "errors": errors}
    try:
        cap = VideoDesignCapsule.from_dict(data)
        if not cap.display_name.strip() or not cap.mood_axis.strip():
            errors.append("preset_capsule_incomplete")
    except (ValueError, TypeError) as exc:
        errors.append(f"preset_capsule_error:{exc}")

    assets = data.get("assets_bundled")
    if not isinstance(assets, dict) or assets.get("weights_bytes") != 0 or assets.get("copyrighted_frames") != 0 or assets.get("fonts_bytes") != 0:
        errors.append("preset_must_bundle_zero_weights_frames_fonts")

    rehearsal = data.get("pacing_rehearsal")
    if not isinstance(rehearsal, dict):
        errors.append("preset_pacing_rehearsal_invalid")
    else:
        cost = _finite_num(rehearsal.get("cost_usd"))
        if cost is None or cost != 0.0:
            errors.append("preset_pacing_cost_usd_must_be_zero")
        target_cps = _finite_num(rehearsal.get("target_cps_max"))
        hard_cps = _finite_num(rehearsal.get("hard_cps_max"))
        if target_cps is None or not (0.0 < target_cps <= 8.0):
            errors.append("preset_target_cps_max_out_of_range")
        if hard_cps is None or not (0.0 < hard_cps <= 8.0) or (target_cps is not None and hard_cps < target_cps):
            errors.append("preset_hard_cps_max_out_of_range")

    compiler = data.get("comfyui_compiler_options")
    if not isinstance(compiler, dict):
        errors.append("preset_missing_comfyui_compiler_options")
    else:
        allowed = compiler.get("allowed_apache_prefixes")
        if allowed != ["wan22"]:
            errors.append("preset_allowed_apache_prefixes_must_be_wan22")
        ap_default = compiler.get("apache_only_default")
        if not isinstance(ap_default, bool):
            errors.append("preset_apache_only_default_must_be_bool")
        elif apache_only and not ap_default:
            errors.append("preset_apache_only_default_must_be_true")
        if apache_only or ap_default is True:
            default_bid = compiler.get("default_backend_apache")
            if not isinstance(default_bid, str) or not default_bid.strip().lower().startswith("wan22"):
                errors.append("preset_default_backend_apache_must_be_wan22")

    vram = data.get("hardware_vram_tables")
    if not isinstance(vram, dict):
        errors.append("preset_missing_hardware_vram_tables")
    else:
        rtx = vram.get("rtx_5060_sm120_8gb")
        l4 = vram.get("colab_l4_22gb")
        if not isinstance(rtx, dict) or not rtx:
            errors.append("preset_missing_or_empty_rtx_5060_sm120_8gb_table")
        if not isinstance(l4, dict) or not l4:
            errors.append("preset_missing_or_empty_colab_l4_22gb_table")

    return {"kind": "preset", "target": path.name, "passed": not errors, "errors": errors}


def _validate_provenance(path: Path, *, apache_only: bool = False, allow_diegetic_inserts: bool = False) -> dict[str, Any]:
    from koma_h3.v3.ir.capabilities import assert_backend_allowed
    from koma_h3.v3.qa.real_video_gate import audit_video_provenance

    text, errors = _load_strict_text(path)
    if text is None:
        return {"kind": "provenance", "target": path.name, "passed": False, "errors": errors}
    try:
        raw = json.loads(text, parse_constant=_reject_const)
    except ValueError as exc:
        return {"kind": "provenance", "target": path.name, "passed": False, "errors": errors + [f"invalid_json:{exc}"]}

    deliverable_kind = "final_video"
    min_ratio = 1.0
    output_name = ""
    if isinstance(raw, list):
        manifest: Any = raw
    elif isinstance(raw, dict):
        manifest = raw["shot_manifest"] if "shot_manifest" in raw else raw.get("shots")
        if "deliverable_kind" in raw:
            deliverable_kind = raw["deliverable_kind"]
        if "min_real_video_ratio" in raw:
            min_ratio = raw["min_real_video_ratio"]
        if "output_name" in raw:
            output_name = raw["output_name"]
    else:
        return {"kind": "provenance", "target": path.name, "passed": False, "errors": errors + ["provenance_root_must_be_object_or_array"]}

    try:
        rep = audit_video_provenance(
            manifest,
            deliverable_kind=deliverable_kind,
            min_real_video_ratio=min_ratio,
            output_name=output_name,
            allow_diegetic_inserts=allow_diegetic_inserts,
        )
        if not rep["passed"]:
            errors.extend(f"provenance:{d}" for d in rep["defects"])
        if apache_only:
            for shot in manifest:
                bid = shot.get("backend_id", "") if isinstance(shot, dict) else ""
                reg = shot.get("region", "") if isinstance(shot, dict) and isinstance(shot.get("region", ""), str) else ""
                try:
                    assert_backend_allowed(str(bid or ""), "apache_only", reg)
                except (PermissionError, ValueError):
                    err_tok = f"non_apache_backend:{bid}"
                    if err_tok not in errors:
                        errors.append(err_tok)
        return {
            "kind": "provenance",
            "target": path.name,
            "passed": not errors,
            "errors": errors,
            "shot_count": rep["shot_count"],
            "real_video_count": rep["real_video_count"],
            "used_fallback_count": rep["used_fallback_count"],
            "real_video_ratio": rep["real_video_ratio"],
            "deliverable_kind": rep["deliverable_kind"],
        }
    except (ValueError, TypeError) as exc:
        return {"kind": "provenance", "target": path.name, "passed": False, "errors": errors + [f"provenance_validation_error:{exc}"]}


def _validate_edit_continuity(path: Path) -> dict[str, Any]:
    from koma_h3.v3.qa.continuity_edit_gate import audit_edit_timeline_continuity

    text, errors = _load_strict_text(path)
    if text is None:
        return {"kind": "edit_continuity", "target": path.name, "passed": False, "errors": errors}
    try:
        data = json.loads(text, parse_constant=_reject_const)
    except ValueError as exc:
        return {"kind": "edit_continuity", "target": path.name, "passed": False, "errors": errors + [f"invalid_json:{exc}"]}
    if not isinstance(data, (dict, list)):
        return {"kind": "edit_continuity", "target": path.name, "passed": False, "errors": errors + ["edit_continuity_root_must_be_object_or_array"]}
    try:
        rep = audit_edit_timeline_continuity(data)
        if not rep["passed"]:
            errors.extend(f"edit_continuity:{d}" for d in rep["defects"])
        return {
            "kind": "edit_continuity",
            "target": path.name,
            "passed": not errors,
            "errors": errors,
            "story_shot_count": rep["story_shot_count"],
            "duration_cv": rep["duration_cv"],
            "bridge_count": rep["bridge_count"],
            "bridge_ratio": rep["bridge_ratio"],
            "origins": rep["origins"],
            "jump_cut_shots": rep["jump_cut_shots"],
        }
    except (ValueError, TypeError) as exc:
        return {"kind": "edit_continuity", "target": path.name, "passed": False, "errors": errors + [f"edit_continuity_validation_error:{exc}"]}


def _validate_ledger(path: Path) -> dict[str, Any]:
    from koma_h3.v3.engines.chained_window_planner import validate_continuity_ledger

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "ledger", "target": path.name, "passed": False, "errors": errors}
    try:
        rep = validate_continuity_ledger(data)
        if not rep["passed"]:
            errors.extend(f"ledger:{d}" for d in rep["defects"])
        return {
            "kind": "ledger",
            "target": path.name,
            "passed": not errors,
            "errors": errors,
            "room_count": rep["room_count"],
            "prop_count": rep["prop_count"],
            "banned_ref_count": rep["banned_ref_count"],
            "planned_duration_cv": rep["planned_duration_cv"],
        }
    except (ValueError, TypeError) as exc:
        return {"kind": "ledger", "target": path.name, "passed": False, "errors": errors + [f"ledger_validation_error:{exc}"]}


def _validate_audio_mix(path: Path, *, strict_cinema: bool = False) -> dict[str, Any]:
    from koma_h3.v3.audio.comedy_mix_spec import validate_comedy_audio_mix_plan

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "audio_mix", "target": path.name, "passed": False, "errors": errors}
    try:
        rep = validate_comedy_audio_mix_plan(data, enforce_jl_bridge_crossing=strict_cinema)
        if not rep["passed"]:
            errors.extend(f"audio_mix:{d}" for d in rep["defects"])
        return {
            "kind": "audio_mix",
            "target": path.name,
            "passed": not errors,
            "errors": errors,
            "total_duration_s": rep["total_duration_s"],
            "cut_count": rep["cut_count"],
            "ma_drop_count": rep["ma_drop_count"],
            "ma_drop_ratio": rep["ma_drop_ratio"],
            "jl_bridge_count": rep["jl_bridge_count"],
            "foley_cue_count": rep["foley_cue_count"],
            "dialogue_span_count": rep["dialogue_span_count"],
            "allow_intentional_ma_cuts": rep["allow_intentional_ma_cuts"],
        }
    except (ValueError, TypeError) as exc:
        return {"kind": "audio_mix", "target": path.name, "passed": False, "errors": errors + [f"audio_mix_validation_error:{exc}"]}


def _validate_bundle(path: Path, *, apache_only: bool = False, region: str = "", strict_cinema: bool = False, allow_diegetic_inserts: bool | None = None) -> dict[str, Any]:
    from koma_h3.v3.qa.production_preflight import audit_production_bundle_preflight

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "bundle", "target": path.name, "passed": False, "errors": errors}
    try:
        rep = audit_production_bundle_preflight(data, apache_only=apache_only, region=region, strict_cinema=strict_cinema, allow_diegetic_inserts=allow_diegetic_inserts)
        if not rep["passed"]:
            errors.extend(f"bundle:{d}" for d in rep["defects"])
        return {
            "kind": "bundle", "target": path.name, "passed": not errors, "errors": errors,
            "checks_run": rep["checks_run"], "story_shot_count": rep["story_shot_count"],
            "timeline_duration_s": rep["timeline_duration_s"], "audio_duration_s": rep["audio_duration_s"],
            "cross_check_defects": rep["cross_check_defects"],
        }
    except (PermissionError, ValueError, TypeError, KeyError) as exc:
        return {"kind": "bundle", "target": path.name, "passed": False, "errors": errors + [f"bundle_validation_error:{exc}"]}


def _validate_cinema_narrative(path: Path) -> dict[str, Any]:
    from koma_h3.v3.brain.drama_architect import audit_subtext_dialogue_bible
    from koma_h3.v3.continuity.director_craft import audit_cinema_grammar
    from koma_h3.v3.continuity.spatial_stage_contract import audit_spatial_stage_and_180_axis
    from koma_h3.v3.design.anime_story_demo import audit_anime_story_demo_arc
    from koma_h3.v3.design.narrative_causality import audit_narrative_causality_and_grammar
    from koma_h3.v3.qa.vconte_animatic_gate import audit_post_mix_loudness, audit_real_audio_bridges_and_causality, audit_vconte_pre_gpu_gate

    data, errors = _load_strict_json(path)
    if data is None: return {"kind": "cinema_narrative", "target": path.name, "passed": False, "errors": errors}
    def _sp(sp: Any) -> dict[str, Any]:
        if not isinstance(sp, dict) or "floorplan" not in sp or "stations" not in sp: raise ValueError("spatial_stage requires floorplan and stations")
        return audit_spatial_stage_and_180_axis(sp["floorplan"], sp["stations"])
    def _ab(amx: Any) -> dict[str, Any]:
        cuts = data.get("cut_times_s") if data.get("cut_times_s") is not None else (amx.get("cut_times_s", ()) if isinstance(amx, dict) else ())
        return audit_real_audio_bridges_and_causality(amx, cuts, dialogue_events=data.get("dialogue_events", ()), foley_events=data.get("foley_events", ()))
    def _di(di: Any) -> dict[str, Any]:
        from koma_h3.v3.satsuei.diegetic_insert_compositor_v3 import audit_diegetic_insert_authenticity
        if not isinstance(di, dict) or "frames" not in di or "quad_px" not in di: raise ValueError("diegetic_inserts requires frames and quad_px")
        return audit_diegetic_insert_authenticity(di["frames"], di["quad_px"])
    def _tv(tv: Any) -> dict[str, Any]:
        from koma_h3.v3.design.tv_sol_pastel_craft import audit_tv_sol_visual_craft
        return audit_tv_sol_visual_craft(tv)
    def _bc(bc: Any) -> dict[str, Any]:
        from koma_h3.v3.satsuei.boutique_clean_cel_v3 import audit_boutique_clean_cel_quality
        return audit_boutique_clean_cel_quality(bc)
    def _sk(sk: Any) -> dict[str, Any]:
        from koma_h3.v3.design.sakuga_action_continuity import audit_sakuga_action_plan
        return audit_sakuga_action_plan(sk)
    handlers: dict[str, Any] = {
        "vconte_gate": audit_vconte_pre_gpu_gate, "narrative_structure": audit_narrative_causality_and_grammar,
        "spatial_stage": _sp, "audio_mix_plan": _ab, "story_arc": audit_anime_story_demo_arc,
        "cinema_shots": audit_cinema_grammar, "subtext_bible": audit_subtext_dialogue_bible,
        "loudnorm_report": lambda ln: audit_post_mix_loudness(ln, quiet_ratio=data.get("quiet_ratio")),
        "diegetic_inserts": _di, "tv_sol_craft": _tv, "boutique_clean_cel": _bc, "sakuga_continuity": _sk,
    }
    allowed = set(handlers) | {"cut_times_s", "dialogue_events", "foley_events", "quiet_ratio"}
    sections_run: list[str] = []
    try:
        for k in sorted(set(data) - allowed): errors.append(f"cinema_unknown_key:{k}")
        for key, fn in handlers.items():
            if key not in data: continue
            if data[key] is None: errors.append(f"cinema_null_section:{key}"); continue
            sections_run.append(key); rep = fn(data[key])
            if not rep["passed"]: errors.extend(f"cinema:{d}" for d in rep.get("defects", ()))
        if not sections_run and not errors: errors.append("cinema_narrative_empty_sections")
        return {"kind": "cinema_narrative", "target": path.name, "passed": not errors, "errors": errors, "sections_run": sections_run}
    except (ValueError, TypeError, KeyError) as exc:
        return {"kind": "cinema_narrative", "target": path.name, "passed": False, "errors": errors + [f"cinema_validation_error:{exc}"], "sections_run": sections_run}


def _validate_director_plan(path: Path) -> dict[str, Any]:
    from koma_h3.v3.design.director_one_take import (
        audit_metaphor_emotional_arc, audit_one_take_transition_plan,
        build_and_audit_storyboard_grid, compile_director_long_take_prompt, score_style_bakeoff_matrix,
    )
    from koma_h3.v3.design.previz_3d_contract import audit_previz_3d_contract

    data, errors = _load_strict_json(path)
    if data is None:
        return {"kind": "director_plan", "target": path.name, "passed": False, "errors": errors}
    handlers = {
        "metaphor_arc": audit_metaphor_emotional_arc,
        "storyboard_grid": build_and_audit_storyboard_grid,
        "one_take_transitions": audit_one_take_transition_plan,
        "director_prompt": compile_director_long_take_prompt,
        "style_bakeoff": score_style_bakeoff_matrix,
        "previz_3d": audit_previz_3d_contract,
    }
    sections_run: list[str] = []
    warnings: list[str] = []
    try:
        for k in sorted(set(data) - set(handlers)):
            errors.append(f"director_plan_unknown_key:{k}")
        for key, fn in handlers.items():
            if key not in data:
                continue
            if data[key] is None:
                errors.append(f"director_plan_null_section:{key}"); continue
            sections_run.append(key)
            rep = fn(data[key])
            if not rep["passed"]: errors.extend(f"director_plan:{key}:{d}" for d in rep.get("defects", ()))
            warnings.extend(f"{key}:{w}" for w in rep.get("warnings", ()))
        if not sections_run and not errors: errors.append("director_plan_empty_sections")
        return {"kind": "director_plan", "target": path.name, "passed": not errors, "errors": errors, "warnings": warnings, "sections_run": sections_run}
    except (ValueError, TypeError) as exc:
        return {"kind": "director_plan", "target": path.name, "passed": False, "errors": errors + [f"director_plan_validation_error:{exc}"], "sections_run": sections_run}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate open-koma graphs, capsules, presets, dialogue, provenance, edit continuity, ledgers, audio mix plans, bundles, and director plans offline.")
    ap.add_argument("--graph", type=Path, default=None, help="Path to ShotGraphV3 JSON.")
    ap.add_argument("--capsule", type=Path, default=None, help="Path to VideoDesignCapsule JSON.")
    ap.add_argument("--preset", type=Path, default=None, help="Path to declarative preset.json.")
    ap.add_argument("--dialogue", type=Path, default=None, help="Path to dialogue script (.txt/.md/.json) for naturalness audit.")
    ap.add_argument("--provenance", type=Path, default=None, help="Path to shot provenance manifest JSON.")
    ap.add_argument("--edit-continuity", type=Path, default=None, help="Path to edit timeline manifest JSON for continuity audit.")
    ap.add_argument("--ledger", type=Path, default=None, help="Path to continuity ledger JSON for validation.")
    ap.add_argument("--audio-mix", type=Path, default=None, help="Path to declarative comedy audio mix plan JSON.")
    ap.add_argument("--bundle", type=Path, default=None, help="Path to unified production bundle JSON.")
    ap.add_argument("--director-plan", type=Path, default=None, help="Path to Phase 6 director/previz plan JSON.")
    ap.add_argument("--cinema-narrative", type=Path, default=None, help="Path to Phase 10 narrative/spatial/vconte JSON.")
    ap.add_argument("--strict-cinema", action="store_true", help="Require narrative_structure, spatial_stage, and vconte_gate on --bundle.")
    ap.add_argument("--allow-diegetic-inserts", action="store_true", help="Allow bounded diegetic_homography_insert shots on --provenance/--bundle.")
    ap.add_argument("--region", type=str, default="", help="Optional region code override (for --bundle).")
    ap.add_argument("--apache-only", action="store_true", help="Enforce pure Apache-2.0/MIT backends on --graph/--preset/--provenance/--bundle.")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON report.")
    args = ap.parse_args(list(argv) if argv is not None else None)

    checks: list[dict[str, Any]] = []
    if args.graph is not None:
        checks.append(_validate_graph(args.graph, apache_only=bool(args.apache_only)))
    if args.capsule is not None:
        checks.append(_validate_capsule(args.capsule))
    if args.preset is not None:
        checks.append(_validate_preset(args.preset, apache_only=bool(args.apache_only)))
    if args.dialogue is not None:
        checks.append(_validate_dialogue(args.dialogue))
    if args.provenance is not None:
        checks.append(_validate_provenance(args.provenance, apache_only=bool(args.apache_only), allow_diegetic_inserts=bool(args.allow_diegetic_inserts)))
    if args.edit_continuity is not None:
        checks.append(_validate_edit_continuity(args.edit_continuity))
    if args.ledger is not None:
        checks.append(_validate_ledger(args.ledger))
    if args.audio_mix is not None:
        checks.append(_validate_audio_mix(args.audio_mix, strict_cinema=bool(args.strict_cinema)))
    if args.bundle is not None:
        checks.append(_validate_bundle(args.bundle, apache_only=bool(args.apache_only), region=str(args.region or ""), strict_cinema=bool(args.strict_cinema), allow_diegetic_inserts=True if args.allow_diegetic_inserts else None))
    if args.director_plan is not None:
        checks.append(_validate_director_plan(args.director_plan))
    if args.cinema_narrative is not None:
        checks.append(_validate_cinema_narrative(args.cinema_narrative))

    if not checks:
        err = {"schema_version": "1.0", "passed": False, "checks": [], "error": "Provide at least one of --graph, --capsule, --preset, --dialogue, --provenance, --edit-continuity, --ledger, --audio-mix, --bundle, --director-plan, or --cinema-narrative."}
        print(json.dumps(err, ensure_ascii=False, allow_nan=False) if args.json else f"[open-koma-qa] FAIL: {err['error']}")
        return 1

    passed = all(c["passed"] for c in checks)
    report = {"schema_version": "1.0", "passed": passed, "checks": checks}
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        for c in checks:
            tag = "PASS" if c["passed"] else f"FAIL ({', '.join(c['errors'])})"
            print(f"[open-koma-qa] {c['kind']} {c['target']}: {tag}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
