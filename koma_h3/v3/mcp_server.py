# SPDX-License-Identifier: Apache-2.0
"""Lightweight pure-stdlib JSON-RPC 2.0 stdio MCP plugin for open-koma Phase 3 (10 tools)."""
from __future__ import annotations

from collections.abc import Mapping
import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

from koma_h3 import __version__ as _KOMA_VERSION
from koma_h3.v3.brain.playable_linter import lint_shot_graph_playability
from koma_h3.v3.compiler import HybridShotGraphCompiler
from koma_h3.v3.continuity.floorplan_and_critic import (
    apply_critic_patches_to_graph, build_draft_review_packet, parse_multimodal_critic_response,
)
from koma_h3.v3.design.asset_sheets import run_graph_design_preflight
from koma_h3.v3.funnel import ModeAFunnelRunner, rehearse_shot_graph_pacing, shot_graph_v3_from_dict
from koma_h3.v3.ir.capabilities import assert_backend_allowed, normalize_region, resolve_allowed_backends
from koma_h3.v3.ir.continuity_state import compute_net_frame_budget, lint_keyframe_instant_prompt, lint_motion_process_prompt
from koma_h3.v3.ir.shot_graph_v3 import CADENCE_MODES, diff_shot_graphs, lint_clean_visual_prompt, topological_render_order
from koma_h3.v3.mcp_receipt import AsyncJobStore, build_retry_scene_contract, build_video_receipt, select_scene_take
from koma_h3.v3.profiles import RUNTIME_PROFILES, resolve_runtime_profile

__all__ = ["JSONRPC_VERSION", "MCP_PROTOCOL_VERSION", "MCP_TOOL_SPECS", "PATCH_WHITELIST", "handle_jsonrpc_request", "serve_stdio"]
_JOB_STORE = AsyncJobStore()
JSONRPC_VERSION, MCP_PROTOCOL_VERSION, MAX_GRAPH_BYTES, MAX_JSON_DEPTH = "2.0", "2024-11-05", 8 * 1024 * 1024, 128
PROFILE_ENUM = list(RUNTIME_PROFILES)
_REDACT_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\"<>|]+|/(?:home|Users)/[^\s'\"<>|]+")
_PATCH_PROPERTIES: dict[str, dict[str, Any]] = {
    "frame_count": {"type": "integer", "minimum": 1},
    "clean_visual_prompt": {"type": "string", "minLength": 1},
    "keyframe_instant_prompt": {"type": "string"}, "motion_process_prompt": {"type": "string"},
    "dialogue_text": {"type": "string"}, "emotion_arc_tag": {"type": "string"},
    "cadence_mode": {"type": "string", "enum": list(CADENCE_MODES)},
    "trim_head_frames": {"type": "integer", "minimum": 0}, "trim_tail_frames": {"type": "integer", "minimum": 0},
    "audio_in_offset_ms": {"type": "integer"}, "audio_out_tail_ms": {"type": "integer"},
    "listener_silent_action": {"type": "string"}, "end_state_ongoing_motion": {"type": "string"},
    "continuity_ambient_bed": {"type": "string"}, "director_rationale": {"type": "string"},
    "seed": {"type": ["integer", "null"], "minimum": 0},
}
PATCH_WHITELIST: tuple[str, ...] = tuple(_PATCH_PROPERTIES)
MCP_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "koma_wish_draft", "description": "Run Mode A Stage 1 (--draft) through QDCreativeBrain + HybridShotGraphCompiler; return graph hash, playability gate, draft ledger and optional checkpoint_dir.", "inputSchema": {"type": "object", "properties": {
        "wish": {"type": "string", "minLength": 1}, "profile": {"type": "string", "enum": PROFILE_ENUM, "default": "local-8gb"},
        "apache_only": {"type": "boolean", "default": False}, "region": {"type": "string", "default": ""},
        "style": {"type": "string", "default": "auto"}, "out_dir": {"type": "string"}, "seed": {"type": "integer", "default": 42},
    }, "required": ["wish"], "additionalProperties": False}},
    {"name": "koma_inspect_graph", "description": "Strictly rebuild and validate a ShotGraphV3: DAG order, license/region compliance, playability gates and net-duration budget.", "inputSchema": {"type": "object", "properties": {
        "graph": {"type": "object"}, "graph_path": {"type": "string", "minLength": 1},
        "apache_only": {"type": "boolean", "default": False}, "region": {"type": "string", "default": ""},
    }, "oneOf": [{"required": ["graph"]}, {"required": ["graph_path"]}], "additionalProperties": False}},
    {"name": "koma_patch_shot", "description": "Whitelist-only surgical patch of one shot; returns patched graph and PaperContract diff proving unchanged shots never re-render.", "inputSchema": {"type": "object", "properties": {
        "graph": {"type": "object"}, "shot_id": {"type": "string", "minLength": 1},
        "patch": {"type": "object", "properties": _PATCH_PROPERTIES, "additionalProperties": False},
    }, "required": ["graph", "shot_id", "patch"], "additionalProperties": False}},
    {"name": "koma_render_hero", "description": "Run Mode A Stage 2 (--hero) from a graph dict or paused draft checkpoint_dir; returns a strict RFC-8259 VAgentX hero ledger.", "inputSchema": {"type": "object", "properties": {
        "graph": {"type": "object"}, "checkpoint_dir": {"type": "string", "minLength": 1},
        "profile": {"type": "string", "enum": PROFILE_ENUM, "default": "local-8gb"}, "apache_only": {"type": "boolean"},
        "region": {"type": "string", "default": ""}, "dry_run": {"type": "boolean", "default": True},
        "render_code_pixels": {"type": "boolean", "default": False},
    }, "oneOf": [{"required": ["graph"]}, {"required": ["checkpoint_dir"]}], "additionalProperties": False}},
    {"name": "koma_job_submit", "description": "Submit koma_wish_draft or koma_render_hero to the bounded in-memory AsyncJobStore; returns the job snapshot and video_receipt.", "inputSchema": {"type": "object", "properties": {
        "tool": {"type": "string", "enum": ["koma_wish_draft", "koma_render_hero"]}, "arguments": {"type": "object"},
        "execute_now": {"type": "boolean", "default": True},
    }, "required": ["tool", "arguments"], "additionalProperties": False}},
    {"name": "koma_job_status", "description": "Query or cancel an async video job by job_id from the bounded in-memory AsyncJobStore.", "inputSchema": {"type": "object", "properties": {
        "job_id": {"type": "string", "minLength": 1}, "cancel": {"type": "boolean", "default": False},
    }, "required": ["job_id"], "additionalProperties": False}},
    {"name": "koma_draft_review_packet", "description": "Build a strict multimodal draft review packet (video URI, floorplan lock, physics report, Qwen2.5-Omni/host prompt) for closed-loop critique.", "inputSchema": {"type": "object", "properties": {
        "graph": {"type": "object"}, "draft_video_uri": {"type": "string", "minLength": 1}, "physics_report": {"type": "object"},
        "floorplan": {"type": "object"}, "review_strip_uris": {"type": "array", "items": {"type": "string"}},
    }, "required": ["graph", "draft_video_uri", "physics_report"], "additionalProperties": False}},
    {"name": "koma_apply_critic_patch", "description": "Parse a multimodal critic verdict and apply whitelist-only per-shot patches; returns patched graph, PaperContract diff, and video_receipt.", "inputSchema": {"type": "object", "properties": {
        "graph": {"type": "object"}, "verdict": {"type": "object"}, "critic_backend": {"type": "string", "default": "mcp_host_vlm"},
    }, "required": ["graph", "verdict"], "additionalProperties": False}},
    {"name": "koma_select_scene_take", "description": "Select an existing shot take non-destructively while preserving all other takes.", "inputSchema": {"type": "object", "properties": {"shot_id": {"type": "string", "minLength": 1}, "take_id": {"type": "string", "minLength": 1}, "available_takes": {"type": "array", "items": {"type": "string"}}, "base_contract_hash": {"type": "string", "default": ""}}, "required": ["shot_id", "take_id", "available_takes"], "additionalProperties": False}},
    {"name": "koma_retry_scene", "description": "Plan a non-overwrite retry take for a shot (defaults to render=False, zero GPU).", "inputSchema": {"type": "object", "properties": {"shot_id": {"type": "string", "minLength": 1}, "reason": {"type": "string", "default": ""}, "render": {"type": "boolean", "default": False}, "seed": {"type": "integer"}, "next_take_version": {"type": "integer", "minimum": 1, "default": 2}, "base_contract_hash": {"type": "string", "default": ""}}, "required": ["shot_id"], "additionalProperties": False}},
)
class _ToolError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message); self.code, self.message = int(code), str(message)
def _reject_constant(token: str) -> Any: raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token}")
def _safe_text(message: str) -> str:
    text = _REDACT_PATH_RE.sub("<REDACTED_PATH>", " ".join(str(message or "").split()))
    return text[:300] if text else "operation failed"
def _error_response(req_id: Any, code: int, message: str) -> dict[str, Any]: return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": {"code": int(code), "message": _safe_text(message)}}
def _check_args(args: Any, *, allowed: set[str], required: tuple[str, ...], where: str) -> dict[str, Any]:
    if args is None: args = {}
    if not isinstance(args, Mapping): raise _ToolError(-32602, f"{where} arguments must be a JSON object")
    unknown = sorted(str(k) for k in args if k not in allowed)
    if unknown: raise _ToolError(-32602, f"{where} unknown argument(s): {', '.join(unknown)}")
    missing = [k for k in required if k not in args or args[k] is None]
    if missing: raise _ToolError(-32602, f"{where} missing required argument(s): {', '.join(missing)}")
    return dict(args)
def _as_str(value: Any, name: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str): raise _ToolError(-32602, f"{name} must be a string")
    if not allow_empty and not value.strip(): raise _ToolError(-32602, f"{name} must be non-empty")
    return value
def _as_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool): raise _ToolError(-32602, f"{name} must be a boolean")
    return value
def _resolve_safe_rel_path(raw_path: Any, field_name: str) -> tuple[Path, str]:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise _ToolError(-32602, f"{field_name} must be a non-empty relative path")
    value = raw_path.strip()
    norm = value.replace("\\", "/")
    if "\x00" in value or norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha()):
        raise _ToolError(-32602, f"{field_name} must be a relative path within the workspace")
    parts = [p for p in norm.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        raise _ToolError(-32602, f"{field_name} traversal rejected")
    root = Path.cwd().resolve()
    try:
        resolved = root.joinpath(*parts).resolve(strict=False)
    except OSError:
        raise _ToolError(-32602, f"{field_name} is not resolvable") from None
    if resolved != root and root not in resolved.parents:
        raise _ToolError(-32602, f"{field_name} escapes the workspace root")
    return resolved, "/".join(parts)
def _load_graph_file(raw_path: Any) -> Mapping[str, Any]:
    resolved, _rel = _resolve_safe_rel_path(raw_path, "graph_path")
    if not resolved.is_file():
        raise _ToolError(-32602, "graph_path not found")
    try:
        if resolved.stat().st_size > MAX_GRAPH_BYTES:
            raise _ToolError(-32602, "graph_path file too large")
        content = resolved.read_bytes()
    except OSError:
        raise _ToolError(-32602, "graph_path cannot be read") from None
    if content.startswith(b"\xef\xbb\xbf"):
        raise _ToolError(-32602, "graph_path must be UTF-8 without BOM")
    try:
        parsed = json.loads(content.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError):
        raise _ToolError(-32602, "graph_path does not contain valid strict JSON") from None
    if not isinstance(parsed, Mapping):
        raise _ToolError(-32602, "graph_path JSON must be an object")
    return parsed
def _tool_wish_draft(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"wish", "profile", "apache_only", "region", "style", "out_dir", "seed"}, required=("wish",), where="koma_wish_draft")
    wish, profile = _as_str(a["wish"], "wish", allow_empty=False), _as_str(a.get("profile", "local-8gb"), "profile", allow_empty=False)
    apache, region, style = _as_bool(a.get("apache_only", False), "apache_only"), _as_str(a.get("region", ""), "region"), _as_str(a.get("style", "auto"), "style")
    seed = a.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise _ToolError(-32602, "seed must be an integer")
    out_dir_raw = a.get("out_dir")
    out_dir_path, out_dir_rel = (None, None) if out_dir_raw is None else _resolve_safe_rel_path(out_dir_raw, "out_dir")
    res = ModeAFunnelRunner().run(wish, out_dir=out_dir_path, profile=profile, apache_only=apache, region=region, style=style, pause_after_draft=True, seed=seed, dry_run=True, render_code_pixels=False)
    graph = res["graph"]
    return {
        "graph_id": graph["graph_id"], "contract_hash": graph["contract_hash"], "shot_count": len(graph["shots"]),
        "playability_passed": bool(res["playability_passed"]), "draft_graph": graph, "checkpoint_dir": out_dir_rel,
        "draft_ledger": res["draft_ledger"], "playability_report": res["playability_report"], "profile": res["profile"], "status": res["status"],
    }
def _tool_inspect_graph(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"graph", "graph_path", "apache_only", "region"}, required=(), where="koma_inspect_graph")
    has_graph, has_path = a.get("graph") is not None, a.get("graph_path") is not None
    if has_graph == has_path:
        raise _ToolError(-32602, "provide exactly one of graph or graph_path")
    graph_payload = a["graph"] if has_graph else _load_graph_file(a["graph_path"])
    apache, region_arg = _as_bool(a.get("apache_only", False), "apache_only"), _as_str(a.get("region", ""), "region")
    try:
        graph = shot_graph_v3_from_dict(graph_payload)
    except ValueError as exc:
        raise _ToolError(-32602, f"invalid graph: {_safe_text(str(exc))}") from None
    eff_apache = bool(apache) or graph.license_policy == "apache_only"
    eff_policy, eff_region = ("apache_only" if eff_apache else graph.license_policy), normalize_region(region_arg or graph.region)
    for shot in graph.shots:
        assert_backend_allowed(shot.backend_id, eff_policy, eff_region)
    order, issues, per_shot = topological_render_order(graph), {}, []
    for shot in graph.shots:
        lint = list(lint_clean_visual_prompt(shot.clean_visual_prompt))
        if shot.keyframe_instant_prompt:
            lint.extend(lint_keyframe_instant_prompt(shot.keyframe_instant_prompt))
        if shot.motion_process_prompt:
            lint.extend(lint_motion_process_prompt(shot.motion_process_prompt))
        if lint:
            issues[shot.shot_id] = lint
        per_shot.append({"shot_id": shot.shot_id, "content_hash": shot.content_hash, **compute_net_frame_budget(shot.frame_count, shot.trim_head_frames, shot.trim_tail_frames, graph.fps)})
    if issues:
        raise _ToolError(-32602, f"playability gate failed for shot(s): {sorted(issues)}")
    play_rep = lint_shot_graph_playability(graph)
    if not bool(play_rep.get("passed", False)):
        raise _ToolError(-32602, f"playable script gate failed for shot(s): {play_rep.get('failed_shots', [])}")
    design_preflight, pacing = run_graph_design_preflight(graph), rehearse_shot_graph_pacing(graph)
    if not design_preflight["passed"]:
        raise _ToolError(-32602, f"design preflight failed: {design_preflight['defects']}")
    total_raw, total_net, fps = sum(int(x["raw_frames"]) for x in per_shot), sum(int(x["net_frames"]) for x in per_shot), float(graph.fps)
    report = {
        "schema_version": "3.0", "graph_id": graph.graph_id, "contract_hash": graph.contract_hash, "shot_count": len(graph.shots),
        "dag_valid": True, "render_order": order, "license_policy": eff_policy, "region": eff_region,
        "allowed_backends": list(resolve_allowed_backends(apache_only=eff_apache, region=eff_region)),
        "license_ok": True, "region_ok": True, "playability_passed": True, "playability_issues": {},
        "playability_report": play_rep, "design_preflight": design_preflight, "pacing_rehearsal": pacing,
        "net_duration_budget": {"fps": fps, "total_raw_frames": total_raw, "total_net_frames": total_net, "raw_duration_s": round(total_raw / fps, 4), "net_duration_s": round(total_net / fps, 4)},
        "per_shot_budget": per_shot, "target_canvas": [int(v) for v in graph.target_canvas], "valid": True,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report
def _tool_patch_shot(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"graph", "shot_id", "patch"}, required=("graph", "shot_id", "patch"), where="koma_patch_shot")
    shot_id, patch_raw = _as_str(a["shot_id"], "shot_id", allow_empty=False).strip(), a["patch"]
    if not isinstance(patch_raw, Mapping):
        raise _ToolError(-32602, "patch must be a JSON object")
    bad = sorted(str(k) for k in patch_raw if k not in _PATCH_PROPERTIES)
    if bad:
        raise _ToolError(-32602, f"patch field(s) not allowed: {', '.join(bad)}")
    updates: dict[str, Any] = {}
    for key, value in patch_raw.items():
        spec = _PATCH_PROPERTIES[key]
        if spec["type"] == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise _ToolError(-32602, f"patch.{key} must be an integer")
            if "minimum" in spec and value < spec["minimum"]:
                raise _ToolError(-32602, f"patch.{key} must be >= {spec['minimum']}")
        else:
            if not isinstance(value, str) or len(value) < spec.get("minLength", 0):
                raise _ToolError(-32602, f"patch.{key} must be a valid string")
            if key == "cadence_mode" and value not in spec["enum"]:
                raise _ToolError(-32602, f"patch.cadence_mode must be one of {spec['enum']}")
        updates[key] = value
    try:
        prev = shot_graph_v3_from_dict(a["graph"])
    except ValueError as exc:
        raise _ToolError(-32602, f"invalid graph: {_safe_text(str(exc))}") from None
    idx = next((i for i, s in enumerate(prev.shots) if s.shot_id == shot_id), None)
    if idx is None:
        raise _ToolError(-32602, f"unknown shot_id: {shot_id}")
    old_shot = prev.shots[idx]
    try:
        new_shot = replace(old_shot, **updates)
        shots = list(prev.shots)
        shots[idx] = new_shot
        patched = replace(prev, shots=tuple(shots))
    except ValueError as exc:
        raise _ToolError(-32602, f"invalid patch: {_safe_text(str(exc))}") from None
    diff = diff_shot_graphs(prev, patched)
    ch_changed = new_shot.content_hash != old_shot.content_hash; rerender = bool(diff["changed"] or diff["added"] or diff["removed"])
    receipt = build_video_receipt(tool_name="koma_patch_shot", request_payload={"graph_id": prev.graph_id, "shot_id": shot_id, "patch": dict(patch_raw), "base_contract_hash": prev.contract_hash}, contract_hash=patched.contract_hash, diff=diff, quality_gates={"content_hash_changed": ch_changed, "rerender_required": rerender})
    return {
        "shot_id": shot_id, "patched_shot": new_shot.to_dict(), "patched_graph": patched.to_dict(), "diff": diff,
        "changed_shots": list(diff["changed"]), "unchanged_shots": list(diff["unchanged"]),
        "added_shots": list(diff["added"]), "removed_shots": list(diff["removed"]),
        "content_hash_changed": ch_changed, "rerender_required": rerender, "contract_hash": patched.contract_hash,
        "video_receipt": receipt,
    }
def _tool_render_hero(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"graph", "checkpoint_dir", "profile", "apache_only", "region", "dry_run", "render_code_pixels"}, required=(), where="koma_render_hero")
    has_graph, has_ckpt = a.get("graph") is not None, a.get("checkpoint_dir") is not None
    if has_graph == has_ckpt:
        raise _ToolError(-32602, "provide exactly one of graph or checkpoint_dir")
    profile = _as_str(a.get("profile", "local-8gb"), "profile", allow_empty=False)
    if profile not in RUNTIME_PROFILES:
        raise _ToolError(-32602, f"unknown profile: {profile}")
    region, dry_run = _as_str(a.get("region", ""), "region"), _as_bool(a.get("dry_run", True), "dry_run")
    render_pixels, apache_raw = _as_bool(a.get("render_code_pixels", False), "render_code_pixels"), a.get("apache_only")
    if apache_raw is not None and not isinstance(apache_raw, bool):
        raise _ToolError(-32602, "apache_only must be a boolean")
    eff_render_pixels = False if dry_run else render_pixels
    runner = ModeAFunnelRunner()
    if has_graph:
        try:
            graph = shot_graph_v3_from_dict(a["graph"])
        except ValueError as exc:
            raise _ToolError(-32602, f"invalid graph: {_safe_text(str(exc))}") from None
        req_apache = bool(apache_raw) if apache_raw is not None else graph.license_policy == "apache_only"
        pcfg = resolve_runtime_profile(profile, apache_only=req_apache, region=region or graph.region)
        ledger = HybridShotGraphCompiler().compile(graph, apache_only=bool(pcfg["license_policy"] == "apache_only"), region=str(pcfg["region"]), render_code_pixels=eff_render_pixels)
        graph_dict, checkpoint_out, effective_profile = graph.to_dict(), None, profile
    else:
        ckpt_path, ckpt_rel = _resolve_safe_rel_path(a["checkpoint_dir"], "checkpoint_dir")
        try:
            res = runner.resume_hero_from_checkpoint(ckpt_path, apache_only=apache_raw, region=region, render_code_pixels=eff_render_pixels)
        except FileNotFoundError:
            raise _ToolError(-32602, "checkpoint_dir not found or missing draft_graph_v3.json") from None
        ledger, graph_dict = res["hero_ledger"], res["graph"]
        checkpoint_out = ckpt_rel
        effective_profile = res.get("profile") if res.get("profile") in RUNTIME_PROFILES else profile
    eff_apache = ledger.get("license_policy") == "apache_only"
    eff_region = str(ledger.get("region") or "")
    pcfg = resolve_runtime_profile(str(effective_profile), apache_only=eff_apache, region=eff_region)
    receipt = build_video_receipt(tool_name="koma_render_hero", request_payload={"graph_id": ledger["graph_id"], "dry_run": dry_run, "profile": effective_profile, "region": eff_region, "render_code_pixels": eff_render_pixels, "checkpoint_dir": checkpoint_out or ""}, contract_hash=ledger["contract_hash"], plan_hash=ledger["plan_hash"], diff=ledger["diff"], quality_gates={"all_prompt_lints_clean": all(not v for v in ledger["prompt_lint"].values()), "license_policy": ledger["license_policy"]})
    payload: dict[str, Any] = {
        "schema_version": "3.0", "mode": "mode_a", "status": "completed_hero", "resumed_from_draft": not has_graph, "hero_executed": True,
        "profile": effective_profile, "runtime_profile": pcfg, "apache_only": bool(ledger.get("license_policy") == "apache_only"),
        "region": ledger.get("region"), "dry_run": dry_run, "render_code_pixels": eff_render_pixels, "checkpoint_dir": checkpoint_out,
        "graph_id": ledger["graph_id"], "contract_hash": ledger["contract_hash"], "plan_hash": ledger["plan_hash"],
        "rendered_shots": list(ledger["rendered_shots"]), "cached_shots": list(ledger["cached_shots"]),
        "diff": ledger["diff"], "hero_ledger": ledger, "graph": graph_dict, "video_receipt": receipt,
    }
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload
def _tool_job_submit(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"tool", "arguments", "execute_now"}, required=("tool", "arguments"), where="koma_job_submit")
    tool, target = _as_str(a["tool"], "tool", allow_empty=False), a["arguments"]
    if tool not in ("koma_wish_draft", "koma_render_hero"):
        raise _ToolError(-32602, "tool must be koma_wish_draft or koma_render_hero")
    if not isinstance(target, Mapping):
        raise _ToolError(-32602, "arguments must be a JSON object")
    execute_now = _as_bool(a.get("execute_now", True), "execute_now")
    return _JOB_STORE.submit(tool, dict(target), executor=(lambda: _TOOL_HANDLERS[tool](target)) if execute_now else None)
def _tool_job_status(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"job_id", "cancel"}, required=("job_id",), where="koma_job_status")
    job_id, cancel = _as_str(a["job_id"], "job_id", allow_empty=False), _as_bool(a.get("cancel", False), "cancel")
    snap = _JOB_STORE.cancel(job_id) if cancel else _JOB_STORE.get(job_id)
    if snap is None: raise _ToolError(-32602, "unknown job_id")
    return snap
def _tool_draft_review_packet(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"graph", "draft_video_uri", "physics_report", "floorplan", "review_strip_uris"}, required=("graph", "draft_video_uri", "physics_report"), where="koma_draft_review_packet")
    graph = shot_graph_v3_from_dict(a["graph"])
    return build_draft_review_packet(graph, draft_video_uri=_as_str(a["draft_video_uri"], "draft_video_uri", allow_empty=False), physics_report=a["physics_report"], floorplan=a.get("floorplan"), review_strip_uris=a.get("review_strip_uris") or ())
def _tool_apply_critic_patch(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"graph", "verdict", "critic_backend"}, required=("graph", "verdict"), where="koma_apply_critic_patch")
    graph = shot_graph_v3_from_dict(a["graph"])
    verdict = parse_multimodal_critic_response(a["verdict"], critic_backend=_as_str(a.get("critic_backend", "mcp_host_vlm"), "critic_backend", allow_empty=False))
    patched, diff = apply_critic_patches_to_graph(graph, verdict)
    receipt = build_video_receipt(tool_name="koma_apply_critic_patch", request_payload={"graph_id": graph.graph_id, "critic_backend": verdict.critic_backend, "base_contract_hash": graph.contract_hash}, contract_hash=patched.contract_hash, diff={"changed": diff["changed"], "unchanged": diff["unchanged"], "added": [], "removed": []}, quality_gates={"critic_overall_pass": verdict.overall_pass, "applied_ops": len(diff["applied_ops"])})
    return {"verdict": verdict.to_dict(), "patched_graph": patched.to_dict(), "diff": diff, "contract_hash": patched.contract_hash, "video_receipt": receipt}
def _tool_select_scene_take(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"shot_id", "take_id", "available_takes", "base_contract_hash"}, required=("shot_id", "take_id", "available_takes"), where="koma_select_scene_take")
    if not isinstance(a["available_takes"], list): raise _ToolError(-32602, "available_takes must be a list")
    return select_scene_take(_as_str(a["shot_id"], "shot_id", allow_empty=False), _as_str(a["take_id"], "take_id", allow_empty=False), a["available_takes"], base_contract_hash=_as_str(a.get("base_contract_hash", ""), "base_contract_hash"))
def _tool_retry_scene(args: Mapping[str, Any]) -> dict[str, Any]:
    a = _check_args(args, allowed={"shot_id", "reason", "render", "seed", "next_take_version", "base_contract_hash"}, required=("shot_id",), where="koma_retry_scene")
    return build_retry_scene_contract(_as_str(a["shot_id"], "shot_id", allow_empty=False), reason=_as_str(a.get("reason", ""), "reason"), render=_as_bool(a.get("render", False), "render"), seed=a.get("seed"), next_take_version=a.get("next_take_version", 2), base_contract_hash=_as_str(a.get("base_contract_hash", ""), "base_contract_hash"))
_TOOL_HANDLERS = {"koma_wish_draft": _tool_wish_draft, "koma_inspect_graph": _tool_inspect_graph, "koma_patch_shot": _tool_patch_shot, "koma_render_hero": _tool_render_hero, "koma_job_submit": _tool_job_submit, "koma_job_status": _tool_job_status, "koma_draft_review_packet": _tool_draft_review_packet, "koma_apply_critic_patch": _tool_apply_critic_patch, "koma_select_scene_take": _tool_select_scene_take, "koma_retry_scene": _tool_retry_scene}
def _handle_tools_call(params: Mapping[str, Any]) -> dict[str, Any]:
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise _ToolError(-32602, "Invalid params: tool name must be a non-empty string")
    if name not in _TOOL_HANDLERS:
        raise _ToolError(-32602, f"Unknown tool: {name}")
    tool_args = params.get("arguments", {})
    if tool_args is None:
        tool_args = {}
    if not isinstance(tool_args, Mapping):
        raise _ToolError(-32602, "Invalid params: arguments must be a JSON object")
    try:
        payload = _TOOL_HANDLERS[name](tool_args)
    except _ToolError:
        raise
    except PermissionError as exc:
        raise _ToolError(-32001, _safe_text(str(exc))) from None
    except ValueError as exc:
        raise _ToolError(-32602, _safe_text(str(exc))) from None
    except OSError:
        raise _ToolError(-32603, "Filesystem operation failed") from None
    except Exception:
        raise _ToolError(-32603, "Internal tool error") from None
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return {"content": [{"type": "text", "text": text}], "isError": False, "structuredContent": payload}
def handle_jsonrpc_request(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """Handle one JSON-RPC 2.0 MCP request; never raises and never leaks stack traces or local paths."""
    if not isinstance(request, Mapping):
        return _error_response(None, -32600, "Invalid Request: request must be a JSON object")
    is_notification = "id" not in request
    req_id: Any = None

    def _error(code: int, message: str) -> dict[str, Any] | None:
        return None if is_notification else _error_response(req_id, code, message)

    try:
        raw_id = request.get("id")
        if "id" in request and not (raw_id is None or (isinstance(raw_id, (str, int, float)) and not isinstance(raw_id, bool))):
            return _error_response(None, -32600, "Invalid Request: id must be string, number, or null")
        if isinstance(raw_id, float) and not math.isfinite(raw_id):
            return _error_response(None, -32600, "Invalid Request: id must be finite")
        req_id = raw_id if "id" in request else None
        if request.get("jsonrpc") != JSONRPC_VERSION:
            return _error(-32600, "Invalid Request: jsonrpc must be '2.0'")
        method = request.get("method")
        if not isinstance(method, str) or not method.strip():
            return _error(-32600, "Invalid Request: method must be a non-empty string")
        params = request.get("params", {})
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return _error(-32602, "Invalid params: params must be a JSON object")
        if method == "initialize":
            result: dict[str, Any] = {"protocolVersion": MCP_PROTOCOL_VERSION, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "open-koma-v3-mcp", "version": _KOMA_VERSION}, "instructions": "Pure-stdlib stdio MCP plugin for open-koma v3 draft->hero funnel and take management."}
        elif method == "ping": result = {}
        elif method == "notifications/initialized": result = {}
        elif method == "tools/list": result = {"tools": copy.deepcopy(list(MCP_TOOL_SPECS))}
        elif method == "tools/call": result = _handle_tools_call(params)
        else: return _error(-32601, f"Method not found: {method}")
        if is_notification:
            return None
        return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}
    except _ToolError as exc:
        if is_notification:
            return None
        return _error_response(req_id, exc.code, exc.message)
    except Exception:
        if is_notification:
            return None
        return _error_response(req_id, -32603, "Internal error")
def _check_json_depth(raw: str, limit: int = MAX_JSON_DEPTH) -> None:
    depth = 0
    for ch in re.sub(r'"(?:\\.|[^"\\])*"', "", raw):
        depth += 1 if ch in "{[" else (-1 if ch in "}]" and depth > 0 else 0)
        if depth > limit:
            raise ValueError("JSON nesting depth exceeded")
def serve_stdio(stdin: Any = None, stdout: Any = None) -> int:
    """Read line-delimited JSON-RPC 2.0 requests from stdin and write one strict JSON-RPC response per line."""
    in_stream, out_stream = (sys.stdin if stdin is None else stdin), (sys.stdout if stdout is None else stdout)
    for raw_line in in_stream:
        if isinstance(raw_line, bytes):
            oversize = len(raw_line) > MAX_GRAPH_BYTES
            line = "" if oversize else raw_line.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
        else:
            line = str(raw_line)
            oversize = len(line.encode("utf-8")) > MAX_GRAPH_BYTES
            line = "" if oversize else line.lstrip("\ufeff").strip()
        if oversize:
            response = _error_response(None, -32600, "Invalid Request: line exceeds maximum size")
        elif not line:
            continue
        else:
            try:
                _check_json_depth(line)
                parsed = json.loads(line, parse_constant=_reject_constant)
            except (ValueError, TypeError, RecursionError):
                response = _error_response(None, -32700, "Parse error: invalid JSON")
            else:
                response = handle_jsonrpc_request(parsed)
        if response is None:
            continue
        encoded = json.dumps(response, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        buffer = getattr(out_stream, "buffer", None)
        if buffer is not None:
            buffer.write((encoded + "\n").encode("utf-8"))
            buffer.flush()
        else:
            out_stream.write(encoded + "\n")
            out_stream.flush()
    return 0
if __name__ == "__main__":
    raise SystemExit(serve_stdio())
