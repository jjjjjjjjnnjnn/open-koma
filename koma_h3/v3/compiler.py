# SPDX-License-Identifier: Apache-2.0
"""v3 HybridShotGraphCompiler: single Strangler multi-engine compiler over `ShotGraphV3`.

Pure stdlib at module load (zero top-level heavy imports). Validates license/region
capabilities, orders shots via ViMax DAG sort, skips unchanged shots via PaperContract
`diff_shot_graphs`, dispatches across code-only / MIT silent / diffusion handlers,
computes J-cut/L-cut audio spans, and emits a strict RFC-8259 VAgentX process ledger.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import hashlib
import json
from typing import Any

from koma_h3.v3.design.asset_sheets import run_graph_design_preflight
from koma_h3.v3.engines.code_hyperframes import build_code_scene_manifest, render_code_scene_frames
from koma_h3.v3.engines.liveportrait_adapter import assert_no_insightface, build_liveportrait_silent_spec
from koma_h3.v3.ir.capabilities import assert_backend_allowed
from koma_h3.v3.ir.continuity_state import lint_keyframe_instant_prompt, lint_motion_process_prompt
from koma_h3.v3.ir.shot_graph_v3 import (
    ShotGraphV3,
    ShotNodeV3,
    diff_shot_graphs,
    lint_clean_visual_prompt,
    topological_render_order,
)

ShotHandler = Callable[[ShotNodeV3, ShotGraphV3, dict[str, Any]], dict[str, Any]]


def _sha256_canonical(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _compute_timeline_audio_spans(graph: ShotGraphV3) -> list[dict[str, Any]]:
    """Compute exact visual/audio spans honoring J-cut pre-laps and L-cut tails."""
    fps = float(graph.fps)
    cursor_ms = 0.0
    spans: list[dict[str, Any]] = []
    for shot in graph.shots:
        net_frames = shot.net_frame_count
        vis_dur_ms = (float(net_frames) / fps) * 1000.0
        vis_start_ms = cursor_ms
        vis_end_ms = cursor_ms + vis_dur_ms
        in_off = int(shot.audio_in_offset_ms)
        out_tail = int(shot.audio_out_tail_ms)
        aud_start_ms = max(0.0, vis_start_ms + float(in_off))
        aud_end_ms = max(aud_start_ms, vis_end_ms + float(out_tail))
        spans.append({
            "shot_id": shot.shot_id,
            "visual_start_ms": round(vis_start_ms, 2),
            "visual_end_ms": round(vis_end_ms, 2),
            "audio_in_offset_ms": in_off,
            "audio_out_tail_ms": out_tail,
            "audio_start_ms": round(aud_start_ms, 2),
            "audio_end_ms": round(aud_end_ms, 2),
            "j_cut_prelap": bool(in_off < 0),
            "l_cut_tail": bool(out_tail > 0),
            "has_dialogue": bool(shot.has_dialogue),
            "raw_frame_count": shot.frame_count,
            "trim_head_frames": shot.trim_head_frames,
            "trim_tail_frames": shot.trim_tail_frames,
            "net_frame_count": net_frames,
            "continuity_ambient_bed": shot.continuity_ambient_bed,
        })
        cursor_ms = vis_end_ms
    return spans


def _default_code_handler(shot: ShotNodeV3, graph: ShotGraphV3, ctx: dict[str, Any]) -> dict[str, Any]:
    tw, th = graph.target_canvas
    render_pixels = bool(ctx.get("render_code_pixels", False))
    scene_spec = dict(shot.code_scene_spec or {})
    if "scene_kind" not in scene_spec:
        scene_spec["scene_kind"] = "title_hook_card"
    if "title" not in scene_spec:
        scene_spec["title"] = shot.dialogue_text or graph.title
    manifest = build_code_scene_manifest(
        scene_spec,
        width=tw,
        height=th,
        frame_count=shot.frame_count,
        fps=graph.fps,
    )
    out: dict[str, Any] = {
        "status": "rendered" if render_pixels else "planned",
        "backend_id": shot.backend_id,
        "engine_tier": shot.engine_tier,
        "spdx": "Apache-2.0",
        "vram_est_mib": 0,
        "upscale_bypassed": True,
        "native_4k": bool(tw >= 3840 and th >= 2160),
        "frame_count": shot.frame_count,
        "manifest": manifest,
    }
    if render_pixels:
        frames, tel = render_code_scene_frames(
            scene_spec, width=tw, height=th, frame_count=shot.frame_count, fps=graph.fps,
        )
        out["telemetry"] = tel
        out["rendered_frame_count"] = len(frames)
    return out


def _default_liveportrait_handler(shot: ShotNodeV3, graph: ShotGraphV3, ctx: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(ctx.get("liveportrait_config") or {})
    assert_no_insightface(cfg)
    spec = build_liveportrait_silent_spec(
        shot.shot_id,
        shot.frame_count,
        fps=graph.fps,
        config=cfg,
    )
    return {
        "status": "planned",
        "backend_id": shot.backend_id,
        "engine_tier": shot.engine_tier,
        "spdx": "MIT",
        "vram_est_mib": 4096,
        "upscale_bypassed": False,
        "mute_native_audio": True,
        "requires_insightface": False,
        "frame_count": shot.frame_count,
        "spec": spec,
    }


def _default_diffusion_handler(shot: ShotNodeV3, graph: ShotGraphV3, ctx: dict[str, Any]) -> dict[str, Any]:
    cap = dict(ctx.get("capability") or {})
    if shot.backend_id.startswith("minimax_h3_"):
        h3_adapter = ctx.get("h3_adapter")
        if callable(h3_adapter):
            res = dict(h3_adapter(shot, graph))
            res.setdefault("upscale_bypassed", False)
            return res
        from koma_h3.v3.engines.h3_adapter import compile_h3_shot_request

        eff_policy = str(ctx.get("license_policy", graph.license_policy))
        eff_region = str(ctx.get("region", graph.region) or "")
        seed_kw = {"seed": shot.seed} if shot.seed is not None else {}
        res = dict(
            compile_h3_shot_request(
                shot,
                license_policy=eff_policy,
                region=eff_region,
                style_preset_id=graph.style_preset_id,
                asset_vault=graph.asset_vault,
                **seed_kw,
            )
        )
        res.setdefault("status", "planned")
        res.setdefault("backend_id", shot.backend_id)
        res.setdefault("engine_tier", shot.engine_tier)
        res.setdefault("frame_count", shot.frame_count)
        res.setdefault("upscale_bypassed", False)
        return res
    return {
        "status": "planned",
        "backend_id": shot.backend_id,
        "engine_tier": shot.engine_tier,
        "spdx": str(cap.get("spdx") or ""),
        "vram_est_mib": int(cap.get("vram_est_mib") or 0),
        "upscale_bypassed": False,
        "mute_native_audio": bool(not shot.has_dialogue and shot.backend_id != "minimax_h3_a3"),
        "frame_count": shot.frame_count,
        "clean_visual_prompt": shot.clean_visual_prompt,
    }


class HybridShotGraphCompiler:
    """Single Strangler compiler routing `ShotGraphV3` across code, silent-MIT & diffusion lanes."""

    def __init__(
        self,
        *,
        handlers: Mapping[str, ShotHandler] | None = None,
        h3_adapter: Callable[[ShotNodeV3, ShotGraphV3], dict[str, Any]] | None = None,
        liveportrait_config: Mapping[str, Any] | None = None,
    ) -> None:
        self._handlers: dict[str, ShotHandler] = {str(k): v for k, v in (handlers or {}).items()}
        self._h3_adapter = h3_adapter
        self._liveportrait_config = dict(liveportrait_config or {})
        assert_no_insightface(self._liveportrait_config)

    def _dispatch_shot(
        self,
        shot: ShotNodeV3,
        graph: ShotGraphV3,
        capability: dict[str, Any],
        *,
        render_code_pixels: bool,
        eff_policy: str,
        eff_region: str,
    ) -> tuple[str, dict[str, Any]]:
        ctx: dict[str, Any] = {
            "capability": capability,
            "h3_adapter": self._h3_adapter,
            "liveportrait_config": self._liveportrait_config,
            "render_code_pixels": render_code_pixels,
            "license_policy": eff_policy,
            "region": eff_region,
            "eff_policy": eff_policy,
            "eff_region": eff_region,
        }
        custom = self._handlers.get(shot.backend_id)
        if custom is not None:
            return f"handler:{shot.backend_id}", dict(custom(shot, graph, ctx))
        if shot.engine_tier == "tier_1_code_only" or shot.backend_id in ("hyperframes_html", "svg_canvas_2d"):
            return "builtin:code_hyperframes", _default_code_handler(shot, graph, ctx)
        if shot.backend_id == "liveportrait_silent":
            return "builtin:liveportrait_silent", _default_liveportrait_handler(shot, graph, ctx)
        return f"builtin:diffusion:{shot.backend_id}", _default_diffusion_handler(shot, graph, ctx)

    def compile(
        self,
        graph: ShotGraphV3,
        *,
        prev_graph: ShotGraphV3 | None = None,
        cached_results: Mapping[str, Mapping[str, Any]] | None = None,
        apache_only: bool = False,
        region: str = "",
        render_code_pixels: bool = False,
        enforce_design_preflight: bool = True,
        design_preflight_kwargs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compile a `ShotGraphV3` into a strict RFC-8259 VAgentX process ledger."""
        eff_policy = "apache_only" if apache_only else graph.license_policy
        eff_region = str(region or graph.region or "").strip()
        design_preflight = run_graph_design_preflight(graph, **dict(design_preflight_kwargs or {}))
        if enforce_design_preflight and not design_preflight["passed"]:
            raise ValueError(f"Design preflight failed: {design_preflight['defects']}")
        render_order = topological_render_order(graph)
        diff = diff_shot_graphs(prev_graph, graph)
        unchanged_set = set(diff["unchanged"])
        shot_by_id = {s.shot_id: s for s in graph.shots}
        prior_cache = dict(cached_results or {})

        tool_calls: list[dict[str, Any]] = []
        prompt_lint: dict[str, list[str]] = {}
        cached_shots: list[str] = []
        rendered_shots: list[str] = []
        upscale_bypassed_shots: list[str] = []
        shot_results: dict[str, dict[str, Any]] = {}
        shot_seeds: dict[str, int | None] = {s.shot_id: s.seed for s in graph.shots}

        for sid in render_order:
            shot = shot_by_id[sid]
            cap = assert_backend_allowed(shot.backend_id, eff_policy, eff_region)
            lint_issues = list(lint_clean_visual_prompt(shot.clean_visual_prompt))
            if shot.keyframe_instant_prompt:
                lint_issues.extend(lint_keyframe_instant_prompt(shot.keyframe_instant_prompt))
            if shot.motion_process_prompt:
                lint_issues.extend(lint_motion_process_prompt(shot.motion_process_prompt))
            prompt_lint[sid] = lint_issues
            if lint_issues:
                raise ValueError(f"Prompt lint failed for shot {sid!r}: {lint_issues}")

            if sid in unchanged_set:
                cached_shots.append(sid)
                cached_entry = dict(prior_cache.get(sid) or {"status": "cached", "backend_id": shot.backend_id})
                cached_entry["cache_hit"] = True
                cached_entry["content_hash"] = shot.content_hash
                if bool(cached_entry.get("upscale_bypassed", shot.engine_tier == "tier_1_code_only" and bool(cap.get("supports_native_4k")))):
                    upscale_bypassed_shots.append(sid)
                shot_results[sid] = cached_entry
                tool_calls.append({
                    "shot_id": sid,
                    "tool": "paper_contract_cache",
                    "backend_id": shot.backend_id,
                    "cache_hit": True,
                    "content_hash": shot.content_hash,
                })
                continue

            tool_name, result = self._dispatch_shot(shot, graph, cap, render_code_pixels=render_code_pixels, eff_policy=eff_policy, eff_region=eff_region)
            result["cache_hit"] = False
            result["content_hash"] = shot.content_hash
            result.setdefault("backend_id", shot.backend_id)
            bypass = bool(result.get("upscale_bypassed", shot.engine_tier == "tier_1_code_only" and bool(cap.get("supports_native_4k"))))
            result["upscale_bypassed"] = bypass
            if bypass:
                upscale_bypassed_shots.append(sid)
            rendered_shots.append(sid)
            shot_results[sid] = result
            tool_calls.append({
                "shot_id": sid,
                "tool": tool_name,
                "backend_id": shot.backend_id,
                "cache_hit": False,
                "content_hash": shot.content_hash,
                "upscale_bypassed": bypass,
            })

        audio_spans = _compute_timeline_audio_spans(graph)
        plan_hash = _sha256_canonical({
            "contract_hash": graph.contract_hash,
            "license_policy": eff_policy,
            "region": eff_region,
            "render_order": render_order,
        })
        ledger: dict[str, Any] = {
            "schema_version": "3.0",
            "graph_id": graph.graph_id,
            "title": graph.title,
            "style_preset_id": graph.style_preset_id,
            "license_policy": eff_policy,
            "region": eff_region,
            "target_canvas": list(graph.target_canvas),
            "fps": float(graph.fps),
            "plan_hash": plan_hash,
            "contract_hash": graph.contract_hash,
            "render_order": render_order,
            "diff": diff,
            "prompt_lint": prompt_lint,
            "tool_calls": tool_calls,
            "cached_shots": cached_shots,
            "rendered_shots": rendered_shots,
            "upscale_bypassed_shots": upscale_bypassed_shots,
            "shot_seeds": shot_seeds,
            "audio_spans": audio_spans,
            "design_preflight": design_preflight,
            "shot_results": shot_results,
        }
        json.dumps(ledger, ensure_ascii=False, allow_nan=False)
        return ledger


__all__ = ["HybridShotGraphCompiler", "ShotHandler"]
