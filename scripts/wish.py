"""Minimal user-facing CLI (`open-koma` / `koma-wish`) for open-koma Wish-Brain & Anytime Director.

Example:
    python -X utf8 -B scripts/wish.py --wish "做一个像世界渲染大赛一样有创新性、零AI味的40秒爆款短片" --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

from koma_h3.harness.anytime_director import AnytimeDirector
from koma_h3.harness.flywheel_exporter import export_flywheel_record


def _default_out_dir(wish: str) -> Path:
    slug = hashlib.sha256(wish.encode("utf-8")).hexdigest()[:10]
    return STUDIO_ROOT / "work" / "wish_runs" / f"wish_{slug}"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="KOMA-H3 v3 Wish-Brain & Anytime Director CLI")
    ap.add_argument("--wish", required=True, help="Natural-language creative wish.")
    ap.add_argument("--style", default="auto", help="Style override or 'auto'.")
    ap.add_argument("--aspect", default="auto", help="Aspect ratio (16:9, 9:16, 21:9, 1:1) or 'auto'.")
    ap.add_argument("--duration", default="auto", help="Duration in seconds or 'auto'.")
    ap.add_argument("--quality", default="auto", help="Quality tier (draft, balanced, hero) or 'auto'.")
    ap.add_argument("--voice", default="auto", help="Voice mode (h3_native, expressive_tts, cosyvoice3, indextts2, seedvc) or 'auto'.")
    ap.add_argument("--platform", default="auto", help="Target platform (bilibili, douyin, xiaohongshu, contest) or 'auto'.")
    ap.add_argument("--cast", default="auto", help="Comma-separated cast IDs or 'auto'.")
    ap.add_argument("--resolution", default="auto", choices=("auto", "480p", "720p", "768p", "1080p", "4k"), help="Target output resolution tier.")
    ap.add_argument("--upscaler", default="auto", choices=("auto", "seedvr2", "real_cugan"), help="4K/HD upscaler selection.")
    ap.add_argument("--blocks", type=int, default=None, help="Optional explicit narrative block count override (1-6).")
    ap.add_argument("--steps", type=int, default=None, choices=(4, 8, 12), help="Sampling step count (4=turbo4, 8=turbo8, 12=base).")
    ap.add_argument(
        "--backend",
        default="auto",
        choices=(
            "auto",
            "minimax_h3",
            "pi_h3_dwd",
            "h3_prefix_stream",
            "wan22_apache",
            "longlive_v2_apache",
            "code_render_spec",
        ),
        help="Video backend selection.",
    )
    ap.add_argument("--apache-only", action="store_true", help="Restrict video backend selection to Apache-2.0 weights only.")
    ap.add_argument("--frame0-guide", default="on", choices=("on", "off"), help="Enable Frame-0 AddGuide lighting lock.")
    ap.add_argument("--dry-run", action="store_true", help="Run deterministic offline CPU simulation (zero GPU).")
    ap.add_argument("--autonomous", action="store_true", help="Enable autonomous repair loop without interactive pauses.")
    ap.add_argument(
        "--execution-mode",
        default="native",
        choices=("native", "external_legacy"),
        help="Execution mode: zero-daemon native in-process (default) or opt-in external_legacy bridge.",
    )
    ap.add_argument("--native-llm-gguf", type=Path, default=None, help="Optional local .gguf path for in-process Stage-0 creative writing.")
    ap.add_argument("--creative-llm-url", default=None, help="Legacy opt-in OpenAI-compatible external creative LLM URL (requires --execution-mode external_legacy).")
    ap.add_argument("--creative-llm-model", default=None, help="Legacy opt-in external creative LLM model ID (requires --execution-mode external_legacy).")
    ap.add_argument("--offline-story", action="store_true", help="Force deterministic offline StoryRoom writer (zero network).")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic base seed.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for hero package JSONs.")
    ap.add_argument("--export-flywheel", type=Path, default=None, help="Optional JSONL path for verified contrastive export.")
    ap.add_argument("--json", action="store_true", help="Print compact strict JSON summary to stdout.")
    return ap


def _summarize(result: Any) -> dict[str, Any]:
    ir = result.director_ir
    win = result.divergent.winner
    repairs = sum(len(bt.repairs_applied) for bt in result.block_traces)
    native_plan = dict(getattr(result, "native_engine_plan", None) or {})
    return {
        "run_id": result.run_id,
        "dry_run": result.dry_run,
        "autonomous": result.autonomous,
        "verified_pass": result.verified_pass,
        "execution_mode": str(getattr(result, "execution_mode", "native_in_process")),
        "external_daemons_called": int(getattr(result, "external_daemons_called", 0)),
        "native_writer_kind": str(getattr(result, "native_writer_kind", "")),
        "render_status": str(native_plan.get("render_status") or "external_legacy_bridge"),
        "pixels_rendered": bool(native_plan.get("pixels_rendered", False)),
        "in_process_dit_available": bool(native_plan.get("in_process_dit_available", False)),
        "native_llm_load_error": str(native_plan.get("native_llm_load_error") or ""),
        "risk_segment_first_idx": native_plan.get("risk_segment_first_idx"),
        "packaging_audit_valid": bool((native_plan.get("packaging_audit") or {}).get("valid", True)),
        "title_zh": ir.title_zh,
        "treatment_id": win.treatment_id,
        "physical_concept": win.physical_concept,
        "rejected_concepts": len(result.divergent.rejected_runner_ups),
        "aspect": result.wish_spec.aspect,
        "resolution": [ir.width, ir.height],
        "target_resolution_tier": ir.resolution,
        "target_dimensions": [ir.target_width, ir.target_height],
        "upscaler": ir.upscaler,
        "steps": ir.steps,
        "backend": str(result.selected_backend.get("backend_id") or "minimax_h3"),
        "apache_only": bool(result.wish_spec.apache_only),
        "weight_license": str(result.selected_backend.get("weight_license") or ""),
        "frame_rule": str(result.selected_backend.get("frame_rule") or ""),
        "temporal_grid_rule": str(ir.temporal_grid_rule),
        "world_state_valid": bool(ir.world_state_valid),
        "master_clock": dict(ir.master_clock),
        "resolved_motion_terms": [dict(t) for t in result.wish_spec.resolved_motion_terms],
        "archetype": str((ir.story_script or {}).get("archetype") or win.archetype),
        "story_critic_passed": bool((ir.story_critic or {}).get("passed", True)),
        "rewrite_rounds": int((ir.story_critic or {}).get("rounds_executed", 0)),
        "planned_holds_count": len(ir.planned_holds),
        "color_script_palettes": [
            str((c.get("color_script") or {}).get("palette_name") or "")
            for c in ir.color_script
        ],
        "detected_language": str(result.wish_spec.detected_language),
        "fps": ir.fps,
        "block_count": len(ir.blocks),
        "block_frames": [b.frame_count for b in ir.blocks],
        "block_durations_s": [round(b.duration_s, 3) for b in ir.blocks],
        "sub_shot_counts": [len(b.sub_shots) for b in ir.blocks],
        "total_duration_s": round(ir.total_duration_s, 3),
        "anti_ai_valid": bool(ir.anti_ai_lint.get("valid", False)),
        "intent_flags": dict(result.wish_spec.intent_flags),
        "taste_rules_source": result.wish_spec.taste_rules_source,
        "surgical_repairs_applied": repairs,
        "acting_modes": [bt.final_route.get("mode") for bt in result.block_traces],
        "hero_package_path": result.hero_package_path,
        "sibling_backends": dict(result.sibling_backends),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.execution_mode == "native" and (args.creative_llm_url or args.creative_llm_model):
        print(
            "[wish] ERROR: --creative-llm-url and --creative-llm-model are forbidden in native mode. "
            "Use --native-llm-gguf for in-process weights or opt in via --execution-mode external_legacy.",
            file=sys.stderr,
        )
        return 2
    out_dir = args.out_dir if args.out_dir is not None else _default_out_dir(args.wish)
    director = AnytimeDirector(studio_root=STUDIO_ROOT)
    result = director.direct(
        args.wish,
        style=args.style,
        aspect=args.aspect,
        duration_s=args.duration,
        quality=args.quality,
        voice=args.voice,
        platform=args.platform,
        cast=args.cast,
        resolution=args.resolution,
        upscaler=args.upscaler,
        steps=args.steps,
        blocks=args.blocks,
        use_frame0_guide=(args.frame0_guide == "on"),
        backend=args.backend,
        apache_only=args.apache_only,
        dry_run=args.dry_run,
        autonomous=args.autonomous,
        execution_mode=args.execution_mode,
        native_llm_gguf=args.native_llm_gguf,
        external_llm_url=args.creative_llm_url,
        creative_llm_url=args.creative_llm_url,
        creative_llm_model=args.creative_llm_model,
        allow_external_daemon=(args.execution_mode == "external_legacy"),
        offline_story=bool(
            args.offline_story
            or args.execution_mode == "native"
            or (args.dry_run and not args.creative_llm_url)
        ),
        seed=args.seed,
        out_dir=out_dir,
    )

    if args.export_flywheel is not None:
        export_flywheel_record(
            args.export_flywheel,
            wish=result.wish_spec.raw_wish,
            winning_ir=result.director_ir.to_dict(),
            rejected_trace=result.rejected_trace,
            verified_pass=result.verified_pass,
        )

    summary = _summarize(result)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"[wish] run_id={summary['run_id']} pass={summary['verified_pass']} "
            f"dry_run={summary['dry_run']} title={summary['title_zh']}"
        )
        print(
            f"[wish] spec={summary['aspect']} base={summary['resolution'][0]}x{summary['resolution'][1]} "
            f"target={summary['target_resolution_tier']}({summary['target_dimensions'][0]}x{summary['target_dimensions'][1]}) "
            f"upscaler={summary['upscaler']} steps={summary['steps']} @{summary['fps']}fps "
            f"blocks={summary['block_count']} sub_shots={summary['sub_shot_counts']} "
            f"frames={summary['block_frames']} total={summary['total_duration_s']}s anti_ai_valid={summary['anti_ai_valid']}"
        )
        print(
            f"[wish] concept={summary['treatment_id']} ({summary['physical_concept']}) "
            f"rejected={summary['rejected_concepts']} repairs={summary['surgical_repairs_applied']} "
            f"rules={summary['taste_rules_source']}"
        )
        print(f"[wish] acting_modes={summary['acting_modes']}")
        print(f"[wish] hero_package={summary['hero_package_path']}")
    return 0 if result.verified_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
