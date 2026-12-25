#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified wish-to-video CLI routing through open-koma v3 by default (`--legacy` opt-in).

Examples:
    python -X utf8 -B scripts/wish.py --wish "Create a 20s cel-shaded rain night mystery short" --backend wan22_apache --apache-only --dry-run --json
    python -X utf8 -B scripts/wish.py --legacy --wish "Create a 20s cel-shaded rain mystery short" --dry-run --json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[1]
if str(STUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(STUDIO_ROOT))

# Re-export legacy helper symbols for existing tooling imports without altering v3 default routing.
from koma_h3.cli import (  # noqa: E402
    _default_out_dir,
    _summarize,
    build_arg_parser,
    main as _legacy_main,
)

_SUBCOMMANDS = frozenset({"doctor", "run", "mcp"})
_LEGACY_BACKEND_TO_V3 = {
    "wan22_apache": "wan22_ti2v_5b",
    "longlive_v2_apache": "wan22_ti2v_5b",
    "minimax_h3": "minimax_h3_a3",
    "pi_h3_dwd": "minimax_h3_a3",
    "h3_prefix_stream": "minimax_h3_prefix_stream",
    "code_render_spec": "hyperframes_html",
}


def _build_v3_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="wish.py",
        description="open-koma unified wish CLI (v3 default; pass --legacy for v1/v2 director CLI).",
    )
    ap.add_argument("--wish", required=True, help="Natural-language creative wish.")
    ap.add_argument("--backend", default="auto", help="Preferred backend id (e.g. auto, wan22_apache, wan22_ti2v_5b).")
    ap.add_argument("--apache-only", action="store_true", help="Restrict video backends strictly to Apache-2.0/MIT permissive weights.")
    ap.add_argument("--profile", default="local-8gb", help="v3 hardware runtime profile.")
    ap.add_argument("--region", default="", help="ISO region code (e.g. DE, EU, US, UK, KR, CN).")
    ap.add_argument("--style", default="auto", help="Style preset ID or 'auto'.")
    ap.add_argument("--draft", action="store_true", help="Stop after Stage 1 draft checkpoint.")
    ap.add_argument("--hero", action="store_true", help="Explicitly execute Stage 2 hero (default runs draft -> hero).")
    ap.add_argument("--pause-after-draft", action="store_true", help="Pause after Stage 1 draft.")
    ap.add_argument("--dry-run", action="store_true", help="Deterministic offline CPU plan/compile (zero GPU).")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for v3 JSON artifacts.")
    ap.add_argument("--render-code-pixels", action="store_true", help="Rasterize Tier-1 HyperFrames frames.")
    ap.add_argument("--legacy", action="store_true", help="Opt in to legacy koma_h3.cli director pipeline.")
    ap.add_argument("--json", action="store_true", help="Emit strict RFC-8259 JSON summary to stdout.")
    return ap


def _validate_requested_backend(backend: str, *, apache_only: bool, region: str) -> str:
    raw = str(backend or "auto").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    from koma_h3.v3.ir.capabilities import assert_backend_allowed

    mapped = _LEGACY_BACKEND_TO_V3.get(raw, raw)
    policy = "apache_only" if apache_only else "regional_community_opt_in"
    assert_backend_allowed(mapped, policy, region)
    if apache_only and not (mapped.startswith("wan22") or mapped in ("hyperframes_html", "svg_canvas_2d", "liveportrait_silent")):
        raise PermissionError(f"Backend {backend!r} ({mapped!r}) blocked under --apache-only")
    return mapped


def _make_backend_override_brain(resolved_backend: str) -> Any:
    """Wrap QDCreativeBrain so matching-tier shots honor the CLI-requested backend_id."""
    from dataclasses import replace
    from koma_h3.v3.brain import QDCreativeBrain, lint_shot_graph_playability
    from koma_h3.v3.ir.capabilities import ENGINE_CAPABILITY_REGISTRY

    target_tier = str(ENGINE_CAPABILITY_REGISTRY[resolved_backend]["engine_tier"])
    base = QDCreativeBrain(llm_writer=None)

    class _BackendOverrideBrain:
        def plan(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            planned = base.plan(*args, **kwargs)
            graph = planned.graph
            new_shots = tuple(
                replace(s, backend_id=resolved_backend) if s.engine_tier == target_tier else s
                for s in graph.shots
            )
            patched_graph = replace(graph, shots=new_shots)
            report = lint_shot_graph_playability(patched_graph)
            return {"graph": patched_graph, "playability_report": report}

    return _BackendOverrideBrain()


def _run_v3(raw_argv: Sequence[str]) -> int:
    from koma_h3.v3.funnel import ModeAFunnelRunner, rehearse_shot_graph_pacing

    args = _build_v3_parser().parse_args(list(raw_argv))
    try:
        resolved_backend = _validate_requested_backend(args.backend, apache_only=bool(args.apache_only), region=args.region)
    except (PermissionError, ValueError) as exc:
        err = {"execution_path": "v3", "verified_pass": False, "error": str(exc)}
        print(json.dumps(err, ensure_ascii=False, allow_nan=False) if args.json else f"[wish-v3] ERROR: {exc}", file=sys.stderr)
        return 1

    brain_factory = (lambda: _make_backend_override_brain(resolved_backend)) if resolved_backend != "auto" else None
    runner = ModeAFunnelRunner(brain_factory=brain_factory)
    pause = bool(args.pause_after_draft or (args.draft and not args.hero))
    res = runner.run(
        str(args.wish).strip(),
        out_dir=args.out_dir,
        profile=args.profile,
        apache_only=bool(args.apache_only),
        region=args.region,
        style=args.style,
        pause_after_draft=pause,
        dry_run=bool(args.dry_run or not args.render_code_pixels),
        seed=int(args.seed),
        render_code_pixels=bool(args.render_code_pixels),
    )
    graph = res["graph"]
    pacing = rehearse_shot_graph_pacing(graph)
    backends_used = sorted({str(s.get("backend_id") or "") for s in graph.get("shots", ()) if s.get("backend_id")})
    status = str(res.get("status") or "")
    verified_pass = status in ("completed_draft_and_hero", "paused_after_draft")
    payload: dict[str, Any] = {
        "schema_version": "3.0",
        "execution_path": "v3",
        "pipeline": "v3",
        "mode": res.get("mode", "mode_a"),
        "status": status,
        "verified_pass": verified_pass,
        "dry_run": bool(res.get("dry_run", True)),
        "external_daemons_called": 0,
        "profile": res.get("profile"),
        "apache_only": bool(args.apache_only),
        "region": res.get("runtime_profile", {}).get("region", ""),
        "backend_requested": str(args.backend),
        "backend_resolved": resolved_backend,
        "backends_used": backends_used,
        "graph_id": graph.get("graph_id", ""),
        "contract_hash": graph.get("contract_hash", ""),
        "shot_count": len(graph.get("shots", ())),
        "playability_passed": bool(res.get("playability_passed", False)),
        "design_preflight_passed": (res.get("design_preflight") or {}).get("passed") is True,
        "pacing_rehearsal": {
            "passed": bool(pacing.get("passed", False)),
            "cost_usd": pacing.get("cost_usd", 0.0),
            "total_duration_s": pacing.get("total_duration_s", 0.0),
            "duration_cv": pacing.get("duration_cv", 0.0),
        },
        "graph": graph,
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"[wish-v3] status={status} profile={payload['profile']} shots={payload['shot_count']} "
            f"backends={backends_used} contract_hash={str(payload['contract_hash'])[:12]}"
        )
    return 0 if verified_pass else 1


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] in _SUBCOMMANDS:
        return _legacy_main(raw_argv)
    if "--legacy" in raw_argv:
        stripped = [tok for tok in raw_argv if tok != "--legacy"]
        return _legacy_main(stripped)
    return _run_v3(raw_argv)


__all__ = [
    "STUDIO_ROOT",
    "_default_out_dir",
    "_summarize",
    "build_arg_parser",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
