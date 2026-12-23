"""User-facing CLI (`open-koma` / `koma-wish`) for open-koma Wish-Brain, Anytime Director, and Doctor.

Examples:
    open-koma --version
    open-koma doctor --json
    open-koma --wish "Create a 40s cel-shaded rain station mystery short" --dry-run --json
    python -m koma_h3.cli doctor --json
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

from koma_h3 import __version__

_PACKAGE_ROOT = Path(__file__).resolve().parent


def _resolve_studio_root() -> Path:
    repo_candidate = _PACKAGE_ROOT.parent
    if (repo_candidate / "config" / "taste_cliche_rules.json").is_file():
        return repo_candidate
    return Path.cwd()


STUDIO_ROOT = _resolve_studio_root()

DOCTOR_OPTIONAL_DEPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("numpy", ("numpy",)),
    ("scipy", ("scipy",)),
    ("cv2", ("opencv-python-headless", "opencv-python", "opencv-contrib-python")),
    ("PIL", ("Pillow",)),
    ("torch", ("torch",)),
    ("diffusers", ("diffusers",)),
    ("voxcpm", ("voxcpm",)),
    ("qwen_tts", ("qwen-tts",)),
    ("spandrel", ("spandrel",)),
    ("onnxruntime", ("onnxruntime", "onnxruntime-gpu")),
)

DOCTOR_LOCAL_MODEL_TARGETS: tuple[str, ...] = (
    "Wan2.2-TI2V-5B",
    "VoxCPM2",
    "Qwen3-TTS",
    "Qwen3.5",
)


def _default_out_dir(wish: str) -> Path:
    slug = hashlib.sha256(wish.encode("utf-8")).hexdigest()[:10]
    return Path.cwd() / "work" / "wish_runs" / f"wish_{slug}"


def _mask_home(value: str) -> str:
    if not value:
        return value
    try:
        home_str = str(Path.home())
    except Exception:
        return value
    if not home_str:
        return value
    masked = value.replace(home_str, "<USER_HOME>")
    home_posix = home_str.replace("\\", "/")
    if home_posix != home_str:
        masked = masked.replace(home_posix, "<USER_HOME>")
    return masked


def _dist_version(dist_names: Sequence[str]) -> str | None:
    for dist_name in dist_names:
        try:
            return importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


def _check_optional_dependencies() -> dict[str, dict[str, Any]]:
    deps: dict[str, dict[str, Any]] = {}
    for module_name, dist_names in DOCTOR_OPTIONAL_DEPS:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ValueError):
            spec = None
        installed = spec is not None
        deps[module_name] = {
            "installed": installed,
            "version": _dist_version(dist_names) if installed else None,
        }
    return deps


def _check_ffmpeg() -> dict[str, Any]:
    exe: Path | None = None
    try:
        from koma_h3.runtime.native_executors import resolve_ffmpeg_executable

        exe = resolve_ffmpeg_executable()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            candidate = Path(found)
            if candidate.is_file():
                exe = candidate
    return {
        "available": exe is not None,
        "executable": _mask_home(str(exe)) if exe is not None else None,
    }


def _check_gpu() -> dict[str, Any]:
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    cuda_disabled = cuda_env is not None and cuda_env.strip() in ("-1", "")
    nvidia_smi = shutil.which("nvidia-smi")
    info: dict[str, Any] = {
        "torch_cuda_called": False,
        "cuda_visible_devices": cuda_env,
        "cuda_visible_devices_disabled": cuda_disabled,
        "nvidia_smi_found": nvidia_smi is not None,
        "gpu_detected": False,
        "gpus": [],
        "note": "",
    }
    if not nvidia_smi:
        info["note"] = "nvidia-smi not found on PATH; GPU probe skipped (zero torch.cuda call)."
        return info
    try:
        proc = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=5,
            check=False,
        )
    except Exception as exc:
        info["note"] = f"nvidia-smi probe failed: {type(exc).__name__}"
        return info
    if proc.returncode != 0:
        info["note"] = f"nvidia-smi exited with code {proc.returncode}"
        return info

    gpus: list[dict[str, Any]] = []
    for raw_line in (proc.stdout or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            total_mib: float | None = float(parts[1])
            free_mib: float | None = float(parts[2])
        except ValueError:
            total_mib = None
            free_mib = None
        gpus.append(
            {
                "name": parts[0],
                "memory_total_mib": total_mib,
                "memory_free_mib": free_mib,
                "driver_version": parts[3],
            }
        )
    info["gpus"] = gpus
    info["gpu_detected"] = bool(gpus)
    if cuda_disabled:
        info["note"] = "Hardware GPU reported by nvidia-smi, but CUDA_VISIBLE_DEVICES disables CUDA for this process."
    elif gpus:
        info["note"] = "Detected via nvidia-smi without importing torch or calling torch.cuda."
    else:
        info["note"] = "nvidia-smi returned no GPU rows."
    return info


def _hf_cache_candidate_dirs() -> list[Path]:
    candidates: list[Path] = []
    seen: set[str] = set()
    hub_env = os.environ.get("HF_HUB_CACHE", "").strip()
    if hub_env:
        candidates.append(Path(hub_env))
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidates.append(Path(hf_home) / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    existing: list[Path] = []
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        if cand.is_dir():
            existing.append(cand)
    return existing


def _has_complete_snapshot(model_dir: Path) -> bool:
    snapshots_dir = model_dir / "snapshots"
    if snapshots_dir.is_dir():
        for snap in snapshots_dir.iterdir():
            if snap.name.endswith(".incomplete"):
                continue
            if snap.is_dir():
                for child in snap.rglob("*"):
                    if child.is_file() and not child.name.endswith(".incomplete"):
                        return True
        return False
    for child in model_dir.iterdir():
        if child.is_file() and not child.name.endswith(".incomplete"):
            return True
    return False


def _scan_local_models() -> dict[str, Any]:
    cache_dirs = _hf_cache_candidate_dirs()
    entries_by_dir: list[tuple[Path, list[Path]]] = []
    for cdir in cache_dirs:
        try:
            subdirs = sorted((p for p in cdir.iterdir() if p.is_dir()), key=lambda p: p.name)
        except OSError:
            subdirs = []
        entries_by_dir.append((cdir, subdirs))

    targets: dict[str, dict[str, Any]] = {}
    for target in DOCTOR_LOCAL_MODEL_TARGETS:
        needle = target.lower()
        matched_names: list[str] = []
        has_complete = False
        for _, subdirs in entries_by_dir:
            for sd in subdirs:
                if needle in sd.name.lower():
                    matched_names.append(sd.name)
                    if _has_complete_snapshot(sd):
                        has_complete = True
        targets[target] = {
            "found": bool(matched_names),
            "has_complete_snapshot": has_complete,
            "matched_entries": sorted(set(matched_names)),
        }

    return {
        "offline_only": True,
        "cache_dirs_scanned": [_mask_home(str(p)) for p in cache_dirs],
        "targets": targets,
    }


def collect_doctor_report() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "command": "doctor",
        "open_koma_version": __version__,
        "python": {
            "version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "implementation": platform.python_implementation(),
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "optional_dependencies": _check_optional_dependencies(),
        "ffmpeg": _check_ffmpeg(),
        "gpu": _check_gpu(),
        "local_models": _scan_local_models(),
        "torch_loaded": "torch" in sys.modules,
    }


def build_doctor_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="open-koma doctor",
        description="Inspect Python, optional dependencies, ffmpeg, GPU note, and offline HF model caches.",
    )
    ap.add_argument("--json", action="store_true", help="Print strict RFC-8259 JSON report to stdout.")
    return ap


def _run_doctor(argv: list[str]) -> int:
    args = build_doctor_arg_parser().parse_args(argv)
    report = collect_doctor_report()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print(
            f"[doctor] open-koma={report['open_koma_version']} "
            f"python={report['python']['version']} "
            f"os={report['platform']['system']} {report['platform']['machine']}"
        )
        installed = [
            f"{name}={meta['version'] or 'ok'}"
            for name, meta in report["optional_dependencies"].items()
            if meta["installed"]
        ]
        missing = [
            name
            for name, meta in report["optional_dependencies"].items()
            if not meta["installed"]
        ]
        print(f"[doctor] deps_installed={installed}")
        print(f"[doctor] deps_missing={missing}")
        ff = report["ffmpeg"]
        print(f"[doctor] ffmpeg_available={ff['available']} path={ff['executable']}")
        gpu = report["gpu"]
        gpu_names = [g["name"] for g in gpu["gpus"]]
        print(
            f"[doctor] nvidia_smi={gpu['nvidia_smi_found']} gpus={gpu_names} "
            f"cuda_disabled={gpu['cuda_visible_devices_disabled']} "
            f"torch_loaded={report['torch_loaded']}"
        )
        model_flags = {
            name: ("ready" if meta["has_complete_snapshot"] else ("partial" if meta["found"] else "missing"))
            for name, meta in report["local_models"]["targets"].items()
        }
        print(f"[doctor] local_models={model_flags}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="KOMA-H3 v3 Wish-Brain & Anytime Director CLI",
        epilog="Subcommands: `open-koma doctor [--json]` checks local runtime readiness offline.",
    )
    ap.add_argument("--version", action="version", version=f"open-koma {__version__}")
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


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "doctor":
        return _run_doctor(raw_argv[1:])

    args = build_arg_parser().parse_args(raw_argv)
    if args.execution_mode == "native" and (args.creative_llm_url or args.creative_llm_model):
        print(
            "[wish] ERROR: --creative-llm-url and --creative-llm-model are forbidden in native mode. "
            "Use --native-llm-gguf for in-process weights or opt in via --execution-mode external_legacy.",
            file=sys.stderr,
        )
        return 2
    out_dir = args.out_dir if args.out_dir is not None else _default_out_dir(args.wish)
    from koma_h3.harness.anytime_director import AnytimeDirector

    director = AnytimeDirector(studio_root=_resolve_studio_root())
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
        from koma_h3.harness.flywheel_exporter import export_flywheel_record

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


__all__ = [
    "DOCTOR_LOCAL_MODEL_TARGETS",
    "DOCTOR_OPTIONAL_DEPS",
    "STUDIO_ROOT",
    "_default_out_dir",
    "_summarize",
    "build_arg_parser",
    "build_doctor_arg_parser",
    "collect_doctor_report",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
