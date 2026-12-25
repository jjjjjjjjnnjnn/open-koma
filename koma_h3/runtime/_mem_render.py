"""Wish block workflow compilation helper for `memory_orchestrator` (zero torch)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_wish_block(
    block_spec: dict[str, Any],
    *,
    manifest_path: str | Path = "config/h3_model_manifest.json",
    out_dir: str | Path = "work/wish_render",
    steps: int | None = None,
    seed: int | None = None,
    use_frame0_guide: bool = False,
    resolution: str | None = None,
    comfy_url: str = "http://127.0.0.1:8188",
    comfy_dir: str | Path | None = None,
    dry_run: bool = False,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Reusable live/dry-run block renderer matching `anytime_director.py` 1:1.

    Returns a structured dict with `status` (`"success"|"dry_run"|"runtime_unavailable"|"error"`),
    `mp4_path`, `output_mp4`, `video_path`, `wav_path`, `strip_png_path`, `metrics`, and `error`.
    Zero top-level torch import; never fabricates fake video when ComfyUI is absent.
    """
    _ = timeout_s
    repo_root = Path(__file__).resolve().parents[2]
    mpath = Path(manifest_path)
    if not mpath.is_absolute():
        mpath = repo_root / mpath
    odir = Path(out_dir)
    if not odir.is_absolute():
        odir = repo_root / odir

    from koma_h3.runtime.h3 import (
        align_h3_canvas,
        align_h3_frames,
        build_ref2va_with_frame0_guide_workflow,
        build_ref2va_workflow,
        validate_workflow_json,
    )
    from koma_h3.satsuei.canonical_upscale import resolve_target_resolution

    if resolution and str(resolution).lower() in ("480p", "720p", "768p"):
        rw, rh = resolve_target_resolution(str(resolution))
        width, height = align_h3_canvas(rw, rh)
    else:
        width, height = align_h3_canvas(int(block_spec.get("width", 832)), int(block_spec.get("height", 480)))
    frames = align_h3_frames(int(block_spec.get("frames", block_spec.get("frame_count", 124))))
    eff_steps = int(block_spec.get("steps", 8) if steps is None else steps)
    eff_seed = int(block_spec.get("seed", 20261220) if seed is None else seed)
    prompt = str(block_spec.get("h3_prompt") or block_spec.get("prompt") or "")
    ref_images = list(block_spec.get("ref_images") or [])
    ref_audios = list(block_spec.get("ref_audios") or [])
    frame0_image = block_spec.get("frame0_image")
    if use_frame0_guide and not frame0_image:
        raise ValueError(
            "use_frame0_guide=True requires an explicit frame0_image path; demo asset fallback is disabled."
        )
    cfg = float(block_spec.get("cfg", 1.0))

    if not mpath.is_file():
        return {
            "status": "runtime_unavailable",
            "error": f"manifest_not_found:{mpath.name}",
            "mp4_path": None,
            "output_mp4": None,
            "video_path": None,
            "wav_path": None,
            "metrics": {},
        }
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if frame0_image:
        wf = build_ref2va_with_frame0_guide_workflow(
            manifest,
            prompt,
            frame0_image=str(frame0_image),
            width=width,
            height=height,
            length=frames,
            steps=eff_steps,
            seed=eff_seed,
            cfg=cfg,
            ref_images=ref_images,
            ref_audios=ref_audios,
            filename_prefix=str(block_spec.get("filename_prefix") or "koma_h3_wish/block"),
        )
    else:
        wf = build_ref2va_workflow(
            manifest,
            prompt,
            width=width,
            height=height,
            length=frames,
            steps=eff_steps,
            seed=eff_seed,
            cfg=cfg,
            ref_images=ref_images,
            ref_audios=ref_audios,
            use_turbo=(eff_steps < 12),
            filename_prefix=str(block_spec.get("filename_prefix") or "koma_h3_wish/block"),
        )
    errs = validate_workflow_json(wf)
    if errs:
        return {
            "status": "error",
            "error": f"invalid_workflow:{errs}",
            "mp4_path": None,
            "output_mp4": None,
            "video_path": None,
            "wav_path": None,
            "metrics": {},
        }
    if dry_run:
        return {
            "status": "dry_run",
            "error": "",
            "workflow_node_count": len(wf),
            "canvas": {"width": width, "height": height},
            "frames": frames,
            "steps": eff_steps,
            "mp4_path": None,
            "output_mp4": None,
            "video_path": None,
            "wav_path": None,
            "metrics": {},
        }

    cdir = Path(comfy_dir).resolve() if comfy_dir else (repo_root.parent / "ComfyUI_windows_portable").resolve()
    py_exe = cdir / "python_embeded" / "python.exe"
    main_py = cdir / "ComfyUI" / "main.py"
    if not (py_exe.is_file() and main_py.is_file()):
        return {
            "status": "runtime_unavailable",
            "error": "comfyui_portable_not_found",
            "comfy_dir": str(cdir.name),
            "mp4_path": None,
            "output_mp4": None,
            "video_path": None,
            "wav_path": None,
            "metrics": {},
        }

    odir.mkdir(parents=True, exist_ok=True)
    prompt_file = odir / "block_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8", newline="\n")
    wf_path = odir / "workflow_api.json"
    wf_path.write_text(
        json.dumps(wf, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "status": "blocked_dependency",
        "error": (
            "legacy_comfy_script_runner_removed: wheel-excluded runner script is no longer invoked; "
            "submit workflow_api.json via a live ComfyUI API client or run NativeFilmEngine in-process."
        ),
        "workflow_path": str(wf_path),
        "prompt_path": str(prompt_file),
        "comfy_url": str(comfy_url),
        "mp4_path": None,
        "output_mp4": None,
        "video_path": None,
        "wav_path": None,
        "metrics": {},
    }


__all__ = ["render_wish_block"]
