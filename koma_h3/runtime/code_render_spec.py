"""Pure-stdlib programmatic animation spec compiler (`code_render_isolated`).

Zero top-level torch import. Zero NumPy import. Compiles closed-form `f(t)`
spring/easing tracks with beat-grid synchronization (`frames_per_beat = fps * 60 / bpm`)
and an `N-1` seamless loop guard. Strictly isolated from `raster_only` anime masters.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

CODE_RENDER_DOMAIN = "code_render_isolated"
SUPPORTED_EASINGS: tuple[str, ...] = (
    "linear",
    "ease_in_cubic",
    "ease_out_cubic",
    "ease_in_out_cubic",
    "spring_damped",
)


def compute_frames_per_beat(fps: int | float, bpm: float) -> float:
    """Return exact frames per musical beat (`fps * 60 / bpm`)."""
    f = float(fps)
    b = float(bpm)
    if not (math.isfinite(f) and f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if not (math.isfinite(b) and b > 0.0):
        raise ValueError(f"bpm must be finite and > 0, got {bpm!r}")
    return (f * 60.0) / b


def damped_spring_response(
    t_s: float,
    *,
    omega_rad_s: float = 12.0,
    damping_ratio: float = 0.72,
) -> float:
    """Closed-form step response f(t) of a second-order harmonic oscillator."""
    t = max(0.0, float(t_s))
    w = float(omega_rad_s)
    zeta = float(damping_ratio)
    if not (math.isfinite(t) and math.isfinite(w) and math.isfinite(zeta)):
        raise ValueError("Spring parameters must be finite")
    if w <= 0.0:
        raise ValueError(f"omega_rad_s must be > 0, got {w}")
    if zeta <= 0.0:
        raise ValueError(f"damping_ratio must be > 0, got {zeta}")

    if abs(zeta - 1.0) < 1e-6:
        # Critically damped: 1 - e^(-wt) * (1 + wt)
        return 1.0 - math.exp(-w * t) * (1.0 + w * t)
    if zeta < 1.0:
        # Underdamped
        wd = w * math.sqrt(1.0 - zeta * zeta)
        env = math.exp(-zeta * w * t)
        return 1.0 - env * (math.cos(wd * t) + (zeta / math.sqrt(1.0 - zeta * zeta)) * math.sin(wd * t))
    # Overdamped
    sq = math.sqrt(zeta * zeta - 1.0)
    r1 = -w * (zeta - sq)
    r2 = -w * (zeta + sq)
    c1 = r2 / (r2 - r1)
    c2 = -r1 / (r2 - r1)
    return 1.0 - (c1 * math.exp(r1 * t) + c2 * math.exp(r2 * t))


def evaluate_easing(
    t_norm: float,
    easing: str = "ease_out_cubic",
    *,
    damping_ratio: float = 0.72,
    omega_rad_s: float = 12.0,
) -> float:
    """Evaluate closed-form easing function on normalized time `t_norm in [0, 1]`."""
    t = max(0.0, min(1.0, float(t_norm)))
    mode = str(easing or "ease_out_cubic").strip().lower()
    if mode not in SUPPORTED_EASINGS:
        raise ValueError(f"Unsupported easing {easing!r}; expected one of {SUPPORTED_EASINGS}")
    if mode == "linear":
        return t
    if mode == "ease_in_cubic":
        return t * t * t
    if mode == "ease_out_cubic":
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if mode == "ease_in_out_cubic":
        if t < 0.5:
            return 4.0 * t * t * t
        inv = -2.0 * t + 2.0
        return 1.0 - (inv * inv * inv) / 2.0
    return damped_spring_response(t, omega_rad_s=omega_rad_s, damping_ratio=damping_ratio)


def compile_code_render_spec(
    *,
    title: str = "code_motion_clip",
    duration_s: float = 4.0,
    fps: int = 24,
    bpm: float = 120.0,
    width: int = 1280,
    height: int = 720,
    seamless_loop: bool = True,
    damping_ratio: float = 0.72,
    omega_rad_s: float = 12.0,
    easing: str = "spring_damped",
    tracks: Sequence[Mapping[str, Any]] = (),
    target_master_domain: str = CODE_RENDER_DOMAIN,
) -> dict[str, Any]:
    """Compile an isolated programmatic animation spec using closed-form f(t) math."""
    domain = str(target_master_domain or CODE_RENDER_DOMAIN).strip().lower()
    if domain == "raster_only":
        raise ValueError(
            "code_render_isolated specs cannot be mixed into raster_only anime masters"
        )
    if domain != CODE_RENDER_DOMAIN:
        raise ValueError(
            f"Unsupported target_master_domain {target_master_domain!r}; expected {CODE_RENDER_DOMAIN!r}"
        )

    fps_i = int(fps)
    dur = float(duration_s)
    if fps_i <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    if not (math.isfinite(dur) and dur > 0.0):
        raise ValueError(f"duration_s must be finite and > 0, got {duration_s!r}")

    fpb = compute_frames_per_beat(fps_i, bpm)
    frame_count = max(1, int(round(dur * float(fps_i))))
    w_i, h_i = int(width), int(height)
    if w_i <= 0 or h_i <= 0:
        raise ValueError(f"width and height must be positive, got {(width, height)!r}")

    # N-1 seamless loop guard: drop duplicate closing frame when wrapping a periodic cycle.
    loop_divisor = max(1, frame_count - 1) if seamless_loop else max(1, frame_count)
    unique_frames = max(1, frame_count - 1) if (seamless_loop and frame_count > 1) else frame_count
    normalized_tracks: list[dict[str, Any]] = []
    if tracks:
        for idx, tr in enumerate(tracks):
            t_name = str(tr.get("name") or f"track_{idx}").strip()
            t_easing = str(tr.get("easing") or easing).strip().lower()
            t_from = float(tr.get("from", 0.0))
            t_to = float(tr.get("to", 1.0))
            if not (math.isfinite(t_from) and math.isfinite(t_to)):
                raise ValueError(f"Track {t_name!r} endpoints must be finite")
            samples: list[float] = []
            for i in range(unique_frames):
                u = (i / float(loop_divisor)) if unique_frames > 1 else 0.0
                if seamless_loop:
                    # Symmetric ping-pong cycle ensures exact closure at period wrap.
                    phase = 1.0 - abs(2.0 * u - 1.0)
                else:
                    phase = u
                e = evaluate_easing(phase, t_easing, damping_ratio=damping_ratio, omega_rad_s=omega_rad_s)
                samples.append(round(t_from + (t_to - t_from) * e, 6))
            normalized_tracks.append({
                "name": t_name,
                "easing": t_easing,
                "from": t_from,
                "to": t_to,
                "sample_count": len(samples),
                "samples": samples,
            })
    else:
        samples = []
        for i in range(unique_frames):
            u = (i / float(loop_divisor)) if unique_frames > 1 else 0.0
            phase = (1.0 - abs(2.0 * u - 1.0)) if seamless_loop else u
            e = evaluate_easing(phase, easing, damping_ratio=damping_ratio, omega_rad_s=omega_rad_s)
            samples.append(round(e, 6))
        normalized_tracks.append({
            "name": "primary_progress",
            "easing": str(easing).strip().lower(),
            "from": 0.0,
            "to": 1.0,
            "sample_count": len(samples),
            "samples": samples,
        })

    spec: dict[str, Any] = {
        "schema_version": "1.0",
        "render_domain": CODE_RENDER_DOMAIN,
        "title": str(title),
        "width": w_i,
        "height": h_i,
        "fps": fps_i,
        "bpm": round(float(bpm), 4),
        "frames_per_beat": round(fpb, 6),
        "duration_s": round(frame_count / float(fps_i), 6),
        "frame_count": frame_count,
        "seamless_loop": bool(seamless_loop),
        "loop_guard": {
            "mode": "N-1_seamless_loop" if seamless_loop else "open_timeline",
            "requested_frames": frame_count,
            "unique_cycle_frames": unique_frames,
            "divisor": loop_divisor,
            "endpoint_duplicate_dropped": bool(seamless_loop and frame_count > 1),
        },
        "damping_ratio": round(float(damping_ratio), 6),
        "omega_rad_s": round(float(omega_rad_s), 6),
        "tracks": normalized_tracks,
    }
    json.dumps(spec, ensure_ascii=False, allow_nan=False)
    return spec


def build_code_render_workflow(
    manifest: dict[str, Any] | None,
    prompt: str,
    *,
    vram_gb: float = 0.5,
    upscaler: str | None = None,
    frames: int | None = None,
    fps: int = 24,
    bpm: float = 120.0,
    width: int = 1280,
    height: int = 720,
    seamless_loop: bool = True,
    damping_ratio: float = 0.72,
    easing: str = "spring_damped",
    target_master_domain: str = CODE_RENDER_DOMAIN,
    **kwargs: Any,
) -> dict[str, dict[str, Any]]:
    """Build a declarative single-node spec graph for BackendRegistry dispatch."""
    del manifest, vram_gb, upscaler, kwargs
    dur_s = (max(1, int(frames)) / float(fps)) if frames is not None else 4.0
    spec = compile_code_render_spec(
        title=str(prompt or "code_motion_clip")[:80],
        duration_s=dur_s,
        fps=fps,
        bpm=bpm,
        width=width,
        height=height,
        seamless_loop=seamless_loop,
        damping_ratio=damping_ratio,
        easing=easing,
        target_master_domain=target_master_domain,
    )
    return {
        "1": {
            "class_type": "CodeRenderSpecNode",
            "inputs": {
                "render_domain": CODE_RENDER_DOMAIN,
                "prompt": str(prompt),
                "spec": spec,
            },
            "_meta": {"title": "Programmatic f(t) Spec (Isolated)"},
        }
    }


SUPPORTED_CODE_RENDER_STACKS: tuple[str, ...] = (
    "canvas_2d",
    "svg_d3",
    "three_js",
    "glsl_shader",
    "manim",
)
_COMMERCIAL_LOCK_IN_TOKENS: tuple[str, ...] = (
    "after_effects",
    "after effects",
    "nuke_commercial",
    "cinema4d",
    "cinema 4d",
    "houdini_commercial",
    "premiere_pro",
)


def compile_frame_rhythm_table(
    events: Sequence[Mapping[str, Any]],
    *,
    fps: int = 24,
) -> list[dict[str, Any]]:
    """Compile exact `@N` integer-frame onset/settle/hold/exit rows for code-rendered beats."""
    fps_i = int(fps)
    if fps_i <= 0:
        raise ValueError(f"fps must be positive, got {fps!r}")
    rows: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, Mapping):
            raise TypeError(f"Event at index {idx} must be a mapping")
        ev_id = str(ev.get("id") or ev.get("name") or f"event_{idx:02d}").strip()
        if "onset_frame" in ev or "start_frame" in ev:
            onset = max(0, int(ev.get("onset_frame", ev.get("start_frame", 0))))
        else:
            onset = max(0, int(round(float(ev.get("onset_s", ev.get("start_s", 0.0))) * fps_i)))

        if "settle_frame" in ev:
            settle = max(onset, int(ev["settle_frame"]))
        elif "settle_frames" in ev:
            settle = onset + max(0, int(ev["settle_frames"]))
        else:
            settle = onset + max(0, int(round(float(ev.get("settle_s", 0.25)) * fps_i)))

        if "hold_end_frame" in ev:
            hold_end = max(settle, int(ev["hold_end_frame"]))
        elif "hold_frames" in ev:
            hold_end = settle + max(0, int(ev["hold_frames"]))
        else:
            hold_end = settle + max(0, int(round(float(ev.get("hold_s", 0.5)) * fps_i)))

        if "exit_frame" in ev:
            exit_f = max(hold_end, int(ev["exit_frame"]))
        elif "exit_frames" in ev:
            exit_f = hold_end + max(0, int(ev["exit_frames"]))
        else:
            exit_f = hold_end + max(0, int(round(float(ev.get("exit_s", 0.25)) * fps_i)))

        rows.append({
            "index": idx,
            "id": ev_id,
            "render_domain": CODE_RENDER_DOMAIN,
            "fps": fps_i,
            "onset_frame": onset,
            "settle_frame": settle,
            "hold_end_frame": hold_end,
            "exit_frame": exit_f,
            "total_frames": max(1, exit_f - onset),
            "onset_tag": f"@{onset}",
            "settle_tag": f"@{settle}",
            "hold_end_tag": f"@{hold_end}",
            "exit_tag": f"@{exit_f}",
        })
    return rows


def route_code_render_stack(
    visual_hints: Mapping[str, Any] | Sequence[str] | str,
) -> dict[str, Any]:
    """Route programmatic motion hints to an open-source stack (`code_render_isolated`)."""
    if isinstance(visual_hints, Mapping):
        parts = [f"{k}:{v}" for k, v in visual_hints.items() if v]
        blob = " ".join(parts).lower()
    elif isinstance(visual_hints, str):
        blob = visual_hints.lower()
    else:
        blob = " ".join(str(x) for x in visual_hints).lower()

    rejected_lock_in = [tok for tok in _COMMERCIAL_LOCK_IN_TOKENS if tok in blob]

    if any(k in blob for k in ("manim", "equation", "latex", "theorem", "proof", "calculus", "derivation")):
        stack = "manim"
        rationale = "Mathematical/equation choreography routes to Manim CE (MIT)."
        license_hint = "MIT"
    elif any(k in blob for k in ("glsl", "shader", "raymarch", "caustics", "fluid", "noise_field", "fragment")):
        stack = "glsl_shader"
        rationale = "Continuous field/optical math routes to WebGL/GLSL shader pass."
        license_hint = "WebStandard/Apache-2.0"
    elif any(k in blob for k in ("three_js", "three.js", "3d", "camera_orbit", "mesh", "perspective", "webgl")):
        stack = "three_js"
        rationale = "3D geometric staging routes to Three.js (MIT)."
        license_hint = "MIT"
    elif any(k in blob for k in ("svg", "d3", "chart", "diagram", "timeline", "node_graph", "infographic")):
        stack = "svg_d3"
        rationale = "Crisp vector diagrams/charts route to SVG + D3 (ISC)."
        license_hint = "ISC"
    else:
        stack = "canvas_2d"
        rationale = "Default deterministic 2D procedural choreography routes to HTML Canvas 2D."
        license_hint = "WebStandard/Apache-2.0"

    return {
        "stack": stack,
        "supported_stacks": list(SUPPORTED_CODE_RENDER_STACKS),
        "render_domain": CODE_RENDER_DOMAIN,
        "license_hint": license_hint,
        "commercial_seat_lock_in": False,
        "rejected_lock_in_hints": rejected_lock_in,
        "rationale": rationale,
    }


def verify_seam_vector_ledger(
    transitions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify motion-vector direction continuity across consecutive shot seams."""
    violations: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    checked = 0

    for idx, tr in enumerate(transitions):
        if not isinstance(tr, Mapping):
            violations.append({"index": idx, "code": "invalid_transition_entry"})
            continue
        mode = str(tr.get("continuity_mode") or "match_cut").strip().lower()
        out_vec = tr.get("out_vector", tr.get("exit_vector"))
        in_vec = tr.get("in_vector", tr.get("entry_vector"))
        max_angle = float(tr.get("max_angle_deg", 45.0))
        entry: dict[str, Any] = {
            "index": idx,
            "from_shot": str(tr.get("from_shot") or f"shot_{idx}"),
            "to_shot": str(tr.get("to_shot") or f"shot_{idx + 1}"),
            "continuity_mode": mode,
            "angle_deg": None,
            "ok": True,
        }
        if mode in ("hard_cut", "axis_flip_cut", "fade_to_black"):
            entries.append(entry)
            continue

        if out_vec is None or in_vec is None or len(out_vec) < 2 or len(in_vec) < 2:
            entry["ok"] = False
            violations.append({"index": idx, "code": "missing_seam_vector"})
            entries.append(entry)
            continue

        ox, oy = float(out_vec[0]), float(out_vec[1])
        ix, iy = float(in_vec[0]), float(in_vec[1])
        if not all(math.isfinite(v) for v in (ox, oy, ix, iy, max_angle)):
            entry["ok"] = False
            violations.append({"index": idx, "code": "non_finite_seam_vector"})
            entries.append(entry)
            continue

        mag_o = math.hypot(ox, oy)
        mag_i = math.hypot(ix, iy)
        checked += 1
        if mag_o <= 1e-6 or mag_i <= 1e-6:
            entry["angle_deg"] = 0.0
            entries.append(entry)
            continue

        cos_theta = max(-1.0, min(1.0, (ox * ix + oy * iy) / (mag_o * mag_i)))
        angle_deg = math.degrees(math.acos(cos_theta))
        entry["angle_deg"] = round(angle_deg, 3)
        if angle_deg > max_angle:
            entry["ok"] = False
            violations.append({
                "index": idx,
                "code": "seam_vector_direction_break",
                "angle_deg": round(angle_deg, 3),
                "max_angle_deg": round(max_angle, 3),
            })
        entries.append(entry)

    return {
        "valid": len(violations) == 0,
        "transition_count": len(transitions),
        "checked_count": checked,
        "entries": entries,
        "violations": violations,
    }


__all__ = [
    "CODE_RENDER_DOMAIN",
    "SUPPORTED_CODE_RENDER_STACKS",
    "SUPPORTED_EASINGS",
    "build_code_render_workflow",
    "compile_code_render_spec",
    "compile_frame_rhythm_table",
    "compute_frames_per_beat",
    "damped_spring_response",
    "evaluate_easing",
    "route_code_render_stack",
    "verify_seam_vector_ledger",
]
