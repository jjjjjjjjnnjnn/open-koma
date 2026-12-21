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


__all__ = [
    "CODE_RENDER_DOMAIN",
    "SUPPORTED_EASINGS",
    "build_code_render_workflow",
    "compile_code_render_spec",
    "compute_frames_per_beat",
    "damped_spring_response",
    "evaluate_easing",
]
