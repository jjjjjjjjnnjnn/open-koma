# SPDX-License-Identifier: Apache-2.0
"""Thin uniform white/black border detection and safe cover-trim (pure NumPy lazy).

Zero top-level heavy imports (no torch, cv2, scipy, PIL, onnxruntime).
"""

from __future__ import annotations

from typing import Any


def _strict_json(obj: Any) -> Any: import json; json.dumps(obj, allow_nan=False); return obj
def _to_luma_255(frame_rgb: Any) -> tuple[Any, int, int, Any]:
    import numpy as np

    arr = np.asarray(frame_rgb)
    if arr.ndim == 4 and arr.shape[0] < 1: raise ValueError(f"frame_rgb must contain at least 1 frame, got {tuple(arr.shape)}")
    if arr.ndim == 4: arr = arr[0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] == 2): raise ValueError(f"frame_rgb must be [H, W] or [H, W, C], got {tuple(arr.shape)}")
    if arr.ndim == 3 and arr.shape[2] == 1: arr = arr[..., 0]
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h < 4 or w < 4:
        raise ValueError(f"frame_rgb too small for border detection: {(h, w)}")
    rgb = arr[..., :3].astype(np.float32) if arr.ndim == 3 and arr.shape[2] >= 3 else arr.astype(np.float32)
    if arr.dtype != np.uint8 and float(np.max(rgb)) <= 1.5:
        rgb = rgb * 255.0
    luma = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) if rgb.ndim == 3 else rgb
    if not np.all(np.isfinite(luma)):
        raise ValueError("frame_rgb contains non-finite values")
    return luma, h, w, arr


def _scan_edge(
    lines: Any,
    dim: int,
    *,
    max_border_frac: float,
    bright_thresh: float,
    dark_thresh: float,
    max_edge_std: float,
    cream_thresh: float = 185.0,
    cream_max_edge_std: float = 6.5,
    cream_min_interior_std_gain: float = 14.0,
) -> tuple[int, str]:
    import numpy as np

    max_px = min(max(1, dim // 4), max(1, int(round(float(dim) * float(max_border_frac)))))
    m0, s0 = float(np.mean(lines[0])), float(np.std(lines[0]))
    if s0 <= max_edge_std and m0 >= bright_thresh:
        kind = "white"
    elif s0 <= max_edge_std and m0 <= dark_thresh:
        kind = "black"
    elif cream_thresh <= m0 < bright_thresh and s0 <= cream_max_edge_std:
        kind = "cream"
    else:
        return 0, "none"
    run = 0
    for i in range(max_px):
        mi, si = float(np.mean(lines[i])), float(np.std(lines[i]))
        if kind == "white":
            ok = si <= max_edge_std and mi >= bright_thresh
        elif kind == "black":
            ok = si <= max_edge_std and mi <= dark_thresh
        else:
            ok = si <= cream_max_edge_std and mi >= cream_thresh - 6.0 and abs(mi - m0) <= 12.0
        if not ok:
            break
        run += 1
    if run == 0 or run >= dim:
        return 0, "none"
    if kind == "cream":
        if run < 2 or run >= max_px:
            return 0, "none"
    elif run >= max_px:
        # Reject flat bright skies or dark night edges extending past max_px.
        nm, ns = float(np.mean(lines[run])), float(np.std(lines[run]))
        if ns <= max_edge_std and ((nm >= bright_thresh) if kind == "white" else (nm <= dark_thresh)):
            return 0, "none"
    # Require a clear luminance jump between border band and interior band.
    band_w = max(3, min(8, dim // 40))
    b_mean, b_std = float(np.mean(lines[:run])), float(np.std(lines[:run]))
    interior = lines[run : min(dim, run + band_w)]
    i_mean, i_std = float(np.mean(interior)), float(np.std(interior))
    if kind == "cream":
        jump = b_mean - i_mean
        if jump >= 18.0 or (jump >= 10.0 and (i_std - b_std) >= cream_min_interior_std_gain):
            return run, "cream"
        return 0, "none"
    jump = (b_mean - i_mean) if kind == "white" else (i_mean - b_mean)
    return (run, kind) if jump >= (20.0 if kind == "white" else 18.0) else (0, "none")


def _resize_bilinear_numpy(img: Any, out_h: int, out_w: int) -> Any:
    import numpy as np

    in_h, in_w = img.shape[:2]
    ys = np.linspace(0.0, max(0, in_h - 1), out_h, dtype=np.float32)
    xs = np.linspace(0.0, max(0, in_w - 1), out_w, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    src = img.astype(np.float32)
    if src.ndim == 3:
        wy, wx = wy[..., None], wx[..., None]
    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    if np.issubdtype(img.dtype, np.integer):
        return np.clip(np.rint(out), 0, 255).astype(img.dtype)
    return out.astype(img.dtype)


def detect_margin_border(
    frame_rgb: Any, *, max_border_frac: float = 0.045, bright_thresh: float = 232.0, dark_thresh: float = 12.0, max_edge_std: float = 8.0,
    cream_thresh: float = 185.0, cream_max_edge_std: float = 6.5, cream_min_interior_std_gain: float = 14.0,
) -> dict[str, Any]:
    """Detect thin uniform white/black/cream framing borders without flagging sky/night edges."""
    luma, h, w, _ = _to_luma_255(frame_rgb)
    kw = dict(
        max_border_frac=max_border_frac, bright_thresh=bright_thresh, dark_thresh=dark_thresh, max_edge_std=max_edge_std,
        cream_thresh=cream_thresh, cream_max_edge_std=cream_max_edge_std, cream_min_interior_std_gain=cream_min_interior_std_gain,
    )
    top, tk = _scan_edge(luma, h, **kw)
    bot, bk = _scan_edge(luma[::-1], h, **kw)
    left, lk = _scan_edge(luma.T, w, **kw)
    right, rk = _scan_edge(luma.T[::-1], w, **kw)
    kinds = {k for k in (tk, bk, lk, rk) if k != "none"}
    if not kinds:
        border_kind = "none"
    elif kinds == {"white"}:
        border_kind = "white"
    elif kinds == {"black"}:
        border_kind = "black"
    elif kinds == {"cream"}:
        border_kind = "cream"
    elif kinds == {"white", "cream"}:
        border_kind = "white"
    else:
        border_kind = "mixed"
    defect_code = "" if not kinds else ("black_margin_border" if border_kind == "black" else "white_border_blowout")
    max_frac = max(top / float(h), bot / float(h), left / float(w), right / float(w))
    return _strict_json({
        "has_border": bool(kinds),
        "border_kind": border_kind,
        "margins_px": {"top": int(top), "bottom": int(bot), "left": int(left), "right": int(right)},
        "max_margin_frac": round(float(max_frac), 5),
        "defect_code": defect_code,
    })


def trim_margin_border_safe(
    frame_rgb: Any, *, max_border_frac: float = 0.045, bright_thresh: float = 232.0, dark_thresh: float = 12.0, max_edge_std: float = 8.0,
    cream_thresh: float = 185.0, cream_max_edge_std: float = 6.5, cream_min_interior_std_gain: float = 14.0,
) -> tuple[Any, dict[str, Any]]:
    """Trim detected thin border and resize cleanly back to exact original `(H, W)`."""
    _, h, w, arr = _to_luma_255(frame_rgb)
    report = detect_margin_border(
        arr, max_border_frac=max_border_frac, bright_thresh=bright_thresh, dark_thresh=dark_thresh, max_edge_std=max_edge_std,
        cream_thresh=cream_thresh, cream_max_edge_std=cream_max_edge_std, cream_min_interior_std_gain=cream_min_interior_std_gain,
    )
    if not report["has_border"]:
        return arr, _strict_json({**report, "trimmed": False, "original_shape": [h, w]})
    m = report["margins_px"]
    y0, y1, x0, x1 = m["top"], h - m["bottom"], m["left"], w - m["right"]
    if (y1 - y0) < max(4, h // 2) or (x1 - x0) < max(4, w // 2):
        return arr, _strict_json({**report, "trimmed": False, "original_shape": [h, w]})
    cropped = arr[y0:y1, x0:x1]
    try:
        import cv2

        out = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_CUBIC)
    except Exception:
        out = _resize_bilinear_numpy(cropped, h, w)
    return out, _strict_json({**report, "trimmed": True, "original_shape": [h, w], "crop_box_xyxy": [int(x0), int(y0), int(x1), int(y1)]})


__all__ = ["detect_margin_border", "trim_margin_border_safe"]
