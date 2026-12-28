# SPDX-License-Identifier: Apache-2.0
"""Animated on-2s procedural anime graphic inserts (clock, monitor alert, phone cards; lazy NumPy/PIL)."""
from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

__all__ = [
    "render_clock_countdown_frames",
    "render_monitor_alert_frames",
    "render_phone_notification_frames",
]


def _int(v: Any, name: str, *, lo: int = 1, hi: int | None = None) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} must be int >= {lo}" + (f" <= {hi}" if hi is not None else ""))
    return v


def _load_font(size: int) -> Any:
    from PIL import ImageFont
    for cand in (
        "NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", "SourceHanSansSC-Regular.otf",
        "msyh.ttc", "simhei.ttf", "PingFang.ttc", "YuGothR.ttc",
        "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "arialbd.ttf", "arial.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _seed_int(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be non-bool int")
    return seed


def _grain(arr: Any, rng: Any, np: Any, amp: float = 2.0) -> Any:
    noise = rng.normal(0.0, amp, size=arr.shape).astype(np.float32)
    return np.clip(arr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)


def _format_sec(s: int) -> str:
    m, sec = divmod(max(0, s), 60)
    return f"{m:02d}:{sec:02d}"


def render_clock_countdown_frames(
    *, width: int = 640, height: int = 360, num_frames: int = 24,
    start_seconds: int = 10, end_seconds: int = 0,
    title: str = "DEADLINE", hold_on: int = 2, seed: int = 11,
) -> list[Any]:
    """Render animated on-2s studio clock countdown frames as uint8 (H, W, 3) RGB arrays."""
    import numpy as np
    from PIL import Image, ImageDraw

    w, h = _int(width, "width", lo=64, hi=3840), _int(height, "height", lo=64, hi=2160)
    n = _int(num_frames, "num_frames", lo=2, hi=600)
    ho = min(_int(hold_on, "hold_on", lo=1, hi=6), max(1, n - 1))
    s0 = _int(start_seconds, "start_seconds", lo=0, hi=5999)
    s1 = _int(end_seconds, "end_seconds", lo=0, hi=5999)
    rng = np.random.default_rng(_seed_int(seed))
    f_big = _load_font(max(18, h // 4))
    f_sm = _load_font(max(10, h // 14))
    frames: list[Any] = []
    steps = max(1, (n + ho - 1) // ho)
    for idx in range(steps):
        u = idx / float(max(steps - 1, 1))
        cur_sec = int(round(s0 + (s1 - s0) * u))
        blink = (idx % 2) == 0
        txt = _format_sec(cur_sec) if blink else _format_sec(cur_sec).replace(":", " ")
        urgent = cur_sec <= min(s0, 3) and s1 < s0
        bg = (28, 18, 28) if urgent else (20, 28, 44)
        rim = (244, 92, 108) if urgent else (108, 214, 240)
        img = Image.new("RGB", (w, h), bg)
        dr = ImageDraw.Draw(img)
        pad = max(8, h // 16)
        dr.rounded_rectangle([pad, pad, w - pad, h - pad], radius=max(6, h // 18), outline=rim, width=max(2, h // 90), fill=(12, 16, 26))
        # Sweeping progress bar at bottom.
        bx0, bx1 = pad * 2, w - pad * 2
        by0, by1 = h - pad * 2 - max(6, h // 22), h - pad * 2
        dr.rectangle([bx0, by0, bx1, by1], fill=(42, 50, 68))
        fill_w = bx0 + int((bx1 - bx0) * max(0.06, 1.0 - u))
        dr.rectangle([bx0, by0, fill_w, by1], fill=rim)
        # Dial tick ring indicator on top-right.
        cx, cy, rr = w - pad * 3, pad * 3, max(10, h // 14)
        ang = -math.pi * 0.5 + 2.0 * math.pi * u
        dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=rim, width=2)
        dr.line([cx, cy, cx + int(math.cos(ang) * rr * 0.8), cy + int(math.sin(ang) * rr * 0.8)], fill=(250, 245, 225), width=2)
        dr.text((pad * 2, pad * 2), str(title)[:24], fill=(200, 215, 232), font=f_sm)
        dr.text((int(w * 0.22), int(h * 0.36)), txt, fill=(255, 246, 230) if not urgent else (255, 130, 140), font=f_big)
        arr = _grain(np.asarray(img, dtype=np.uint8), rng, np, amp=1.8)
        for _ in range(ho):
            if len(frames) < n:
                frames.append(arr.copy())
    return frames[:n]


def render_monitor_alert_frames(
    *, width: int = 640, height: int = 360, num_frames: int = 24,
    mode: str = "export_saved", label: str = "EXPORT",
    hold_on: int = 2, seed: int = 23,
) -> list[Any]:
    """Render animated on-2s anime desktop export bar or crimson rejection/unsaved modal with shake."""
    import numpy as np
    from PIL import Image, ImageDraw

    if mode not in ("export_saved", "alert_error"):
        raise ValueError(f"invalid mode: {mode!r}")
    w, h = _int(width, "width", lo=64, hi=3840), _int(height, "height", lo=64, hi=2160)
    n = _int(num_frames, "num_frames", lo=2, hi=600)
    ho = min(_int(hold_on, "hold_on", lo=1, hi=6), max(1, n - 1))
    rng = np.random.default_rng(_seed_int(seed))
    f_md = _load_font(max(12, h // 11))
    f_sm = _load_font(max(10, h // 16))
    frames: list[Any] = []
    steps = max(1, (n + ho - 1) // ho)
    for idx in range(steps):
        u = idx / float(max(steps - 1, 1))
        img = Image.new("RGB", (w, h), (18, 22, 34))
        dr = ImageDraw.Draw(img)
        sx = int(round(math.sin(idx * 2.8) * (6.0 * (1.0 - u) + 2.0))) if mode == "alert_error" else 0
        sy = int(round(math.cos(idx * 3.1) * (3.0 * (1.0 - u)))) if mode == "alert_error" else 0
        mx0, my0, mx1, my1 = int(w * 0.14) + sx, int(h * 0.22) + sy, int(w * 0.86) + sx, int(h * 0.78) + sy
        accent = (232, 68, 88) if mode == "alert_error" else (78, 214, 152)
        bg_box = (48, 18, 26) if mode == "alert_error" else (24, 34, 48)
        dr.rounded_rectangle([mx0, my0, mx1, my1], radius=10, fill=bg_box, outline=accent, width=3)
        bar_h = max(16, h // 14)
        dr.rectangle([mx0, my0, mx1, my0 + bar_h], fill=accent)
        dr.text((mx0 + 12, my0 + 3), str(label)[:24], fill=(20, 16, 18) if mode == "export_saved" else (255, 245, 245), font=f_sm)
        if mode == "export_saved":
            pct = 98 + min(2, int(u * 2.9))
            msg = f"{pct}% SAVED!" if pct >= 100 else f"SAVING... {pct}%"
            dr.text((mx0 + 24, my0 + bar_h + int(h * 0.10)), msg, fill=(238, 255, 244), font=f_md)
            px0, px1 = mx0 + 24, mx1 - 24
            py0, py1 = my1 - int(h * 0.16), my1 - int(h * 0.08)
            dr.rectangle([px0, py0, px1, py1], fill=(38, 52, 68))
            dr.rectangle([px0, py0, px0 + int((px1 - px0) * (pct / 100.0)), py1], fill=accent)
        else:
            pulse = 210 + int(45 * math.sin(idx * 2.0))
            dr.text((mx0 + 24, my0 + bar_h + int(h * 0.12)), "UNSAVED CHANGES!", fill=(pulse, 110, 120), font=f_md)
            dr.rectangle([mx0 + 24, my1 - int(h * 0.16), mx0 + 24 + int((mx1 - mx0 - 48) * (0.25 + 0.75 * u)), my1 - int(h * 0.08)], fill=accent)
        arr = _grain(np.asarray(img, dtype=np.uint8), rng, np, amp=1.6)
        for _ in range(ho):
            if len(frames) < n:
                frames.append(arr.copy())
    return frames[:n]


def render_phone_notification_frames(
    *, width: int = 640, height: int = 360, num_frames: int = 24,
    cards: tuple[str, ...] = ("22:00 MEETING", "FILE NOT SAVED"),
    hold_on: int = 2, seed: int = 37,
) -> list[Any]:
    """Render animated on-2s anime smartphone lock-screen with sliding/popping notification cards."""
    import numpy as np
    from PIL import Image, ImageDraw

    if isinstance(cards, (str, bytes)) or not isinstance(cards, Sequence) or not cards:
        raise ValueError("cards must be a non-empty sequence of strings")
    card_list = [str(c) for c in list(cards)[:4]]
    w, h = _int(width, "width", lo=64, hi=3840), _int(height, "height", lo=64, hi=2160)
    n = _int(num_frames, "num_frames", lo=2, hi=600)
    ho = min(_int(hold_on, "hold_on", lo=1, hi=6), max(1, n - 1))
    rng = np.random.default_rng(_seed_int(seed))
    f_sm = _load_font(max(10, h // 18))
    frames: list[Any] = []
    steps = max(1, (n + ho - 1) // ho)
    pw = max(60, int(w * 0.42))
    px0, px1 = (w - pw) // 2, (w + pw) // 2
    py0, py1 = int(h * 0.08), int(h * 0.92)
    for idx in range(steps):
        u = idx / float(max(steps - 1, 1))
        img = Image.new("RGB", (w, h), (16, 20, 32))
        dr = ImageDraw.Draw(img)
        dr.rounded_rectangle([px0, py0, px1, py1], radius=18, fill=(28, 36, 56), outline=(140, 170, 210), width=4)
        for ci, text in enumerate(card_list):
            appear = max(0.0, min(1.0, (u - ci * 0.22) / 0.28))
            if appear <= 0.02:
                continue
            slide_y = int((1.0 - appear) * (h * 0.14))
            cy0 = py0 + int(h * 0.14) + ci * int(h * 0.18) + slide_y
            cy1 = cy0 + int(h * 0.14)
            col = (248, 224, 212) if ci == len(card_list) - 1 else (232, 240, 250)
            dr.rounded_rectangle([px0 + 14, cy0, px1 - 14, cy1], radius=8, fill=col, outline=(80, 100, 130), width=2)
            dr.text((px0 + 24, cy0 + max(4, (cy1 - cy0) // 4)), str(text)[:22], fill=(24, 30, 44), font=f_sm)
        arr = _grain(np.asarray(img, dtype=np.uint8), rng, np, amp=1.5)
        for _ in range(ho):
            if len(frames) < n:
                frames.append(arr.copy())
    return frames[:n]
