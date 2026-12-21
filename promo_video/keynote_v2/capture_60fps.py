#!/usr/bin/env python3
"""Deterministic 60fps CFR capture engine for open-koma Keynote v2 (WebGL2 + Chromium).

Drives Playwright Chromium (SwiftShader CPU-only, CUDA_VISIBLE_DEVICES="-1") across
parallel shard processes, piping JPEG-96 frames straight into FFmpeg libx264 CFR 60fps
chunks, concatenating losslessly, and muxing mastered 48 kHz stereo audio (-1.0 dBFS).

Supports:
  - 16x9 (1920x1080 @ 60fps, 50s) & --4k (3840x2160 @ 60fps)
  - 9x16 (1080x1920 @ 60fps, 42s, mobile safe zones)
  - teaser (1280x720 @ 60fps, 12s) + compact GIF (800x450 @ 15fps)
  - Hot-swappable relative media from ../slots.json
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROMO_DIR = HERE.parent
if str(PROMO_DIR) not in sys.path:
    sys.path.insert(0, str(PROMO_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sound_engine import find_ffmpeg  # noqa: E402
from sound_v3 import render_v3_audio  # noqa: E402


def _slot_frame_to_data_url(path: Path, t_s: float = 0.0) -> str:
    """Convert image or video frame at t_s into JPEG data URL for offline WebGL injection."""
    ext = path.suffix.lower()
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        img = Image.open(str(path)).convert("RGB")
    else:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Could not open slot video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        n = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
        idx = int(math.floor(max(0.0, t_s) * fps)) % n
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = cap.read()
        cap.release()
        if not ok:
            raise ValueError(f"Failed decoding frame {idx} from {path}")
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _resolve_slots(slots_path: Path) -> dict[str, Path]:
    data = json.loads(slots_path.read_text(encoding="utf-8"))
    base = slots_path.resolve().parent
    slots = data.get("slots", {})
    mapping: dict[str, Path] = {}

    def _safe(raw: str) -> Path:
        p = Path(str(raw))
        if p.is_absolute():
            raise ValueError(f"Absolute slot paths are forbidden: {raw}")
        resolved = (base / p).resolve()
        resolved.relative_to(base)
        if not resolved.is_file():
            raise FileNotFoundError(f"Slot file not found: {resolved}")
        return resolved

    # Storyboard 6-frame wall (SLOT_01_STORYBOARD_FRAMES)
    sb_paths = slots.get("SLOT_01_STORYBOARD_FRAMES", {}).get("paths") or []
    for i, raw in enumerate(sb_paths[:6]):
        if raw:
            mapping[f"story{i}"] = _safe(str(raw))

    spec = (
        ("hero", "SLOT_02_HERO_4K_CLIP", "path"),
        ("before", "SLOT_03_BEFORE_AFTER_FIX", "before_path"),
        ("after", "SLOT_03_BEFORE_AFTER_FIX", "after_path"),
        ("loupeBase", "SLOT_04_4K_LOUPE_COMPARE", "base_path"),
        ("loupe4k", "SLOT_04_4K_LOUPE_COMPARE", "upscaled_path"),
    )
    for js_key, slot_id, field in spec:
        raw = slots.get(slot_id, {}).get(field)
        if not raw:
            continue
        mapping[js_key] = _safe(str(raw))

    # Optional local untracked live motion MP4 overrides hero slot during capture
    local_live_mp4 = base / "assets" / "hero_live_clip.mp4"
    if local_live_mp4.is_file():
        mapping["hero"] = local_live_mp4.resolve()

    return mapping


def _capture_chunk_worker(
    scene_url: str,
    slots_map_str: dict[str, str],
    width: int,
    height: int,
    fps: int,
    start_f: int,
    end_f: int,
    total_f: int,
    lang: str,
    fmt: str,
    out_chunk: str,
    ffmpeg_bin: str,
    crf: int,
) -> float:
    from playwright.sync_api import sync_playwright

    t0 = time.monotonic()
    cmd = [
        ffmpeg_bin,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-framerate",
        str(fps),
        "-i",
        "-",
        "-threads",
        "2",
        "-c:v",
        "libx264",
        "-preset",
        "faster",
        "-crf",
        str(crf),
        "-maxrate",
        "10M" if width >= 3000 else "6M",
        "-bufsize",
        "20M" if width >= 3000 else "12M",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-r",
        str(fps),
        "-an",
        out_chunk,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-webgl",
                "--enable-webgl2",
                "--ignore-gpu-blocklist",
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
        )
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page.goto(scene_url, wait_until="load")
            page.wait_for_function("() => window.__ready === true", timeout=20000)
            cdp = page.context.new_cdp_session(page)

            # Preload static image slots once + keep open VideoCapture for live MP4 hero slots
            static_slots: dict[str, Path] = {}
            video_caps: dict[str, tuple[cv2.VideoCapture, float, int]] = {}
            last_vid_idx: dict[str, int] = {}
            for k, sp in slots_map_str.items():
                pp = Path(sp)
                if pp.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                    static_slots[k] = pp
                else:
                    cap = cv2.VideoCapture(str(pp))
                    if cap.isOpened():
                        vfps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
                        vtot = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
                        video_caps[k] = (cap, vfps, vtot)
                        last_vid_idx[k] = -1
            for k, pp in static_slots.items():
                url = _slot_frame_to_data_url(pp, 0.0)
                page.evaluate("([k, u]) => window.__setSlotImage(k, u)", [k, url])

            # Inject live hero MP4 frames when Act 4a live motion forensics is on screen
            if fmt == "16x9":
                hero_win = (21.0, 25.3)
            elif fmt == "9x16":
                hero_win = (17.2, 21.0)
            else:
                hero_win = (4.15, 6.20)

            try:
                for idx in range(start_f, end_f):
                    t_s = idx / float(fps)
                    if video_caps and hero_win[0] <= t_s <= hero_win[1]:
                        for k, (cap, vfps, vtot) in video_caps.items():
                            f_no = int(math.floor(max(0.0, t_s - hero_win[0]) * vfps)) % vtot
                            if f_no != last_vid_idx[k]:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, f_no)
                                ok, bgr = cap.read()
                                if ok:
                                    im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                                    buf = io.BytesIO()
                                    im.save(buf, format="JPEG", quality=88)
                                    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
                                    page.evaluate("([k, u]) => window.__setSlotImage(k, u)", [k, url])
                                    last_vid_idx[k] = f_no

                    page.evaluate(
                        "([i, tot, l, f, w, h]) => window.__renderFrame(i, tot, l, f, w, h)",
                        [idx, total_f, lang, fmt, width, height],
                    )
                    shot = cdp.send(
                        "Page.captureScreenshot",
                        {"format": "jpeg", "quality": 92, "optimizeForSpeed": True},
                    )
                    proc.stdin.write(base64.b64decode(shot["data"]))
            finally:
                for cap, _, _ in video_caps.values():
                    cap.release()
        finally:
            browser.close()

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg chunk encode failed ({rc}): {err}")
    return time.monotonic() - t0


def _capture_video(
    scene_html: Path,
    slots_map: dict[str, Path],
    out_mp4: Path,
    audio_wav: Path,
    ffmpeg_bin: str,
    *,
    width: int,
    height: int,
    fps: int,
    duration_s: float,
    lang: str,
    fmt: str,
    workers: int = 3,
    crf: int = 19,
) -> float:
    t0 = time.monotonic()
    total_f = int(round(duration_s * fps))
    scene_url = scene_html.resolve().as_uri()
    slots_map_str = {k: str(v) for k, v in slots_map.items()}
    n_workers = max(1, min(workers, total_f // 90 if total_f >= 180 else 1))
    chunk_size = int(math.ceil(total_f / float(n_workers)))

    chunks: list[tuple[int, int, Path]] = []
    for wi in range(n_workers):
        sf_i = wi * chunk_size
        ef_i = min(total_f, sf_i + chunk_size)
        if sf_i >= ef_i:
            break
        chunks.append((sf_i, ef_i, out_mp4.with_name(f".{out_mp4.stem}_k{wi}.mp4")))

    concat_list = out_mp4.with_name(f".{out_mp4.stem}_concat.txt")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    try:
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            futs = [
                pool.submit(
                    _capture_chunk_worker,
                    scene_url,
                    slots_map_str,
                    width,
                    height,
                    fps,
                    sf_i,
                    ef_i,
                    total_f,
                    lang,
                    fmt,
                    str(cpath),
                    ffmpeg_bin,
                    crf,
                )
                for sf_i, ef_i, cpath in chunks
            ]
            for fut in futs:
                fut.result()

        concat_list.write_text("\n".join(f"file '{c.name}'" for _, _, c in chunks) + "\n", encoding="utf-8", newline="\n")
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(audio_wav),
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                str(out_mp4),
            ],
            check=True,
        )
    finally:
        for _, _, cpath in chunks:
            if cpath.exists():
                try:
                    cpath.unlink()
                except OSError:
                    pass
        if concat_list.exists():
            try:
                concat_list.unlink()
            except OSError:
                pass
    return round(time.monotonic() - t0, 2)


def _capture_covers(scene_html: Path, out_dir: Path, slots_map: dict[str, Path]) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    scene_url = scene_html.resolve().as_uri()
    out: dict[str, Any] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--enable-webgl2", "--ignore-gpu-blocklist", "--no-sandbox"],
        )
        try:
            for fmt, w, h, fname in (("16x9", 1920, 1080, "cover_16x9.png"), ("9x16", 1080, 1920, "cover_9x16.png")):
                page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
                page.goto(scene_url, wait_until="load")
                page.wait_for_function("() => window.__ready === true", timeout=20000)
                for key in ("story0", "story2", "story4", "after", "loupe4k"):
                    if key in slots_map:
                        url = _slot_frame_to_data_url(slots_map[key], 0.0)
                        page.evaluate("([k, u]) => window.__setSlotImage(k, u)", [key, url])
                page.evaluate("([f, w, h]) => window.__renderCover(f, w, h)", [fmt, w, h])
                dest = out_dir / fname
                page.screenshot(path=str(dest), type="png")
                out[fname] = {"resolution": f"{w}x{h}", "bytes": dest.stat().st_size}
                page.close()
                print(f"[v2] cover -> {fname} ({w}x{h})", flush=True)
        finally:
            browser.close()
    return out


def _encode_gif(src_mp4: Path, out_gif: Path, ffmpeg_bin: str) -> None:
    pal = out_gif.with_name(f".{out_gif.stem}_pal.png")
    vf = "fps=10,scale=640:-1:flags=lanczos,hqdn3d=3:3:6:6"
    try:
        subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4), "-vf", f"{vf},palettegen=max_colors=96:stats_mode=diff", str(pal)],
            check=True,
        )
        subprocess.run(
            [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_mp4), "-i", str(pal), "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", "-loop", "0", str(out_gif)],
            check=True,
        )
    finally:
        if pal.exists():
            pal.unlink()


def _probe_media(path: Path, ffmpeg_bin: str) -> dict[str, Any]:
    proc = subprocess.run([ffmpeg_bin, "-hide_banner", "-i", str(path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    txt = proc.stderr
    dm = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", txt)
    dur = int(dm.group(1)) * 3600 + int(dm.group(2)) * 60 + float(dm.group(3)) if dm else None
    vm = re.search(r"Video:\s*([a-zA-Z0-9_]+).*?,\s*(\d+x\d+).*?,\s*(\d+(?:\.\d+)?)\s*fps", txt)
    am = re.search(r"Audio:\s*([a-zA-Z0-9_]+).*?,\s*(\d+)\s*Hz", txt)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
        "duration_s": round(dur, 3) if dur is not None else None,
        "video_codec": vm.group(1) if vm else None,
        "resolution": vm.group(2) if vm else None,
        "fps": float(vm.group(3)) if vm else None,
        "audio_codec": am.group(1) if am else None,
        "audio_hz": int(am.group(2)) if am else None,
    }


def _contact_sheet(mp4_path: Path, stamps: list[tuple[float, str]], out_png: Path, cols: int = 4, tile_w: int = 460) -> None:
    cap = cv2.VideoCapture(str(mp4_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    th = max(120, int(round(tile_w * sh / max(1, sw))))
    rows = int(math.ceil(len(stamps) / float(cols)))
    pad, hdr_h, lbl_h = 16, 46, 28
    sheet = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, hdr_h + rows * (th + lbl_h + pad) + pad), (9, 11, 16))
    d = ImageDraw.Draw(sheet)
    try:
        windir = os.environ.get("WINDIR") or "C:\\Windows"
        f_h = ImageFont.truetype(str(Path(windir) / "Fonts" / "consola.ttf"), 18)
        f_l = ImageFont.truetype(str(Path(windir) / "Fonts" / "consola.ttf"), 14)
    except Exception:
        f_h = f_l = ImageFont.load_default()
    d.text((pad, 13), f"KEYNOTE V2 QA  ·  {mp4_path.name}  ({sw}x{sh} @ {fps:.0f}fps)", font=f_h, fill=(241, 245, 249))
    for i, (ts, lbl) in enumerate(stamps):
        r, c = i // cols, i % cols
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round(ts * fps))))
        ok, bgr = cap.read()
        x = pad + c * (tile_w + pad)
        y = hdr_h + pad + r * (th + lbl_h + pad)
        if ok:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            sheet.paste(Image.fromarray(cv2.resize(rgb, (tile_w, th), interpolation=cv2.INTER_AREA)), (x, y))
        d.rectangle([x, y, x + tile_w, y + th], outline=(37, 48, 71), width=1)
        d.text((x + 4, y + th + 6), f"{ts:05.2f}s  {lbl}", font=f_l, fill=(147, 164, 188))
    cap.release()
    sheet.save(str(out_png))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Capture open-koma Keynote v2 at 60fps CFR.")
    p.add_argument("--slots", type=str, default=str(PROMO_DIR / "slots.json"))
    p.add_argument("--lang", choices=("en", "zh", "both"), default="both")
    p.add_argument("--format", dest="fmt", choices=("16x9", "9x16", "teaser", "covers", "all"), default="all")
    p.add_argument("--4k", dest="uhd", action="store_true", help="Render 16x9 at 3840x2160 @ 60fps")
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--custom-bgm", type=str, default=None, help="Optional user-supplied licensed BGM track")
    p.add_argument("--reuse-audio", action="store_true", help="Reuse existing verified audio_master_v2_{en,zh}.wav")
    p.add_argument("--skip-covers", action="store_true", help="Keep existing cover_{16x9,9x16}.png untouched")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(PROMO_DIR / "dist"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_html = HERE / "scene.html"
    slots_map = _resolve_slots(Path(args.slots))
    ff = find_ffmpeg()

    langs = ("en", "zh") if args.lang == "both" else (args.lang,)
    fmts = ("covers", "16x9", "9x16", "teaser") if args.fmt == "all" else (args.fmt,)
    if args.skip_covers:
        fmts = tuple(f for f in fmts if f != "covers")
    w16, h16 = (3840, 2160) if args.uhd else (1920, 1080)

    mp = out_dir / "render_manifest_v2.json"
    existing_covers: dict[str, Any] = {}
    if mp.is_file():
        try:
            existing_covers = json.loads(mp.read_text(encoding="utf-8")).get("covers", {})
        except Exception:
            existing_covers = {}

    manifest: dict[str, Any] = {
        "schema_version": "3.1",
        "brand": "open-koma",
        "palette": "obsidian_antique_gold_hybrid_monograph",
        "fps": args.fps,
        "bpm": 113.0,
        "engine": "Playwright Chromium Canvas2D Hybrid Monograph -> FFmpeg libx264 CFR",
        "audio_masters": {},
        "videos": {},
        "covers": existing_covers if args.skip_covers else {},
        "qa_sheets": [],
    }
    custom_bgm = Path(args.custom_bgm) if args.custom_bgm else None

    if "covers" in fmts:
        manifest["covers"] = _capture_covers(scene_html, out_dir, slots_map)

    if "16x9" in fmts:
        from sound_engine import measure_audio_metrics

        for lang in langs:
            wav = out_dir / f"audio_master_v2_{lang}.wav"
            if args.reuse_audio and wav.is_file() and custom_bgm is None:
                am = measure_audio_metrics(wav, silence_start_s=45.80, silence_end_s=46.20)
                am["bpm"] = 113.0
                am["key"] = "A minor (Am9-Fmaj7-Cmaj9-G6/E7sus4)"
                am["reused"] = True
            else:
                am = render_v3_audio("16x9", wav, lang=lang, ffmpeg_bin=ff, custom_bgm_path=custom_bgm)
            manifest["audio_masters"][wav.name] = am
            print(f"[v3.1-audio] {wav.name}: peak={am['peak_dbfs']} dBFS clip={am['clip_ratio']} silence={am['silence_peak_dbfs']} dBFS", flush=True)

            mp4 = out_dir / f"open_koma_keynote_16x9_{lang}.mp4"
            sec = _capture_video(scene_html, slots_map, mp4, wav, ff, width=w16, height=h16, fps=args.fps, duration_s=50.0, lang=lang, fmt="16x9", workers=args.workers)
            pr = _probe_media(mp4, ff)
            pr["render_seconds"] = sec
            pr["audio_metrics"] = am
            manifest["videos"][mp4.name] = pr
            print(f"[v3.1] {mp4.name} -> {pr['resolution']} @ {pr['fps']}fps {pr['duration_s']}s ({pr['size_mb']} MB) in {sec}s", flush=True)

            sheet = out_dir / f"qa_sheet_v2_16x9_{lang}.png"
            stamps = [
                (2.2, "Act1 Ledger #07"),
                (5.2, "Act1 Ledger #19"),
                (9.8, "Act2 Live Wish"),
                (16.5, "Act3 3x2 Storyboard"),
                (23.0, "Act4a Live H3"),
                (27.0, "Act4b Filament"),
                (29.0, "Act4b Fixed"),
                (32.8, "Act5 8GB+ADR"),
                (34.8, "Act5 Spectrum"),
                (38.0, "Act6 4K Reticle"),
                (41.8, "Act6 Eyes 1.45x"),
                (45.2, "Act7 Collapse"),
                (46.0, "SILENCE 0.40s"),
                (47.8, "Act7 Callouts"),
                (49.2, "Act7 Tail"),
            ]
            _contact_sheet(mp4, stamps, sheet, cols=5, tile_w=384)
            manifest["qa_sheets"].append(sheet.name)
            print(f"[v3.1-qa] {sheet.name}", flush=True)

    if "9x16" in fmts:
        for lang in langs:
            tmp_wav = out_dir / f".v3_9x16_{lang}.wav"
            try:
                am = render_v3_audio("9x16", tmp_wav, lang=lang, ffmpeg_bin=ff, custom_bgm_path=custom_bgm)
                mp4 = out_dir / f"open_koma_short_9x16_{lang}.mp4"
                sec = _capture_video(scene_html, slots_map, mp4, tmp_wav, ff, width=1080, height=1920, fps=args.fps, duration_s=42.0, lang=lang, fmt="9x16", workers=args.workers)
                pr = _probe_media(mp4, ff)
                pr["render_seconds"] = sec
                pr["audio_metrics"] = am
                manifest["videos"][mp4.name] = pr
                print(f"[v3.1] {mp4.name} -> {pr['resolution']} @ {pr['fps']}fps {pr['duration_s']}s ({pr['size_mb']} MB) in {sec}s", flush=True)

                if lang == "zh":
                    sheet = out_dir / "qa_sheet_v2_9x16_zh.png"
                    stamps = [
                        (2.8, "Act1 Ledger"),
                        (8.0, "Act2 Live Wish"),
                        (14.0, "Act3 2x3 Strip"),
                        (19.0, "Act4a Live H3"),
                        (22.8, "Act4b Filament"),
                        (27.5, "Act5 8GB+ADR"),
                        (32.0, "Act6 4K Reticle"),
                        (34.6, "Act6 Eyes"),
                        (37.8, "SILENCE 0.40s"),
                        (40.2, "Act7 Callouts"),
                    ]
                    _contact_sheet(mp4, stamps, sheet, cols=5, tile_w=260)
                    manifest["qa_sheets"].append(sheet.name)
                    print(f"[v3.1-qa] {sheet.name}", flush=True)
            finally:
                if tmp_wav.exists():
                    tmp_wav.unlink()

    if "teaser" in fmts:
        tmp_wav = out_dir / ".v3_teaser.wav"
        try:
            am = render_v3_audio("teaser_12s", tmp_wav, lang="en", ffmpeg_bin=ff, custom_bgm_path=custom_bgm)
            mp4 = out_dir / "open_koma_readme_teaser_12s.mp4"
            gif = out_dir / "open_koma_readme_teaser_12s.gif"
            sec = _capture_video(scene_html, slots_map, mp4, tmp_wav, ff, width=1280, height=720, fps=args.fps, duration_s=12.0, lang="en", fmt="teaser_12s", workers=min(3, args.workers))
            _encode_gif(mp4, gif, ff)
            pr = _probe_media(mp4, ff)
            pr["render_seconds"] = sec
            pr["audio_metrics"] = am
            manifest["videos"][mp4.name] = pr
            manifest["videos"][gif.name] = {
                "file": gif.name,
                "bytes": gif.stat().st_size,
                "size_mb": round(gif.stat().st_size / (1024 * 1024), 3),
                "resolution": "640x360",
                "fps": 10.0,
                "duration_s": 12.0,
            }
            print(f"[v3] {mp4.name} ({pr['size_mb']} MB) + {gif.name} ({round(gif.stat().st_size / (1024*1024), 3)} MB) in {sec}s", flush=True)
        finally:
            if tmp_wav.exists():
                tmp_wav.unlink()

    mp = out_dir / "render_manifest_v2.json"
    mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"[v2-done] manifest -> {mp.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
