#!/usr/bin/env python3
"""Offline dry-run & live RTX 5060 roofline smoke bench for MiniMax-H3 Ref2VA.

Zero top-level torch import. Zero hardcoded user-home paths.
Default smoke run: 832x480 x 124 frames (5.17s) Ref2VA + Turbo Chinese dialogue
anchored on user-supplied or synthetic demo character/world assets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from koma_h3._compat.io_utils import find_ffmpeg  # noqa: E402
from koma_h3.runtime.guidance_anti_slop import validate_guidance_for_mode  # noqa: E402
from koma_h3.runtime.h3_graph import (  # noqa: E402
    H3_FPS,
    TRUE_PEAK_LIMIT_DBFS,
    align_h3_canvas,
    align_h3_frames,
    apply_true_peak_limiter,
    build_ref2va_with_frame0_guide_workflow,
    build_ref2va_workflow,
    compile_h3_ref2va_prompt,
    h3_temporal_shape,
    resolve_manifest_loaders,
    select_turbo_lora_for_steps,
    validate_workflow_json,
)
from koma_h3.runtime.memory_orchestrator import (  # noqa: E402
    MemoryTelemetrySampler,
    build_comfy_launch_args,
    build_three_stage_plan,
    compute_conditioning_cache_key,
    free_comfy_memory,
    probe_gpu_memory,
    probe_host_ram,
)
from koma_h3.runtime.speed_patches import build_speed_patch_bundle  # noqa: E402
from koma_h3.runtime.upscale_4k import RESOLUTION_TIERS, resolve_target_resolution  # noqa: E402

DEFAULT_ANCHORS = {
    "akira_png": "demo_assets/akira_demo_anchor.png",
    "ren_png": "demo_assets/ren_demo_anchor.png",
    "rain_station_png": "",
    "akira_wav": "demo_assets/akira_demo_voice.wav",
}

_DRY_RUN_PLACEHOLDER_MANIFEST = {
    "schema_version": "placeholder-dry-run",
    "models": {
        "dit": {"filename": "minimax_h3_ref2va_pruned.gguf", "loader": "UnetLoaderGGUF"},
        "text_encoder": {"filename": "qwen3vl_32b_minimax_h3.safetensors", "loader": "CLIPLoader", "clip_type": "minimax"},
        "video_vae": {"filename": "minimax_h3_video_vae_int8_convrot.safetensors", "loader": "VAELoader"},
        "audio_vae": {"filename": "minimax_h3_audio_vae_fp32.safetensors", "loader": "VAELoader"},
        "turbo_lora": {"filename": "minimax_h3_turbo.safetensors", "loader": "LoraLoaderModelOnly", "strength": 1.0},
    },
}

_USER_HOME_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\\"\s]+", re.IGNORECASE)


def _sanitize_text(value: str) -> str:
    return _USER_HOME_PATH_RE.sub("<USER_HOME>", str(value))


def _resolve_comfy_dir(explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    env_dir = os.environ.get("COMFYUI_PORTABLE_DIR") or os.environ.get("COMFYUI_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (_REPO_ROOT.parent / "ComfyUI_windows_portable").resolve()


def _is_port_listening(host: str, port: int, timeout_s: float = 0.8) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout_s)
    try:
        return sock.connect_ex((host, int(port))) == 0
    except OSError:
        return False
    finally:
        sock.close()


def _http_get_json(url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout_s: float = 15.0) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def _build_smoke_prompt() -> str:
    return compile_h3_ref2va_prompt(
        subject_definitions=[
            "<Picture 1> defines Akira, a reserved young man with dark wind-swept hair, cool slate-grey eyes, and a dark high-collar slate-navy jacket.",
            "<Picture 2> defines Ren, a quiet student beside him with neat dark hair and a charcoal windbreaker, slightly sheltered from the rain.",
            "<Picture 3> defines the misty twilight rain station platform mood anchor: cool rain-slick concrete, muted sodium-cyan reflections, 2D cel-shaded Japanese anime lineart, flat shadow planes, no 3D plastic sheen, no blown-out white vignette.",
            "<Audio 1> defines Akira's voice timbre: low, slightly husky, restrained close-mic young male Mandarin voice with natural quiet breaths.",
        ],
        summary=(
            "A single continuous 5.17-second medium two-shot inside a rain-swept commuter station platform at dusk. "
            "Akira quietly tilts his dark umbrella toward Ren and speaks one calm Mandarin line."
        ),
        retention_analysis=[
            "Strictly preserve Akira's facial geometry, hair silhouette, and dark collar from <Picture 1> without mirroring.",
            "Strictly preserve Ren's silhouette and understated expression from <Picture 2>.",
            "Maintain the cel-shaded twilight rain station platform palette, flat crisp shadows, and overcast exposure ceiling from <Picture 3>.",
            "Retain the vocal timbre and restrained cadence of <Audio 1> for Akira's spoken line with synchronized lip movement.",
        ],
        detailed_description=[
            "0.0s-1.2s: Medium two-shot on 35mm anime lens, subtle handheld breathing drift (not a static slide). Diagonal rain streaks fall past the concrete eaves; water droplets slide down the umbrella canopy and splash softly on the corridor edge. Akira holds the umbrella steady on the right while Ren stands half a step closer on the left.",
            "1.2s-3.8s: Akira turns his gaze gently sideways toward Ren and smoothly angles the umbrella roughly fifteen degrees closer to shield Ren's shoulder. His lips animate naturally with subtle cheek and jaw movement as he speaks.",
            "3.8s-5.17s: He finishes speaking with a tiny pause, rain mist drifting across the background pillars, uniform sleeves shifting subtly in the evening wind.",
        ],
        dialogue_lines=[
            {
                "speaker": "Akira (<Audio 1>)",
                "tone": "calm, hushed, slightly husky Mandarin",
                "t_start_s": 1.25,
                "t_end_s": 3.85,
                "text": "今天东南风，顺手挡一下。",
                "cutoff": True,
            }
        ],
        overall_soundscape=(
            "Steady light rain tapping on the taut umbrella fabric, distant muffled rain hiss against concrete eaves, "
            "faint evening breeze, and close-mic dry Mandarin speech clearly above the rain bed."
        ),
        non_diegetic_music="None; pure diegetic rain station platform ambience and voice.",
        use_cutoff_marker=True,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _ensure_stereo_32khz_wav(src: Path, dst: Path) -> None:
    """Convert reference voice WAV to 32kHz stereo PCM so AudioVAE always emits [1,32,2,T]."""
    ffmpeg = find_ffmpeg()
    if ffmpeg is not None:
        res = subprocess.run(
            [str(ffmpeg), "-y", "-i", str(src), "-ac", "2", "-ar", "32000", "-c:a", "pcm_s16le", str(dst)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 44:
            return
    # Pure numpy fallback (linear resample + mono->stereo duplicate)
    import numpy as np

    with wave.open(str(src), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch)[:, :2]
    else:
        pcm = np.repeat(pcm[:, None], 2, axis=1)
    if sr != 32000 and pcm.shape[0] > 1:
        new_len = max(1, int(round(pcm.shape[0] * 32000.0 / float(sr))))
        x_old = np.linspace(0.0, 1.0, pcm.shape[0], dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float32)
        left = np.interp(x_new, x_old, pcm[:, 0])
        right = np.interp(x_new, x_old, pcm[:, 1])
        pcm = np.stack([left, right], axis=1)
    pcm_i16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(32000)
        out.writeframes(pcm_i16.tobytes())


def _stage_anchor_files(comfy_input_dir: Path) -> dict[str, str]:
    comfy_input_dir.mkdir(parents=True, exist_ok=True)
    staged_names = {
        "akira_png": "h3_smoke_akira.png",
        "ren_png": "h3_smoke_ren.png",
        "rain_station_png": "h3_smoke_rain_station.png",
        "akira_wav": "h3_smoke_akira_voice.wav",
    }
    for key, rel in DEFAULT_ANCHORS.items():
        if not rel:
            raise FileNotFoundError(f"Required anchor asset {key!r} is unset; supply an explicit anchor path.")
        src = _REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required anchor asset missing: {rel}")
        dst = comfy_input_dir / staged_names[key]
        if key.endswith("_wav"):
            _ensure_stereo_32khz_wav(src, dst)
        else:
            shutil.copy2(str(src), str(dst))
    return staged_names


def _verify_manifest_files_exist(manifest: dict[str, Any], comfy_models_dir: Path) -> dict[str, Any]:
    loaders = resolve_manifest_loaders(manifest)
    checks: dict[str, dict[str, Any]] = {}
    role_dirs = {
        "dit": "diffusion_models",
        "text_encoder": "text_encoders",
        "video_vae": "vae",
        "audio_vae": "vae",
        "turbo_lora": "loras",
        "taehv": "vae_approx",
        "fun_controlnet": "model_patches",
    }
    for role, subdir in role_dirs.items():
        entry = loaders.get(role)
        if not entry:
            continue
        candidate = comfy_models_dir / subdir / entry["filename"]
        exists = candidate.is_file()
        sz = candidate.stat().st_size if exists else 0
        checks[role] = {
            "filename": entry["filename"],
            "loader": entry["loader"],
            "subdir": subdir,
            "exists": exists,
            "size_bytes_grouped": f"{sz:_}",
            "size_mib": round(sz / (1024.0 * 1024.0), 2),
            "size_gib": round(sz / (1024.0 * 1024.0 * 1024.0), 4),
        }
    missing = [r for r, info in checks.items() if not info["exists"] and r in ("dit", "text_encoder", "video_vae", "audio_vae")]
    if missing:
        raise FileNotFoundError(f"Missing required H3 model files under ComfyUI/models: {missing}")
    return checks


def _launch_comfy_sage(
    comfy_dir: Path,
    port: int,
    log_path: Path,
    startup_timeout_s: float = 180.0,
    *,
    fast_disk: bool = False,
) -> subprocess.Popen[bytes]:
    py_exe = comfy_dir / "python_embeded" / "python.exe"
    main_py = comfy_dir / "ComfyUI" / "main.py"
    if not py_exe.is_file() or not main_py.is_file():
        raise FileNotFoundError(f"ComfyUI portable executables not found under {comfy_dir.name}")

    env = dict(os.environ)
    if env.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONUTF8"] = "1"

    cmd = [
        str(py_exe),
        "-s",
        str(main_py),
        *build_comfy_launch_args(
            port=port,
            use_sage_attention=True,
            cache_none=True,
            fast_disk=fast_disk,
            disable_auto_launch=True,
        ),
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, cwd=str(comfy_dir), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    comfy_url = f"http://127.0.0.1:{int(port)}"
    deadline = time.monotonic() + float(startup_timeout_s)
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            raise RuntimeError(f"ComfyUI exited early with code {proc.returncode}")
        try:
            _http_get_json(f"{comfy_url}/system_stats", timeout_s=2.0)
            log_fh.close()
            return proc
        except Exception:
            time.sleep(2.0)
    log_fh.close()
    _stop_comfy(proc, comfy_url, port)
    raise TimeoutError(f"ComfyUI failed to start within {startup_timeout_s:.0f}s")


def _stop_comfy(proc: subprocess.Popen[bytes] | None, comfy_url: str, port: int) -> bool:
    try:
        free_comfy_memory(comfy_url, timeout_s=5.0)
    except Exception:
        pass
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=12.0)
        except subprocess.TimeoutExpired:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                    capture_output=True,
                    check=False,
                )
            else:
                proc.kill()
            try:
                proc.wait(timeout=6.0)
            except subprocess.TimeoutExpired:
                pass
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if not _is_port_listening("127.0.0.1", port):
            return False
        time.sleep(0.5)
    return _is_port_listening("127.0.0.1", port)


def _node_stage_map(workflow: dict[str, dict[str, Any]]) -> dict[str, str]:
    stage_of: dict[str, str] = {}
    for nid, node in workflow.items():
        ct = str(node.get("class_type") or "")
        if ct in ("SamplerCustomAdvanced",):
            stage_of[nid] = "sample"
        elif ct in ("VAEDecode",):
            stage_of[nid] = "decode_video"
        elif ct in ("VAEDecodeAudio",):
            stage_of[nid] = "decode_audio"
        elif ct in ("CreateVideo", "SaveVideo"):
            stage_of[nid] = "save_video"
        elif ct in ("SaveAudio", "SaveAudioAdvanced"):
            stage_of[nid] = "save_audio"
        else:
            stage_of[nid] = "load_and_encode"
    return stage_of


def _run_prompt_with_timings(
    comfy_url: str,
    workflow: dict[str, dict[str, Any]],
    *,
    timeout_s: float,
) -> dict[str, Any]:
    client_id = str(uuid.uuid4())
    stage_map = _node_stage_map(workflow)
    node_timings: dict[str, float] = {}
    stage_timings: dict[str, float] = {}
    stop_ws = threading.Event()
    ws_events: list[dict[str, Any]] = []
    ws_lock = threading.Lock()
    prompt_id_holder: list[str] = []

    def _ws_listener() -> None:
        try:
            from websockets.sync.client import connect
        except Exception:
            return
        ws_url = comfy_url.replace("http://", "ws://").replace("https://", "wss://") + f"/ws?clientId={client_id}"
        cur_node: str | None = None
        cur_t0: float | None = None
        try:
            with connect(ws_url, open_timeout=10.0, close_timeout=2.0) as ws:
                while not stop_ws.is_set():
                    try:
                        raw = ws.recv(timeout=1.0)
                    except TimeoutError:
                        continue
                    if not isinstance(raw, str):
                        continue
                    msg = json.loads(raw)
                    mtype = msg.get("type")
                    data = msg.get("data") or {}
                    pid = data.get("prompt_id")
                    if prompt_id_holder and pid and pid != prompt_id_holder[0]:
                        continue
                    now = time.monotonic()
                    if mtype == "executing":
                        if cur_node is not None and cur_t0 is not None:
                            dt = now - cur_t0
                            node_timings[cur_node] = round(node_timings.get(cur_node, 0.0) + dt, 4)
                            st = stage_map.get(cur_node, "other")
                            stage_timings[st] = round(stage_timings.get(st, 0.0) + dt, 4)
                        next_node = data.get("node")
                        cur_node = str(next_node) if next_node is not None else None
                        cur_t0 = now if cur_node is not None else None
                        with ws_lock:
                            ws_events.append({"event": "executing", "node": cur_node, "t": round(now, 3)})
                    elif mtype in ("execution_error", "execution_interrupted", "execution_success"):
                        if cur_node is not None and cur_t0 is not None:
                            dt = now - cur_t0
                            node_timings[cur_node] = round(node_timings.get(cur_node, 0.0) + dt, 4)
                            st = stage_map.get(cur_node, "other")
                            stage_timings[st] = round(stage_timings.get(st, 0.0) + dt, 4)
                            cur_node = None
                            cur_t0 = None
                        with ws_lock:
                            ws_events.append({"event": mtype, "t": round(now, 3)})
                        if mtype in ("execution_error", "execution_interrupted", "execution_success"):
                            break
        except Exception as exc:
            with ws_lock:
                ws_events.append({"event": "ws_error", "detail": _sanitize_text(str(exc))})

    ws_thread = threading.Thread(target=_ws_listener, daemon=True)
    ws_thread.start()
    time.sleep(0.5)

    t_submit = time.monotonic()
    resp = _http_post_json(f"{comfy_url}/prompt", {"prompt": workflow, "client_id": client_id}, timeout_s=30.0)
    if resp.get("node_errors"):
        stop_ws.set()
        ws_thread.join(timeout=2.0)
        return {
            "status": "validation_error",
            "prompt_id": resp.get("prompt_id"),
            "error": _sanitize_text(json.dumps(resp.get("node_errors"), ensure_ascii=False, allow_nan=False)),
            "node_timings_s": node_timings,
            "stage_timings_s": stage_timings,
            "wall_s": round(time.monotonic() - t_submit, 3),
            "history": None,
        }

    prompt_id = str(resp["prompt_id"])
    prompt_id_holder.append(prompt_id)

    deadline = t_submit + float(timeout_s)
    history_entry: dict[str, Any] | None = None
    timed_out = False
    while time.monotonic() < deadline:
        try:
            hist = _http_get_json(f"{comfy_url}/history/{prompt_id}", timeout_s=5.0)
            if prompt_id in hist:
                history_entry = hist[prompt_id]
                break
        except Exception:
            pass
        time.sleep(2.0)
    else:
        timed_out = True
        try:
            _http_post_json(f"{comfy_url}/interrupt", {}, timeout_s=5.0)
        except Exception:
            pass

    stop_ws.set()
    ws_thread.join(timeout=3.0)
    wall_s = round(time.monotonic() - t_submit, 3)

    if timed_out:
        return {
            "status": "timeout",
            "prompt_id": prompt_id,
            "error": f"Prompt exceeded {timeout_s:.0f}s ceiling and was interrupted",
            "node_timings_s": node_timings,
            "stage_timings_s": stage_timings,
            "wall_s": wall_s,
            "history": None,
        }

    status_info = (history_entry or {}).get("status") or {}
    status_str = str(status_info.get("status_str") or "unknown")
    err_detail = ""
    if status_str == "error":
        messages = status_info.get("messages") or []
        for m in messages:
            if isinstance(m, list) and len(m) >= 2 and m[0] == "execution_error":
                err_detail = _sanitize_text(json.dumps(m[1], ensure_ascii=False, allow_nan=False))
                break
    return {
        "status": status_str,
        "prompt_id": prompt_id,
        "error": err_detail,
        "node_timings_s": node_timings,
        "stage_timings_s": stage_timings,
        "wall_s": wall_s,
        "history": history_entry,
    }


def _find_saved_outputs(history_entry: dict[str, Any], comfy_output_dir: Path) -> tuple[Path | None, Path | None]:
    outputs = (history_entry or {}).get("outputs") or {}
    video_path: Path | None = None
    audio_path: Path | None = None
    for _, node_out in outputs.items():
        if not isinstance(node_out, dict):
            continue
        for key in ("images", "videos", "gifs"):
            items = node_out.get(key) or []
            for item in items:
                if not isinstance(item, dict):
                    continue
                fn = str(item.get("filename") or "")
                sub = str(item.get("subfolder") or "")
                if fn.lower().endswith((".mp4", ".mkv", ".webm")):
                    cand = comfy_output_dir / sub / fn
                    if cand.is_file():
                        video_path = cand
        for item in node_out.get("audio") or []:
            if not isinstance(item, dict):
                continue
            fn = str(item.get("filename") or "")
            sub = str(item.get("subfolder") or "")
            cand = comfy_output_dir / sub / fn
            if cand.is_file():
                audio_path = cand
    return video_path, audio_path


def _extract_motion_4fps_sheet(frames: list[Any], fps: float, sheet_path: Path) -> dict[str, Any]:
    import cv2
    from PIL import Image, ImageDraw

    step = max(1, int(round(max(1.0, fps) / 4.0)))
    idxs = list(range(0, len(frames), step))
    if len(idxs) > 24:
        idxs = idxs[:24]
    cols = 4
    rows = max(1, math.ceil(len(idxs) / float(cols)))
    tw, th = 384, int(round(384 * frames[0].shape[0] / max(1, frames[0].shape[1])))
    pad, hdr = 6, 20
    canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * (th + hdr) + (rows + 1) * pad), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for k, fi in enumerate(idxs):
        r, c = divmod(k, cols)
        tile = cv2.resize(frames[fi], (tw, th), interpolation=cv2.INTER_AREA)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + hdr + pad)
        draw.text((x0 + 4, y0 + 4), f"f={fi} t={fi / max(1e-6, fps):.2f}s", fill=(230, 236, 244))
        canvas.paste(Image.fromarray(tile), (x0, y0 + hdr))
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(sheet_path), format="PNG")
    return {"sheet_path": sheet_path.name, "sample_count": len(idxs), "indices": idxs}


def _extract_strip_and_video_stats(mp4_path: Path, strip_path: Path, motion_sheet_path: Path | None = None) -> dict[str, Any]:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open output video: {mp4_path.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or H3_FPS)
    frames: list[Any] = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError("Output video decoded zero frames")

    n = len(frames)
    idxs = [min(n - 1, max(0, int(round((n - 1) * pct)))) for pct in (0.10, 0.50, 0.90)]
    labels = ("10%", "50%", "90%")
    pil_frames = [Image.fromarray(frames[i]) for i in idxs]
    tw, th = pil_frames[0].size
    bar_h = 28
    strip = Image.new("RGB", (tw * 3 + 16, th + bar_h), (18, 20, 24))
    draw = ImageDraw.Draw(strip)
    for k, (im, lbl, fi) in enumerate(zip(pil_frames, labels, idxs)):
        x0 = k * (tw + 8)
        strip.paste(im, (x0, bar_h))
        t_s = fi / max(1e-6, fps)
        draw.text((x0 + 8, 7), f"{lbl}  f={fi}/{n}  t={t_s:.2f}s", fill=(235, 240, 248))
    strip_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(str(strip_path), format="PNG")

    motion_sheet_info = _extract_motion_4fps_sheet(frames, fps, motion_sheet_path) if motion_sheet_path is not None else None

    arr = np.stack(frames, axis=0).astype(np.float32)
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    b = max(4, min(16, min(tw, th) // 32))
    border_pixels = np.concatenate([
        luma[:, :b, :].reshape(n, -1),
        luma[:, -b:, :].reshape(n, -1),
        luma[:, :, :b].reshape(n, -1),
        luma[:, :, -b:].reshape(n, -1),
    ], axis=1)
    diffs = np.abs(luma[1:] - luma[:-1]).mean(axis=(1, 2)) if n > 1 else np.array([0.0], dtype=np.float32)
    # Per-frame luma step jump (catches W6-001 f=12->f=62 shadow pop)
    frame_luma_means = luma.mean(axis=(1, 2))
    luma_step_jumps = np.abs(np.diff(frame_luma_means)) if n > 1 else np.array([0.0], dtype=np.float32)
    return {
        "frame_count": n,
        "width": tw,
        "height": th,
        "fps": round(fps, 3),
        "duration_s": round(n / max(1e-6, fps), 3),
        "sampled_indices_10_50_90": idxs,
        "mean_luma": round(float(luma.mean()), 2),
        "border_luma_mean": round(float(border_pixels.mean()), 2),
        "border_luma_max": round(float(border_pixels.max()), 2),
        "max_frame_luma_jump": round(float(luma_step_jumps.max()), 3),
        "luma_range_across_clip": round(float(frame_luma_means.max() - frame_luma_means.min()), 3),
        "mean_abs_frame_diff": round(float(diffs.mean()), 4),
        "max_abs_frame_diff": round(float(diffs.max()), 4),
        "frozen_frame_ratio": round(float((diffs < 0.25).mean()), 4),
        "motion_sheet": motion_sheet_info,
    }


def _extract_wav_and_audio_stats(source_path: Path, wav_out: Path, *, limit_dbfs: float = TRUE_PEAK_LIMIT_DBFS) -> dict[str, Any]:
    return apply_true_peak_limiter(source_path, wav_out, limit_dbfs=limit_dbfs, sample_rate=32000, channels=2)


def _tail_log(log_path: Path, max_chars: int = 3000) -> str:
    if not log_path.is_file():
        return ""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return _sanitize_text(text[-max_chars:])


def _relative_label(path: Path) -> str:
    try:
        return path.resolve().relative_to(_REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return _sanitize_text(path.name)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniMax-H3 Ref2VA roofline smoke benchmark")
    p.add_argument("--dry-run", action="store_true", help="Build & validate workflow without launching ComfyUI")
    p.add_argument("--manifest", default="config/h3_model_manifest.json", help="Path to h3_model_manifest.json")
    p.add_argument("--out-dir", default="research/runs/W6-001-H3-SMOKE", help="Output directory")
    p.add_argument("--resolution", choices=("480p", "720p", "768p"), default=None, help="Named canvas tier override")
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=4, help="4->4step_v1.0, 8->8step_v1.1, 12->base model (no Turbo)")
    p.add_argument("--seed", type=int, default=20261220)
    p.add_argument("--cfg", type=float, default=1.0)
    p.add_argument("--shift-video", type=float, default=12.0)
    p.add_argument("--shift-audio", type=float, default=3.0)
    p.add_argument("--ref-image-size", choices=("match", "max"), default="match")
    p.add_argument("--no-turbo", action="store_true")
    p.add_argument("--dit-loader", choices=("auto", "UnetLoaderGGUFDynamicVRAM", "UnetLoaderGGUF"), default="auto")
    p.add_argument("--fast-disk", action="store_true", help="Enable ComfyUI --fast-disk offloading")
    p.add_argument("--frame0-guide", default=None, help="Optional Frame-0 AddGuide image path inside repo")
    p.add_argument("--prompt-file", default=None, help="Optional UTF-8 prompt file overriding built-in smoke prompt")
    p.add_argument("--audio-limit-dbfs", type=float, default=TRUE_PEAK_LIMIT_DBFS)
    p.add_argument("--no-audio-ref", action="store_true", help="Omit <Audio 1> ref so H3 casts dialogue natively from prompt")
    p.add_argument("--acoustic-preset", choices=("none", "rain_platform_umbrella", "classroom_fluorescent", "outdoor_rooftop_wind", "close_whisper"), default="none", help="Optional post-render scene acoustic mixer preset")
    p.add_argument("--speaker-pan", type=float, default=-0.16, help="Stereo pan in [-0.35, 0.35] for scene acoustic mixer")
    p.add_argument("--audio-guide", default=None, help="Optional 32kHz WAV anchored via MiniMaxH3AddGuide(audio=..., frame_idx=0)")
    p.add_argument("--adr-vocal-stem", default=None, help="Optional clean studio vocal WAV for split-stem ADR remux")
    p.add_argument("--speech-window", default="1.35,3.85", help="Comma-separated speech window start_s,end_s for ADR ducking")
    p.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    p.add_argument("--comfy-dir", default=None, help="Override sibling ComfyUI_windows_portable path")
    p.add_argument("--timeout-s", type=float, default=900.0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = _REPO_ROOT / manifest_path
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir

    use_turbo = (not bool(args.no_turbo)) and (int(args.steps) < 12)
    guidance = validate_guidance_for_mode(args.cfg, is_turbo_distilled=use_turbo)
    if args.resolution:
        rw, rh = resolve_target_resolution(args.resolution)
        w, h = align_h3_canvas(rw, rh)
    else:
        w, h = align_h3_canvas(args.width, args.height)
    frames = align_h3_frames(args.frames)
    t_shape = h3_temporal_shape(frames)
    if args.prompt_file:
        pf = Path(args.prompt_file)
        if not pf.is_absolute():
            pf = _REPO_ROOT / pf
        prompt = pf.read_text(encoding="utf-8").strip()
    else:
        prompt = _build_smoke_prompt()
    speed_bundle = build_speed_patch_bundle("rtx5060_8gb_32gb_ram")

    manifest_loaded = False
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_loaded = True
    elif args.dry_run:
        manifest = _DRY_RUN_PLACEHOLDER_MANIFEST
    else:
        print(f"ERROR: Manifest not found: {args.manifest}", file=sys.stderr)
        return 2

    staged_names = {
        "akira_png": "h3_smoke_akira.png",
        "ren_png": "h3_smoke_ren.png",
        "rain_station_png": "h3_smoke_rain_station.png",
        "akira_wav": "h3_smoke_akira_voice.wav",
    }
    dit_override = None if args.dit_loader == "auto" else args.dit_loader
    frame0_staged: str | None = None
    frame0_src_path: Path | None = None
    if args.frame0_guide:
        cand_f0 = Path(args.frame0_guide)
        if not cand_f0.is_absolute():
            cand_f0 = _REPO_ROOT / cand_f0
        frame0_src_path = cand_f0
        frame0_staged = "h3_smoke_frame0_guide.png"

    if frame0_staged:
        workflow = build_ref2va_with_frame0_guide_workflow(
            manifest,
            prompt,
            frame0_image=frame0_staged,
            width=w,
            height=h,
            length=frames,
            steps=int(args.steps),
            seed=int(args.seed),
            cfg=guidance.cfg,
            shift_video=float(args.shift_video),
            shift_audio=float(args.shift_audio),
            ref_images=[staged_names["akira_png"], staged_names["ren_png"], staged_names["rain_station_png"]],
            ref_audios=[staged_names["akira_wav"]],
            ref_image_size=args.ref_image_size,
            use_turbo=use_turbo,
            dit_loader_override=dit_override,
            filename_prefix="koma_h3_smoke/w6_ref2va_f0",
            save_audio_flac=True,
        )
    else:
        workflow = build_ref2va_workflow(
            manifest,
            prompt,
            width=w,
            height=h,
            length=frames,
            steps=int(args.steps),
            seed=int(args.seed),
            cfg=guidance.cfg,
            shift_video=float(args.shift_video),
            shift_audio=float(args.shift_audio),
            ref_images=[staged_names["akira_png"], staged_names["ren_png"], staged_names["rain_station_png"]],
            ref_audios=[staged_names["akira_wav"]],
            ref_image_size=args.ref_image_size,
            use_turbo=use_turbo,
            dit_loader_override=dit_override,
            filename_prefix="koma_h3_smoke/w6_ref2va",
            save_audio_flac=True,
        )
    wf_errors = validate_workflow_json(workflow)
    loaders = resolve_manifest_loaders(manifest, prefer_dynamic_vram_dit=True, dit_loader_override=dit_override)
    selected_lora = select_turbo_lora_for_steps(loaders, int(args.steps), use_turbo=use_turbo)
    cache_key = compute_conditioning_cache_key(
        prompt=prompt,
        width=w,
        height=h,
        length=frames,
        clip_model_id=loaders["text_encoder"]["filename"],
        ref_assets=[{"kind": "image", "id": k} for k in ("akira_png", "ren_png", "rain_station_png")]
        + [{"kind": "audio", "id": "akira_wav"}],
    )
    stage_plan = build_three_stage_plan(cache_key, width=w, height=h, length=frames)
    anchors_present = {k: bool(rel) and (_REPO_ROOT / rel).is_file() for k, rel in DEFAULT_ANCHORS.items()}

    if args.dry_run:
        summary = {
            "mode": "dry_run",
            "manifest_loaded": manifest_loaded,
            "manifest_rel": args.manifest.replace("\\", "/"),
            "valid": len(wf_errors) == 0,
            "workflow_errors": wf_errors,
            "workflow_node_count": len(workflow),
            "canvas": {"width": w, "height": h},
            "temporal": t_shape,
            "steps": int(args.steps),
            "seed": int(args.seed),
            "dit_loader": loaders["dit"]["loader"],
            "selected_turbo_lora": selected_lora["filename"] if selected_lora else None,
            "frame0_guide_enabled": bool(frame0_staged),
            "fast_disk": bool(args.fast_disk),
            "audio_limit_dbfs": float(args.audio_limit_dbfs),
            "audio_ref_enabled": not bool(args.no_audio_ref),
            "audio_guide_enabled": bool(args.audio_guide),
            "adr_vocal_stem_enabled": bool(args.adr_vocal_stem),
            "acoustic_preset": str(args.acoustic_preset),
            "guidance": guidance.to_dict(),
            "speed_patches": speed_bundle.to_dict(),
            "stage_plan": stage_plan.to_dict(),
            "anchors_present": anchors_present,
            "torch_loaded": "torch" in sys.modules,
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        return 0 if summary["valid"] else 1

    if wf_errors:
        print(f"ERROR: Invalid workflow: {wf_errors}", file=sys.stderr)
        return 2
    if not all(anchors_present.values()):
        missing = [k for k, ok in anchors_present.items() if not ok]
        print(f"ERROR: Missing anchor files: {missing}", file=sys.stderr)
        return 2

    comfy_dir = _resolve_comfy_dir(args.comfy_dir)
    port = int(args.comfy_url.rstrip("/").rsplit(":", 1)[-1])
    comfy_url = f"http://127.0.0.1:{port}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "comfyui_live.log"
    _write_json(out_dir / "workflow_api.json", workflow)

    model_checks = _verify_manifest_files_exist(manifest, comfy_dir / "ComfyUI" / "models")
    _stage_anchor_files(comfy_dir / "ComfyUI" / "input")
    if frame0_src_path is not None and frame0_staged:
        if not frame0_src_path.is_file():
            print(f"ERROR: Missing frame0 guide image: {args.frame0_guide}", file=sys.stderr)
            return 2
        shutil.copy2(str(frame0_src_path), str(comfy_dir / "ComfyUI" / "input" / frame0_staged))

    if _is_port_listening("127.0.0.1", port):
        print(f"ERROR: Port {port} already in use; refusing conflicting GPU run.", file=sys.stderr)
        return 3

    proc: subprocess.Popen[bytes] | None = None
    listen_after_stop = True
    summary: dict[str, Any] = {
        "mode": "live",
        "status": "init",
        "canvas": {"width": w, "height": h},
        "temporal": t_shape,
        "steps": int(args.steps),
        "seed": int(args.seed),
        "dit_loader": loaders["dit"]["loader"],
        "selected_turbo_lora": selected_lora["filename"] if selected_lora else None,
        "frame0_guide_enabled": bool(frame0_staged),
        "fast_disk": bool(args.fast_disk),
        "audio_limit_dbfs": float(args.audio_limit_dbfs),
        "guidance": guidance.to_dict(),
        "speed_patches": speed_bundle.to_dict(),
        "loaders": {k: {"filename": v["filename"], "loader": v["loader"]} for k, v in loaders.items() if isinstance(v, dict)},
        "model_checks": model_checks,
        "anchors": DEFAULT_ANCHORS,
        "gpu_before": probe_gpu_memory(),
        "ram_before": probe_host_ram(),
        "error": "",
    }
    t_total = time.monotonic()
    telemetry = MemoryTelemetrySampler(interval_s=1.0)
    try:
        t_start_srv = time.monotonic()
        proc = _launch_comfy_sage(comfy_dir, port, log_path, fast_disk=bool(args.fast_disk))
        summary["comfy_startup_s"] = round(time.monotonic() - t_start_srv, 3)

        # Verify live node schemas from /object_info
        obj_info = _http_get_json(f"{comfy_url}/object_info/SaveVideo", timeout_s=10.0)
        summary["live_save_video_schema_present"] = "SaveVideo" in obj_info

        free_comfy_memory(comfy_url, timeout_s=15.0)
        telemetry.start()
        run_res = _run_prompt_with_timings(comfy_url, workflow, timeout_s=float(args.timeout_s))
        mem_stats = telemetry.stop()

        summary["status"] = run_res["status"]
        summary["prompt_id"] = run_res["prompt_id"]
        summary["prompt_wall_s"] = run_res["wall_s"]
        summary["stage_timings_s"] = run_res["stage_timings_s"]
        summary["node_timings_s"] = run_res["node_timings_s"]
        summary["memory_peak"] = mem_stats
        summary["error"] = run_res["error"]

        if run_res["status"] == "success" and run_res["history"]:
            vid_src, aud_src = _find_saved_outputs(run_res["history"], comfy_dir / "ComfyUI" / "output")
            if vid_src is not None:
                mp4_out = out_dir / "h3_ref2va_smoke.mp4"
                shutil.copy2(str(vid_src), str(mp4_out))
                summary["mp4_path"] = _relative_label(mp4_out)
                summary["mp4_size_bytes"] = mp4_out.stat().st_size
                strip_out = out_dir / "strip_10_50_90.png"
                motion_out = out_dir / "motion_4fps_sheet.png"
                summary["video_stats"] = _extract_strip_and_video_stats(mp4_out, strip_out, motion_out)
                summary["strip_png_path"] = _relative_label(strip_out)
                summary["motion_4fps_sheet_path"] = _relative_label(motion_out)
            else:
                summary["status"] = "missing_video_output"

            audio_source = aud_src or vid_src
            if audio_source is not None:
                wav_out = out_dir / "audio_32khz.wav"
                summary["audio_stats"] = _extract_wav_and_audio_stats(audio_source, wav_out, limit_dbfs=float(args.audio_limit_dbfs))
                if summary["audio_stats"].get("ok"):
                    summary["wav_path"] = _relative_label(wav_out)
        else:
            summary["comfy_log_tail"] = _tail_log(log_path)
    except Exception as exc:
        if telemetry._thread is not None and telemetry._thread.is_alive():
            summary["memory_peak"] = telemetry.stop()
        else:
            summary["memory_peak"] = telemetry.summary()
        summary["status"] = "exception"
        summary["error"] = _sanitize_text(f"{type(exc).__name__}: {exc}")
        summary["comfy_log_tail"] = _tail_log(log_path)
    finally:
        listen_after_stop = _stop_comfy(proc, comfy_url, port)
        summary["listen_8188_after_stop"] = 1 if listen_after_stop else 0
        summary["total_wall_s"] = round(time.monotonic() - t_total, 3)
        summary["gpu_after"] = probe_gpu_memory()
        summary["ram_after"] = probe_host_ram()
        _write_json(out_dir / "summary.json", summary)
        print(f"LISTEN_8188={summary['listen_8188_after_stop']}", flush=True)
        print(json.dumps({
            "status": summary["status"],
            "prompt_wall_s": summary.get("prompt_wall_s"),
            "total_wall_s": summary["total_wall_s"],
            "memory_peak": summary.get("memory_peak"),
            "stage_timings_s": summary.get("stage_timings_s"),
            "error": (summary.get("error") or "")[:400],
            "summary_json": _relative_label(out_dir / "summary.json"),
        }, indent=2, ensure_ascii=False, allow_nan=False), flush=True)

    return 0 if summary["status"] == "success" and not listen_after_stop else 1


if __name__ == "__main__":
    raise SystemExit(main())
