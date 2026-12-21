"""3-stage sequential memory orchestration & VRAM/RAM telemetry for MiniMax-H3.

Zero top-level torch import. Models ComfyUI's `/free` barrier protocol and
`comfy/model_prefetch.py` `prefetch_dynamic_vbars` transformer_options contract.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class StageSpec:
    name: str
    cache_key: str
    free_after: bool = True
    can_skip_if_cached: bool = False
    vram_budget_mib: int = 7600
    ram_budget_mib: int = 26000
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StagePlan:
    cache_key: str
    stages: tuple[StageSpec, ...]
    prefetch_config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "stages": [asdict(s) for s in self.stages],
            "prefetch_config": dict(self.prefetch_config),
        }


@dataclass
class StageResult:
    name: str
    skipped: bool
    wall_s: float
    freed_after: bool
    vram_before_mib: float | None = None
    vram_after_mib: float | None = None
    ram_before_mib: float | None = None
    ram_after_mib: float | None = None
    output: Any = None


def compute_conditioning_cache_key(
    *,
    prompt: str,
    width: int,
    height: int,
    length: int,
    clip_model_id: str,
    ref_assets: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    """Compute deterministic SHA-256 cache key for H3 Qwen3-VL conditioning."""
    payload = {
        "schema": "koma_h3_cond_v1",
        "prompt": str(prompt),
        "width": int(width),
        "height": int(height),
        "length": int(length),
        "clip_model_id": str(clip_model_id),
        "ref_assets": sorted(
            [
                {
                    "kind": str(a.get("kind") or "image"),
                    "id": str(a.get("id") or a.get("name") or ""),
                    "sha256": str(a.get("sha256") or ""),
                }
                for a in (ref_assets or [])
            ],
            key=lambda x: (x["kind"], x["id"], x["sha256"]),
        ),
        "extra": extra or {},
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def build_prefetch_vbars_config(
    *,
    enabled: bool = True,
    vram_ceiling_mib: int = 7600,
    ram_ceiling_mib: int = 26000,
    async_streams: int = 2,
    enable_cuda_graphs: bool = False,
    fast_disk: bool = True,
    dit_loader: str = "UnetLoaderGGUFDynamicVRAM",
) -> dict[str, Any]:
    """Return ComfyUI `comfy/model_prefetch.py` compatible prefetch configuration."""
    return {
        "prefetch_dynamic_vbars": bool(enabled),
        "vram_ceiling_mib": max(1024, int(vram_ceiling_mib)),
        "ram_ceiling_mib": max(4096, int(ram_ceiling_mib)),
        "async_streams": max(0, int(async_streams)),
        "enable_cuda_graphs": bool(enable_cuda_graphs),
        "fast_disk": bool(fast_disk),
        "dit_loader": str(dit_loader),
    }


def build_comfy_launch_args(
    *,
    port: int = 8188,
    listen: str = "127.0.0.1",
    use_sage_attention: bool = True,
    cache_none: bool = True,
    fast_disk: bool = False,
    disable_auto_launch: bool = True,
    reserve_vram_gb: float | None = None,
) -> list[str]:
    """Build ComfyUI CLI flags tuned for 8GB VRAM + 32GB RAM DynamicVRAM execution."""
    flags = ["--windows-standalone-build"]
    if disable_auto_launch:
        flags.append("--disable-auto-launch")
    if use_sage_attention:
        flags.append("--use-sage-attention")
    if cache_none:
        flags.append("--cache-none")
    if fast_disk:
        flags.append("--fast-disk")
    if reserve_vram_gb is not None:
        flags.extend(["--reserve-vram", f"{float(reserve_vram_gb):.2f}"])
    flags.extend(["--listen", str(listen), "--port", str(int(port))])
    return flags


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
    repo_root = Path(__file__).resolve().parents[2]
    mpath = Path(manifest_path)
    if not mpath.is_absolute():
        mpath = repo_root / mpath
    odir = Path(out_dir)
    if not odir.is_absolute():
        odir = repo_root / odir

    from koma_h3.runtime.h3_graph import (
        align_h3_canvas,
        align_h3_frames,
        build_ref2va_with_frame0_guide_workflow,
        build_ref2va_workflow,
        validate_workflow_json,
    )
    from koma_h3.runtime.upscale_4k import resolve_target_resolution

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
        frame0_image = "demo_assets/rain_station_demo_anchor.png"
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
        return {"status": "error", "error": f"invalid_workflow:{errs}", "mp4_path": None, "output_mp4": None, "video_path": None, "wav_path": None, "metrics": {}}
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

    # Check ComfyUI portable availability before attempting subprocess execution
    cdir = Path(comfy_dir).resolve() if comfy_dir else (repo_root.parent / "ComfyUI_windows_portable").resolve()
    py_exe = cdir / "python_embeded" / "python.exe"
    main_py = cdir / "ComfyUI" / "main.py"
    if not (py_exe.is_file() and main_py.is_file()):
        return {
            "status": "runtime_unavailable",
            "error": "comfyui_portable_not_found",
            "mp4_path": None,
            "output_mp4": None,
            "video_path": None,
            "wav_path": None,
            "metrics": {},
        }

    odir.mkdir(parents=True, exist_ok=True)
    prompt_file = odir / "block_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8", newline="\n")
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        str(repo_root / "scripts" / "bench_h3_roofline.py"),
        "--manifest",
        str(mpath),
        "--out-dir",
        str(odir),
        "--width",
        str(width),
        "--height",
        str(height),
        "--frames",
        str(frames),
        "--steps",
        str(eff_steps),
        "--seed",
        str(eff_seed),
        "--cfg",
        str(cfg),
        "--comfy-url",
        str(comfy_url),
        "--comfy-dir",
        str(cdir),
        "--timeout-s",
        str(float(timeout_s)),
        "--prompt-file",
        str(prompt_file),
    ]
    if frame0_image:
        cmd.extend(["--frame0-guide", str(frame0_image)])
    if block_spec.get("fast_disk"):
        cmd.append("--fast-disk")
    if block_spec.get("dit_loader"):
        cmd.extend(["--dit-loader", str(block_spec["dit_loader"])])
    if block_spec.get("audio_limit_dbfs") is not None:
        cmd.extend(["--audio-limit-dbfs", str(float(block_spec["audio_limit_dbfs"]))])

    env = dict(os.environ)
    if env.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, capture_output=True, text=True, check=False)
    summary_path = odir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    mp4_rel = summary.get("mp4_path")
    return {
        "status": "success" if res.returncode == 0 and summary.get("status") == "success" else "error",
        "error": summary.get("error") or (res.stderr[-500:] if res.returncode != 0 else ""),
        "mp4_path": mp4_rel,
        "output_mp4": mp4_rel,
        "video_path": mp4_rel,
        "wav_path": summary.get("wav_path"),
        "strip_png_path": summary.get("strip_png_path"),
        "motion_4fps_sheet_path": summary.get("motion_4fps_sheet_path"),
        "summary_path": str(summary_path.relative_to(repo_root).as_posix()) if summary_path.is_file() and summary_path.is_relative_to(repo_root) else str(summary_path.name),
        "metrics": {
            "prompt_wall_s": summary.get("prompt_wall_s"),
            "memory_peak": summary.get("memory_peak"),
            "video_stats": summary.get("video_stats"),
            "audio_stats": summary.get("audio_stats"),
            "listen_8188_after_stop": summary.get("listen_8188_after_stop"),
        },
    }


def build_three_stage_plan(
    cache_key: str,
    *,
    width: int = 832,
    height: int = 480,
    length: int = 124,
    has_cached_cond: bool = False,
    vram_budget_mib: int = 7600,
    ram_budget_mib: int = 26000,
    prefetch_dynamic_vbars: bool = True,
) -> StagePlan:
    """Build 3-stage sequential isolation plan: encode -> /free, sample -> /free, decode_av."""
    dims = {"width": int(width), "height": int(height), "length": int(length)}
    stages = (
        StageSpec(
            name="encode",
            cache_key=cache_key,
            free_after=True,
            can_skip_if_cached=bool(has_cached_cond),
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["qwen3vl_32b", "video_vae_enc", "audio_vae_enc"]},
        ),
        StageSpec(
            name="sample",
            cache_key=cache_key,
            free_after=True,
            can_skip_if_cached=False,
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["minimax_h3_dit", "turbo_lora"]},
        ),
        StageSpec(
            name="decode_av",
            cache_key=cache_key,
            free_after=False,
            can_skip_if_cached=False,
            vram_budget_mib=int(vram_budget_mib),
            ram_budget_mib=int(ram_budget_mib),
            metadata={**dims, "models": ["video_vae_dec", "audio_vae_dec"]},
        ),
    )
    prefetch = build_prefetch_vbars_config(
        enabled=prefetch_dynamic_vbars,
        vram_ceiling_mib=vram_budget_mib,
        ram_ceiling_mib=ram_budget_mib,
    )
    return StagePlan(cache_key=cache_key, stages=stages, prefetch_config=prefetch)


def probe_gpu_memory(*, timeout_s: float = 5.0) -> dict[str, Any]:
    """Probe GPU VRAM via `nvidia-smi` without importing torch."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() == "-1":
        return {
            "ok": False,
            "reason": "cuda_disabled_by_env",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "ok": False,
            "reason": f"nvidia_smi_error:{type(exc).__name__}",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    if res.returncode != 0 or not res.stdout.strip():
        return {
            "ok": False,
            "reason": f"nvidia_smi_rc_{res.returncode}",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return {
            "ok": False,
            "reason": "nvidia_smi_parse_error",
            "name": "",
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }
    try:
        return {
            "ok": True,
            "reason": "",
            "name": parts[0],
            "total_mib": float(parts[1]),
            "used_mib": float(parts[2]),
            "free_mib": float(parts[3]),
        }
    except ValueError:
        return {
            "ok": False,
            "reason": "nvidia_smi_non_numeric",
            "name": parts[0],
            "total_mib": None,
            "used_mib": None,
            "free_mib": None,
        }


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def probe_host_ram() -> dict[str, Any]:
    """Probe physical host RAM via stdlib (Windows GlobalMemoryStatusEx / Linux /proc/meminfo)."""
    if sys.platform == "win32":
        try:
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mib = stat.ullTotalPhys / (1024.0 * 1024.0)
                avail_mib = stat.ullAvailPhys / (1024.0 * 1024.0)
                used_mib = total_mib - avail_mib
                return {
                    "ok": True,
                    "total_mib": round(total_mib, 2),
                    "available_mib": round(avail_mib, 2),
                    "used_mib": round(used_mib, 2),
                    "percent_used": round((used_mib / total_mib) * 100.0, 2) if total_mib > 0 else 0.0,
                }
        except Exception:
            pass
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                vals[parts[0].rstrip(":")] = int(parts[1])
        total_kb = vals.get("MemTotal", 0)
        avail_kb = vals.get("MemAvailable", vals.get("MemFree", 0))
        if total_kb > 0:
            total_mib = total_kb / 1024.0
            avail_mib = avail_kb / 1024.0
            used_mib = total_mib - avail_mib
            return {
                "ok": True,
                "total_mib": round(total_mib, 2),
                "available_mib": round(avail_mib, 2),
                "used_mib": round(used_mib, 2),
                "percent_used": round((used_mib / total_mib) * 100.0, 2),
            }
    return {
        "ok": False,
        "total_mib": None,
        "available_mib": None,
        "used_mib": None,
        "percent_used": None,
    }


def free_comfy_memory(
    comfy_url: str,
    *,
    unload_models: bool = True,
    free_memory: bool = True,
    timeout_s: float = 15.0,
) -> bool:
    """Invoke ComfyUI `POST /free` barrier to unload weights & clear VRAM caches."""
    url = comfy_url.rstrip("/") + "/free"
    body = json.dumps(
        {"unload_models": bool(unload_models), "free_memory": bool(free_memory)},
        allow_nan=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return 200 <= int(resp.status) < 300
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


class MemoryTelemetrySampler:
    """Background daemon sampler tracking peak GPU VRAM and host RAM usage."""

    def __init__(self, interval_s: float = 1.0) -> None:
        self.interval_s = max(0.1, float(interval_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.vram_peak_mib: float | None = None
        self.ram_peak_mib: float | None = None
        self.samples: list[dict[str, Any]] = []

    def _sample_once(self) -> None:
        gpu = probe_gpu_memory()
        ram = probe_host_ram()
        v_used = gpu["used_mib"] if gpu.get("ok") else None
        r_used = ram["used_mib"] if ram.get("ok") else None
        if v_used is not None:
            self.vram_peak_mib = v_used if self.vram_peak_mib is None else max(self.vram_peak_mib, v_used)
        if r_used is not None:
            self.ram_peak_mib = r_used if self.ram_peak_mib is None else max(self.ram_peak_mib, r_used)
        self.samples.append({
            "t_s": round(time.monotonic(), 3),
            "vram_used_mib": v_used,
            "vram_free_mib": gpu["free_mib"] if gpu.get("ok") else None,
            "ram_used_mib": r_used,
            "ram_available_mib": ram["available_mib"] if ram.get("ok") else None,
        })

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.interval_s)

    def start(self) -> "MemoryTelemetrySampler":
        self._stop.clear()
        self._sample_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(2.0, self.interval_s * 2.0))
        self._sample_once()
        return self.summary()

    def summary(self) -> dict[str, Any]:
        return {
            "sample_count": len(self.samples),
            "vram_peak_mib": round(self.vram_peak_mib, 2) if self.vram_peak_mib is not None else None,
            "ram_peak_mib": round(self.ram_peak_mib, 2) if self.ram_peak_mib is not None else None,
        }

    def __enter__(self) -> "MemoryTelemetrySampler":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class SequentialStageExecutor:
    """Execute a `StagePlan` sequentially with explicit `/free` memory barriers."""

    def __init__(
        self,
        *,
        free_fn: Callable[[], bool] | None = None,
        probe_gpu_fn: Callable[[], dict[str, Any]] = probe_gpu_memory,
        probe_ram_fn: Callable[[], dict[str, Any]] = probe_host_ram,
    ) -> None:
        self._free_fn = free_fn
        self._probe_gpu = probe_gpu_fn
        self._probe_ram = probe_ram_fn

    def run(
        self,
        plan: StagePlan,
        stage_fns: dict[str, Callable[[StageSpec, dict[str, Any]], Any]],
    ) -> list[StageResult]:
        results: list[StageResult] = []
        context: dict[str, Any] = {"cache_key": plan.cache_key, "prefetch": plan.prefetch_config}
        for stage in plan.stages:
            gpu_before = self._probe_gpu()
            ram_before = self._probe_ram()
            t0 = time.monotonic()
            skipped = bool(stage.can_skip_if_cached)
            output = None
            if not skipped:
                if stage.name not in stage_fns:
                    raise KeyError(f"Missing stage executor function for {stage.name!r}")
                output = stage_fns[stage.name](stage, context)
                context[stage.name] = output
            freed = False
            if stage.free_after and self._free_fn is not None:
                freed = bool(self._free_fn())
            wall_s = round(time.monotonic() - t0, 4)
            gpu_after = self._probe_gpu()
            ram_after = self._probe_ram()
            results.append(
                StageResult(
                    name=stage.name,
                    skipped=skipped,
                    wall_s=wall_s,
                    freed_after=freed,
                    vram_before_mib=gpu_before.get("used_mib"),
                    vram_after_mib=gpu_after.get("used_mib"),
                    ram_before_mib=ram_before.get("used_mib"),
                    ram_after_mib=ram_after.get("used_mib"),
                    output=output,
                )
            )
        return results
