"""Apache-2.0 Ditto talking-head backend contract & CUDA fail-fast ONNX runner.

Pure stdlib at module load (zero top-level heavy imports). Rejects non-Apache
components in `FORBIDDEN_DITTO_MODEL_SUBSTRINGS` and fails fast with
`RuntimeError` when `CUDAExecutionProvider` is absent unless `allow_slow_cpu=True`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

FORBIDDEN_DITTO_MODEL_SUBSTRINGS: tuple[str, ...] = ("insightface_det", "det_10g", "2d106det", "libgrid_sample_3d_plugin")
DITTO_CORE_ONNX_FILES: tuple[str, ...] = (
    "appearance_extractor.onnx", "motion_extractor.onnx", "warp_network_ori.onnx", "decoder.onnx",
    "stitch_network.onnx", "lmdm_v0.4_hubert.onnx", "hubert.onnx", "blaze_face.onnx", "face_mesh.onnx",
)
DITTO_CORE_CONFIG_FILES: tuple[str, ...] = ("v0.4_hubert_cfg_pytorch.pkl",)
APACHE_2_LICENSE_ID = "Apache-2.0"
CPU_ORT_BENCHMARK_NOTE = "CPUExecutionProvider runs ~4.35 s/frame (~52 s per 1s on-2s)"


def _contains_forbidden_ditto_token(path_or_name: str | Path) -> str | None:
    low = str(path_or_name or "").lower().replace("\\", "/")
    return next((tok for tok in FORBIDDEN_DITTO_MODEL_SUBSTRINGS if tok in low), None)


def validate_ditto_model_path(path_or_name: str | Path) -> str:
    """Validate that a Ditto model path avoids forbidden non-Apache components."""
    raw = str(path_or_name or "").strip()
    if not raw:
        raise ValueError("Ditto model path must be non-empty")
    hit = _contains_forbidden_ditto_token(raw)
    if hit is not None:
        raise ValueError(f"Forbidden Ditto model component {hit!r} rejected for compliance: {raw!r}")
    return raw


def _validate_extra_loras(extra_loras: Sequence[tuple[str, float]] = ()) -> tuple[tuple[str, float], ...]:
    if isinstance(extra_loras, (str, bytes)):
        raise ValueError("extra_loras must be a sequence of (lora_name, strength) pairs, not a string")
    normalized: list[tuple[str, float]] = []
    for idx, entry in enumerate(extra_loras or ()):
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"extra_loras[{idx}] must be a (lora_name, strength) pair, got {entry!r}")
        name, raw_strength = str(entry[0] or "").strip(), entry[1]
        if not name or isinstance(raw_strength, bool) or not math.isfinite(float(raw_strength)):
            raise ValueError(f"Invalid extra_loras[{idx}]: {entry!r}")
        normalized.append((name, float(raw_strength)))
    return tuple(normalized)


def _json_safe_copy(data: Mapping[str, Any] | None) -> dict[str, Any]:
    return json.loads(json.dumps(dict(data), ensure_ascii=False, allow_nan=False)) if data else {}


def quantize_talking_frames_on_twos(frames: Any, *, hold: int = 2) -> Any:
    """Step talking-head frames onto anime on-2s (or generic on-N) cadence."""
    if isinstance(hold, bool) or not isinstance(hold, int) or hold < 1:
        raise ValueError(f"hold must be an int >= 1, got {hold!r}")
    if hasattr(frames, "shape") and hasattr(frames, "ndim"):
        n_frames = int(frames.shape[0])
        return (frames.copy() if hasattr(frames, "copy") else frames) if n_frames == 0 else frames[[(i // hold) * hold for i in range(n_frames)]]
    seq = list(frames)
    return [seq[(i // hold) * hold] for i in range(len(seq))] if seq else []


def require_cuda_onnx_providers(available_providers: Sequence[str], *, allow_slow_cpu: bool = False) -> list[str]:
    """Fail fast if `CUDAExecutionProvider` is absent unless `allow_slow_cpu=True`."""
    provs = [str(p) for p in (available_providers or ())]
    if "CUDAExecutionProvider" in provs:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CPUExecutionProvider" in provs else ["CUDAExecutionProvider"]
    if allow_slow_cpu:
        return ["CPUExecutionProvider"] if "CPUExecutionProvider" in provs else provs
    raise RuntimeError(
        f"Ditto ONNX requires CUDAExecutionProvider (found {provs or ['<none>']}); "
        f"{CPU_ORT_BENCHMARK_NOTE}. Use DittoPyTorchCudaContract, InfiniteTalk, or pass allow_slow_cpu=True explicitly."
    )


@dataclass(frozen=True)
class TalkingActingRequest:
    """Structured talking/acting request shared across H3, Ditto, InfiniteTalk, and Kuchipaku."""

    source_image: str = ""
    driving_audio: str = ""
    prompt: str = ""
    out_path: str | None = None
    width: int = 832
    height: int = 480
    length: int = 124
    fps: float = 24.0
    steps: int = 8
    seed: int = 42
    on_twos_hold: int = 2
    ref_images: tuple[str, ...] = ()
    ref_audios: tuple[str, ...] = ()
    frame0_image: str | None = None
    extra_loras: tuple[tuple[str, float], ...] = ()
    audio_samples: Any | None = None
    sr: int | None = None
    base_frames: Any | None = None
    mouth_cels: Mapping[str, Any] | None = None
    mouth_roi: tuple[int, int, int, int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fps_f = float(self.fps)
        if not (math.isfinite(fps_f) and fps_f > 0.0):
            raise ValueError(f"TalkingActingRequest.fps must be finite and > 0, got {self.fps!r}")
        for attr in ("on_twos_hold", "width", "height", "length", "steps"):
            val = getattr(self, attr)
            if isinstance(val, bool) or int(val) < 1:
                raise ValueError(f"{attr} must be an int >= 1, got {val!r}")
        if isinstance(self.seed, bool):
            raise ValueError("seed must be an int, not bool")
        object.__setattr__(self, "source_image", str(self.source_image or ""))
        object.__setattr__(self, "driving_audio", str(self.driving_audio or ""))
        object.__setattr__(self, "prompt", str(self.prompt or ""))
        object.__setattr__(self, "out_path", None if self.out_path is None else str(self.out_path))
        for attr in ("width", "height", "length", "steps", "seed", "on_twos_hold"):
            object.__setattr__(self, attr, int(getattr(self, attr)))
        object.__setattr__(self, "fps", fps_f)
        object.__setattr__(self, "ref_images", tuple(str(x) for x in self.ref_images))
        object.__setattr__(self, "ref_audios", tuple(str(x) for x in self.ref_audios))
        object.__setattr__(self, "frame0_image", None if self.frame0_image is None else str(self.frame0_image))
        object.__setattr__(self, "extra_loras", _validate_extra_loras(self.extra_loras))
        object.__setattr__(self, "metadata", _json_safe_copy(self.metadata))


@dataclass(frozen=True)
class TalkingActingResult:
    """Honest result returned by every talking/acting adapter."""

    backend_id: str
    license_id: str
    output_path: str | None = None
    frames: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        bid, lic = str(self.backend_id or "").strip(), str(self.license_id or "").strip()
        if not bid or not lic:
            raise ValueError("TalkingActingResult.backend_id and license_id must be non-empty")
        object.__setattr__(self, "backend_id", bid)
        object.__setattr__(self, "license_id", lic)
        object.__setattr__(self, "output_path", None if self.output_path is None else str(self.output_path))
        object.__setattr__(self, "metadata", _json_safe_copy(self.metadata))
        object.__setattr__(self, "warnings", tuple(str(w) for w in self.warnings))

    def to_dict(self) -> dict[str, Any]:
        payload = {"backend_id": self.backend_id, "license_id": self.license_id, "output_path": self.output_path, "has_frames": self.frames is not None, "metadata": dict(self.metadata), "warnings": list(self.warnings)}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


@runtime_checkable
class TalkingActingBackendProtocol(Protocol):
    """Typed contract implemented by talking/acting adapters."""

    @property
    def backend_id(self) -> str: ...
    @property
    def license_id(self) -> str: ...
    def run(self, request: TalkingActingRequest, *, dry_run: bool = True) -> TalkingActingResult: ...


@dataclass(frozen=True)
class DittoPyTorchCudaContract:
    """Apache-2.0 Ditto PyTorch CUDA backend contract (avoids ORT CUDA DLL skew)."""

    license_id: str = APACHE_2_LICENSE_ID
    runtime_stack: str = "pytorch_cuda"
    min_vram_gb: float = 4.0
    preferred_dtype: str = "fp16"
    excluded_substrings: tuple[str, ...] = FORBIDDEN_DITTO_MODEL_SUBSTRINGS
    detector_replacement_note: str = "Use clean Apache-2.0 BlazeFace/MediaPipe or explicit face crop."

    def probe_cuda(self) -> dict[str, Any]:
        """Lazily probe PyTorch CUDA availability without top-level `torch` import."""
        try:
            import torch

            avail = bool(torch.cuda.is_available())
            report = {"available": avail, "device_name": str(torch.cuda.get_device_name(0)) if avail else "", "cuda_version": str(getattr(torch.version, "cuda", "") or ""), "error": ""}
        except Exception as exc:
            report = {"available": False, "device_name": "", "cuda_version": "", "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        return report

    def to_dict(self) -> dict[str, Any]:
        payload = {"license_id": self.license_id, "runtime_stack": self.runtime_stack, "min_vram_gb": self.min_vram_gb, "preferred_dtype": self.preferred_dtype, "excluded_substrings": list(self.excluded_substrings), "detector_replacement_note": self.detector_replacement_note}
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def discover_local_ditto_models(search_dirs: Sequence[str | Path] | None = None) -> dict[str, Any]:
    """Discover clean Apache-2.0 Ditto ONNX core files, excluding forbidden entries."""
    dirs = [Path(d) for d in search_dirs if str(d or "").strip()] if search_dirs is not None else ([Path(os.environ["KOMA_DITTO_MODEL_DIR"].strip())] if os.environ.get("KOMA_DITTO_MODEL_DIR", "").strip() else [])
    onnx_map: dict[str, str] = {}
    config_map: dict[str, str] = {}
    excluded: list[str] = []
    for root in dirs:
        if not root.exists():
            continue
        for fp in ([root] if root.is_file() else sorted(root.rglob("*"))):
            if not fp.is_file():
                continue
            low = fp.name.lower()
            if not (low.endswith(".onnx") or low.endswith(".pkl") or low.endswith(".so")):
                continue
            if _contains_forbidden_ditto_token(fp) is not None:
                excluded.append(fp.name)
            elif low.endswith(".onnx"):
                onnx_map.setdefault(fp.name, str(fp))
            elif low.endswith(".pkl"):
                config_map.setdefault(fp.name, str(fp))
    onnx_s = {k: onnx_map[k] for k in sorted(onnx_map)}
    cfg_s = {k: config_map[k] for k in sorted(config_map)}
    missing = [n for n in DITTO_CORE_ONNX_FILES if n.lower() not in {k.lower() for k in onnx_s}]
    excl_s = sorted(set(excluded))
    report = {
        "found": bool(onnx_s or cfg_s), "license_id": APACHE_2_LICENSE_ID, "search_dirs": [str(d) for d in dirs],
        "models": {**onnx_s, **cfg_s}, "onnx_files": list(onnx_s.values()), "config_files": list(cfg_s.values()),
        "missing_core_onnx": missing, "core_ready": not missing, "excluded_forbidden_count": len(excl_s),
        "excluded_forbidden_names": excl_s,
    }
    json.dumps(report, ensure_ascii=False, allow_nan=False)
    return report


class DittoTalkingHeadAdapter:
    """Apache-2.0 Ditto-TalkingHead adapter with fail-fast CUDA enforcement."""

    def __init__(
        self, *, search_dirs: Sequence[str | Path] | None = None,
        model_paths: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
        providers: Sequence[str] | None = None, allow_slow_cpu: bool = False,
    ) -> None:
        self._search_dirs = tuple(Path(d) for d in (search_dirs or ())) if search_dirs is not None else None
        self._providers = tuple(str(p) for p in providers) if providers is not None else None
        self._allow_slow_cpu = bool(allow_slow_cpu)
        self._explicit_model_paths = self._validate_model_paths(model_paths) if model_paths is not None else None
        self.pytorch_cuda_contract = DittoPyTorchCudaContract()

    @staticmethod
    def _validate_model_paths(model_paths: Mapping[str, str | Path] | Sequence[str | Path]) -> dict[str, str]:
        if isinstance(model_paths, Mapping):
            out: dict[str, str] = {}
            for k, v in sorted(model_paths.items(), key=lambda kv: str(kv[0])):
                validate_ditto_model_path(k)
                out[str(k)] = validate_ditto_model_path(v)
            return out
        if isinstance(model_paths, (str, bytes)):
            raise ValueError("model_paths must be a mapping or sequence of paths, not a bare string")
        return {Path(c).name: c for c in (validate_ditto_model_path(r) for r in model_paths)}

    @property
    def backend_id(self) -> str:
        return "ditto_talkinghead"

    @property
    def license_id(self) -> str:
        return APACHE_2_LICENSE_ID

    @property
    def is_apache_only_compatible(self) -> bool:
        return True

    discover_local_ditto_models = staticmethod(discover_local_ditto_models)
    quantize_talking_frames_on_twos = staticmethod(quantize_talking_frames_on_twos)

    @staticmethod
    def probe_onnxruntime() -> dict[str, Any]:
        """Lazily probe `onnxruntime` availability and providers."""
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            report = {"available": True, "version": str(getattr(ort, "__version__", "")), "providers": [str(p) for p in ort.get_available_providers()], "error": ""}
        except Exception as exc:
            report = {"available": False, "version": "", "providers": [], "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        return report

    def create_onnx_session(self, model_path: str | Path, *, allow_slow_cpu: bool | None = None) -> Any:
        """Create a compliance-checked ONNX session failing fast when CUDA is absent."""
        clean_path = validate_ditto_model_path(model_path)
        import onnxruntime as ort  # type: ignore[import-not-found]
        chosen = require_cuda_onnx_providers(ort.get_available_providers(), allow_slow_cpu=self._allow_slow_cpu if allow_slow_cpu is None else bool(allow_slow_cpu))
        return ort.InferenceSession(clean_path, providers=chosen)

    def build_ditto_inference_plan(
        self, request: TalkingActingRequest | None = None, *, source_image: str | Path | None = None,
        driving_audio: str | Path | None = None, model_paths: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
        search_dirs: Sequence[str | Path] | None = None, fps: float | None = None, on_twos_hold: int | None = None,
        providers: Sequence[str] | None = None, seed: int | None = None,
    ) -> dict[str, Any]:
        """Build a clean-room Apache-2.0 Ditto inference plan (strict JSON)."""
        eff_src = str(source_image if source_image is not None else (request.source_image if request else ""))
        eff_aud = str(driving_audio if driving_audio is not None else (request.driving_audio if request else ""))
        eff_fps = float(fps if fps is not None else (request.fps if request else 24.0))
        eff_hold = int(on_twos_hold if on_twos_hold is not None else (request.on_twos_hold if request else 2))
        eff_seed = int(seed if seed is not None else (request.seed if request else 42))
        if not (math.isfinite(eff_fps) and eff_fps > 0.0) or eff_hold < 1:
            raise ValueError(f"Invalid fps={eff_fps!r} or on_twos_hold={eff_hold!r}")
        warnings: list[str] = []
        if model_paths is not None or self._explicit_model_paths is not None:
            resolved = self._validate_model_paths(model_paths) if model_paths is not None else dict(self._explicit_model_paths or {})
            present = {Path(k).name.lower() for k in resolved} | {Path(v).name.lower() for v in resolved.values()}
            missing = [n for n in DITTO_CORE_ONNX_FILES if n.lower() not in present]
            excl_n = 0
        else:
            disc = discover_local_ditto_models(search_dirs=search_dirs if search_dirs is not None else self._search_dirs)
            resolved, missing, excl_n = dict(disc["models"]), list(disc["missing_core_onnx"]), int(disc["excluded_forbidden_count"])
            if excl_n:
                warnings.append(f"Excluded {excl_n} forbidden non-Apache Ditto files during discovery.")
        if missing:
            warnings.append(f"Missing {len(missing)} core Apache-2.0 Ditto ONNX files.")
        eff_provs = list(providers if providers is not None else (self._providers if self._providers is not None else ("CUDAExecutionProvider", "CPUExecutionProvider")))
        plan = {
            "backend_id": self.backend_id, "license_id": self.license_id, "apache_only_compatible": True,
            "status": "plan_ready" if not missing else "plan_missing_models", "source_image": eff_src,
            "driving_audio": eff_aud, "fps": eff_fps, "on_twos_hold": eff_hold, "effective_fps": round(eff_fps / float(eff_hold), 4),
            "seed": eff_seed, "providers": eff_provs, "pytorch_cuda_contract": self.pytorch_cuda_contract.to_dict(),
            "models": resolved, "missing_core_onnx": missing, "excluded_forbidden_count": excl_n,
            "forbidden_substrings_excluded": list(FORBIDDEN_DITTO_MODEL_SUBSTRINGS),
            "execution_stages": [*DITTO_CORE_ONNX_FILES, f"quantize_talking_frames_on_twos(hold={eff_hold})"], "warnings": warnings,
        }
        json.dumps(plan, ensure_ascii=False, allow_nan=False)
        return plan

    def run(self, request: TalkingActingRequest, *, dry_run: bool = True, allow_slow_cpu: bool | None = None, backend_mode: str = "onnx") -> TalkingActingResult:
        eff_allow_cpu = self._allow_slow_cpu if allow_slow_cpu is None else bool(allow_slow_cpu)
        mode_key = str(backend_mode or "onnx").strip().lower()
        if mode_key not in ("onnx", "pytorch_cuda"):
            raise ValueError(f"backend_mode must be 'onnx' or 'pytorch_cuda', got {backend_mode!r}")
        plan = self.build_ditto_inference_plan(request)
        warnings = list(plan.get("warnings") or ())
        metadata: dict[str, Any] = {"plan": plan, "status": plan["status"], "backend_mode": mode_key}
        if not dry_run:
            if mode_key == "pytorch_cuda":
                cuda_info = self.pytorch_cuda_contract.probe_cuda()
                metadata["pytorch_cuda"] = cuda_info
                if not cuda_info["available"] and not eff_allow_cpu:
                    raise RuntimeError(f"Ditto PyTorch CUDA backend requires an active CUDA device ({cuda_info.get('error') or 'cuda_unavailable'}). Pass allow_slow_cpu=True to bypass.")
            else:
                ort_info = self.probe_onnxruntime()
                metadata["onnxruntime"] = ort_info
                if not ort_info["available"]:
                    raise RuntimeError(f"onnxruntime is unavailable for Ditto ONNX execution ({ort_info.get('error') or 'missing_onnxruntime'}).")
                chosen = require_cuda_onnx_providers(ort_info["providers"], allow_slow_cpu=eff_allow_cpu)
                metadata["selected_providers"] = chosen
                if "CUDAExecutionProvider" not in chosen:
                    warnings.append(f"Running Ditto on slow CPU fallback by explicit opt-in ({CPU_ORT_BENCHMARK_NOTE}).")
        result = TalkingActingResult(backend_id=self.backend_id, license_id=self.license_id, output_path=request.out_path, frames=None, metadata=metadata, warnings=tuple(warnings))
        json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False)
        return result
