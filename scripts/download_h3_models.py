"""Multi-threaded HTTPS Range resumable downloader for the MiniMax-H3 1A stack.

Downloads strictly verified model weights into a ComfyUI ``models/`` root using
only Python stdlib HTTP Range requests (never ``hf_xet``), validates GGUF and
Safetensors headers plus SHA-256 digests, enforces a minimum free disk floor,
and emits a strict RFC-8259 JSON manifest using relative POSIX paths only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import struct
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_USER_AGENT = "video-studio-h3-downloader/1.0"
DEFAULT_CHUNK_BYTES = 16 * 1024 * 1024
DEFAULT_WORKERS = 8
DEFAULT_MIN_FREE_GIB = 115.0
HASH_BUFFER_BYTES = 16 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
RE_RESOLVE_HTTP_CODES = frozenset({401, 403})
GIB = 1024 ** 3


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    role: str
    relative_path: str
    repo_id: str
    repo_filename: str
    url: str
    expected_bytes: int
    expected_sha256: str | None
    fmt: str
    loader_node: str
    license_name: str
    optional_loader_node: str | None = None
    loader_args: dict[str, Any] = field(default_factory=dict)
    expected_tensor_count: int | None = None
    required_keys: tuple[str, ...] = ()
    required_shapes: dict[str, list[int]] = field(default_factory=dict)
    architecture_note: str = ""
    subdir: str = ""
    local_only: bool = False


H3_STACK_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="dit_ref2va_pruned_q4_k",
        role="diffusion_model",
        relative_path="diffusion_models/minimax_h3_ref2va_pruned-Q4_K.gguf",
        repo_id="unsloth/MiniMax-H3-GGUF",
        repo_filename="minimax_h3_ref2va_pruned-Q4_K.gguf",
        url="https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main/minimax_h3_ref2va_pruned-Q4_K.gguf",
        expected_bytes=11_381_096_544,
        expected_sha256="2fa5840021cf6967843eaeefde9aaa277e540de02986d5ee3d5b0e6a7a8c9dec",
        fmt="gguf",
        loader_node="UnetLoaderGGUFDynamicVRAM",
        optional_loader_node="UnetLoaderGGUF",
        loader_args={"unet_name": "minimax_h3_ref2va_pruned-Q4_K.gguf"},
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=532,
        required_keys=(
            "video_patch_proj.weight",
            "audio_patch_proj.weight",
            "blocks.0.attn.qkv_proj.weight",
            "final_layer.video_out.weight",
            "adaln_t_table",
        ),
        architecture_note=(
            "Pruned Ref2VA DiT (532 tensors: Q4_K=209, BF16=211, F16=102, F32=10). "
            "n_kv=0 triggers sd.cpp compat mode in ComfyUI-GGUF loader.py and matches "
            "ModelMinimaxH3.keys_detect in tools/convert.py. Default loader upgraded to "
            "UnetLoaderGGUFDynamicVRAM to cut peak RAM from W6-001 99.3%."
        ),
        subdir="diffusion_models",
    ),
    ModelSpec(
        model_id="text_encoder_qwen3vl_32b_nvfp4_awq",
        role="text_vision_encoder",
        relative_path="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        url="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        expected_bytes=15_687_142_551,
        expected_sha256="35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
        fmt="safetensors",
        loader_node="CLIPLoader",
        loader_args={
            "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            "type": "minimax",
            "device": "default",
        },
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=2054,
        required_keys=(
            "visual.deepstack_merger_list.0.norm.weight",
            "visual.patch_embed.proj.weight",
            "model.layers.49.self_attn.q_proj.weight",
        ),
        architecture_note=(
            "Official Comfy-Org Qwen3-VL-32B truncated to 50 LM layers (0..49) with "
            "embedded 351-tensor vision tower under visual.* for Ref2VA <Picture i>. "
            "NVFP4 AWQ supported natively via comfy-kitchen."
        ),
    ),
    ModelSpec(
        model_id="video_vae_int8_convrot",
        role="video_vae",
        relative_path="vae/minimax_h3_video_vae_int8_convrot.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="vae/minimax_h3_video_vae_int8_convrot.safetensors",
        url="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors",
        expected_bytes=2_811_065_184,
        expected_sha256="52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
        fmt="safetensors",
        loader_node="VAELoader",
        loader_args={"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"},
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=850,
        required_keys=(
            "decoder.transformer_blocks.0.scale1",
            "encoder.down.5.block.0.conv1.weight",
        ),
        architecture_note=(
            "MiniMax-H3 24-ch video VAE with INT8 ConvRot quantized decoder; "
            "loaded via native VAELoader using ComfyUI mixed_precision_ops."
        ),
    ),
    ModelSpec(
        model_id="audio_vae_fp32",
        role="audio_vae",
        relative_path="vae/minimax_h3_audio_vae_fp32.safetensors",
        repo_id="Comfy-Org/MiniMax-H3",
        repo_filename="vae/minimax_h3_audio_vae_fp32.safetensors",
        url="https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors",
        expected_bytes=605_254_808,
        expected_sha256="8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48",
        fmt="safetensors",
        loader_node="VAELoader",
        loader_args={"vae_name": "minimax_h3_audio_vae_fp32.safetensors"},
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=917,
        required_keys=("pre_block.attn.zero_k_bias",),
        architecture_note=(
            "MiniMax-H3 32 kHz stereo audio VAE (DAC encoder + BigVGAN decoder, FP32); "
            "loaded via native VAELoader."
        ),
    ),
    ModelSpec(
        model_id="lora_ref2v_turbo_4step_v1_0",
        role="turbo_lora_4step",
        relative_path="loras/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        repo_id="lightx2v/Minimax-h3-Turbo",
        repo_filename="minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        url="https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
        expected_bytes=1_956_193_000,
        expected_sha256="b4da466e43588004097dfbcde245ccc439c34a26bc997cb76a0b53a1d549ea0d",
        fmt="safetensors",
        loader_node="LoraLoaderModelOnly",
        loader_args={
            "lora_name": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            "strength_model": 1.0,
        },
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=624,
        required_keys=(
            "diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
            "diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
            "diffusion_model.blocks.0.attn.out_proj.alpha",
        ),
        architecture_note="LightX2V Ref2VA 4-step 768p Turbo LoRA (ComfyUI BF16 key layout).",
    ),
    ModelSpec(
        model_id="lora_ref2v_turbo_8step_v1_1",
        role="turbo_lora_8step",
        relative_path="loras/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        repo_id="lightx2v/Minimax-h3-Turbo",
        repo_filename="minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        url="https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
        expected_bytes=1_956_193_000,
        expected_sha256="e56863a7524e0300729cbb7b64cc8b548d90698c1abbf7d83898b0122fbe1e81",
        fmt="safetensors",
        loader_node="LoraLoaderModelOnly",
        loader_args={
            "lora_name": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
            "strength_model": 1.0,
        },
        license_name="MiniMax-H3-Community-License",
        expected_tensor_count=624,
        required_keys=(
            "diffusion_model.blocks.0.attn.out_proj.lora_A.weight",
            "diffusion_model.blocks.0.attn.out_proj.lora_B.weight",
            "diffusion_model.blocks.0.attn.out_proj.alpha",
        ),
        architecture_note="LightX2V Ref2VA 8-step v1.1 768p Turbo LoRA (ComfyUI BF16 key layout).",
    ),
    ModelSpec(
        model_id="preview_taeh3",
        role="preview_vae_approx",
        relative_path="vae_approx/taeh3.safetensors",
        repo_id="madebyollin/taehv",
        repo_filename="safetensors/taeh3.safetensors",
        url="https://github.com/madebyollin/taehv/raw/62f7591f59dfbb4c3c02b7a621d180a9eeaba26c/safetensors/taeh3.safetensors",
        expected_bytes=22_709_752,
        expected_sha256=None,
        fmt="safetensors",
        loader_node="TAEHVPreviewerImpl",
        optional_loader_node="VAELoader",
        loader_args={"vae_approx_name": "taeh3.safetensors"},
        license_name="MIT",
        expected_tensor_count=128,
        required_keys=("decoder.22.bias",),
        required_shapes={"decoder.22.bias": [12]},
        architecture_note=(
            "24-ch MiniMax-H3 TAEHV preview decoder (decoder.22.bias F16 shape [12]); "
            "matches comfy/sd.py TAEHV branch and latent_preview.py VIDEO_TAES."
        ),
        subdir="vae_approx",
    ),
)

SEEDVR2_STACK_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="seedvr2_dit",
        role="video_upscaler_dit",
        relative_path="diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        repo_id="Comfy-Org/SeedVR2",
        repo_filename="diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_3b_int8_convrot.safetensors",
        expected_bytes=3_458_259_704,
        expected_sha256="c3dec8bcc5916843a8a858572970597462e1f2dc598d6dfd818f6cd40f53a157",
        fmt="safetensors",
        loader_node="UNETLoader",
        loader_args={
            "unet_name": "seedvr2_3b_int8_convrot.safetensors",
            "weight_dtype": "default",
        },
        license_name="Apache-2.0",
        expected_tensor_count=1057,
        required_keys=(
            "blocks.31.mlp.all.proj_in_gate.weight",
            "positive_conditioning",
            "negative_conditioning",
        ),
        architecture_note=(
            "Official Comfy-Org SeedVR2-3B INT8 ConvRot NaDiT (1,057 tensors, comfy_quant "
            "mixed precision). Matches model_detection.py blocks.31.mlp.all.proj_in_gate.weight "
            "and native comfy_extras/nodes_seedvr.py (GGUF unsupported by ComfyUI-GGUF IMG_ARCH_LIST)."
        ),
        subdir="diffusion_models",
    ),
    ModelSpec(
        model_id="seedvr2_vae",
        role="video_upscaler_vae",
        relative_path="vae/seedvr2_ema_vae_fp16.safetensors",
        repo_id="Comfy-Org/SeedVR2",
        repo_filename="vae/seedvr2_ema_vae_fp16.safetensors",
        url="https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/seedvr2_ema_vae_fp16.safetensors",
        expected_bytes=501_324_814,
        expected_sha256="20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1",
        fmt="safetensors",
        loader_node="VAELoader",
        loader_args={"vae_name": "seedvr2_ema_vae_fp16.safetensors"},
        license_name="Apache-2.0",
        expected_tensor_count=250,
        required_keys=("decoder.up_blocks.2.upsamplers.0.upscale_conv.weight",),
        architecture_note=(
            "SeedVR2 EMA video VAE (FP16, 250 tensors, tiled VideoAutoencoderKLWrapper). "
            "Matches comfy/sd.py:596."
        ),
        subdir="vae",
    ),
    ModelSpec(
        model_id="real_cugan_2x",
        role="fast_upscaler_model",
        relative_path="upscale_models/2xHFA2kReal-CUGAN.safetensors",
        repo_id="local_preinstalled",
        repo_filename="upscale_models/2xHFA2kReal-CUGAN.safetensors",
        url="",
        expected_bytes=2_574_708,
        expected_sha256="d89f667697409024b085f327d74e8d52e56950997d53c1ccd09c55b89dd57c71",
        fmt="safetensors",
        loader_node="UpscaleModelLoader",
        loader_args={"model_name": "2xHFA2kReal-CUGAN.safetensors"},
        license_name="MIT",
        expected_tensor_count=60,
        required_keys=(),
        architecture_note=(
            "Pre-installed 2x Real-CUGAN anime super-resolution model (60 tensors) "
            "used for tiled 2-pass 4K-Fast upscaling."
        ),
        subdir="upscale_models",
        local_only=True,
    ),
)

ALL_STACK_SPECS: tuple[ModelSpec, ...] = H3_STACK_SPECS + SEEDVR2_STACK_SPECS

REJECTED_ALTERNATIVES: tuple[dict[str, str], ...] = (
    {
        "repo_id": "unsloth/MiniMax-H3-GGUF",
        "repo_filename": "qwen3vl_32b_minimax_h3-Q2_K_M.gguf",
        "reason": (
            "Although it embeds 351 visual.* tensors, its GGUF header has n_kv=0 "
            "(general.architecture=None), which ComfyUI-GGUF loader.py rejects with "
            "ValueError for text encoders."
        ),
    },
    {
        "repo_id": "Abiray/MiniMax-H3-Pruned-GGUF",
        "repo_filename": "MiniMax-H3-Ref2VA-Pruned-Q4_K_M.gguf",
        "reason": (
            "GGUF header declares general.architecture='wan' instead of 'minimax_h3'; "
            "unsloth Q4_K (sd.cpp detect_arch -> ModelMinimaxH3) is cleaner."
        ),
    },
    {
        "repo_id": "cmeka/SeedVR2-GGUF",
        "repo_filename": "seedvr2_ema_3b-Q4_K_M.gguf",
        "reason": (
            "ComfyUI-GGUF loader.py IMG_ARCH_LIST does not include 'seedvr' / NaDiT; "
            "native Comfy-Org/SeedVR2 seedvr2_3b_int8_convrot.safetensors uses UNETLoader directly."
        ),
    },
)


def _read_gguf_string(fh: Any) -> str:
    raw_len = fh.read(8)
    if len(raw_len) != 8:
        raise ValueError("Truncated GGUF string length")
    (length,) = struct.unpack("<Q", raw_len)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    data = fh.read(length)
    if len(data) != length:
        raise ValueError("Truncated GGUF string payload")
    return data.decode("utf-8", errors="replace")


def _skip_gguf_value(fh: Any, vtype: int) -> Any:
    fixed = {0: (1, "<B"), 1: (1, "<b"), 2: (2, "<H"), 3: (2, "<h"), 4: (4, "<I"),
             5: (4, "<i"), 6: (4, "<f"), 7: (1, "<?"), 10: (8, "<Q"), 11: (8, "<q"), 12: (8, "<d")}
    if vtype in fixed:
        nbytes, fmt = fixed[vtype]
        raw = fh.read(nbytes)
        if len(raw) != nbytes:
            raise ValueError(f"Truncated GGUF scalar (type={vtype})")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_gguf_string(fh)
    if vtype == 9:
        raw_hdr = fh.read(12)
        if len(raw_hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        etype, count = struct.unpack("<IQ", raw_hdr)
        if etype in fixed:
            nbytes, _ = fixed[etype]
            fh.seek(count * nbytes, os.SEEK_CUR)
            return f"array[{count}]"
        for _ in range(count):
            _skip_gguf_value(fh, etype)
        return f"array[{count}]"
    raise ValueError(f"Unknown GGUF value type: {vtype}")


def verify_gguf(path: Path, spec: ModelSpec) -> dict[str, Any]:
    file_size = path.stat().st_size
    with path.open("rb") as fh:
        hdr = fh.read(24)
        if len(hdr) != 24:
            raise ValueError(f"Truncated GGUF header: {path.name}")
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", hdr)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path.name}")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path.name}")
        kv_preview: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(fh)
            raw_vt = fh.read(4)
            if len(raw_vt) != 4:
                raise ValueError("Truncated GGUF KV type")
            (vtype,) = struct.unpack("<I", raw_vt)
            val = _skip_gguf_value(fh, vtype)
            if key in {"general.architecture", "general.type", "general.name"}:
                kv_preview[key] = val
        tensor_names: set[str] = set()
        qtype_counts: dict[str, int] = {}
        for _ in range(tensor_count):
            name = _read_gguf_string(fh)
            raw_nd = fh.read(4)
            if len(raw_nd) != 4:
                raise ValueError("Truncated GGUF tensor ndim")
            (ndim,) = struct.unpack("<I", raw_nd)
            if ndim > 8:
                raise ValueError(f"Invalid tensor ndim {ndim} for {name}")
            fh.seek(8 * ndim, os.SEEK_CUR)
            raw_qt = fh.read(12)
            if len(raw_qt) != 12:
                raise ValueError("Truncated GGUF tensor metadata")
            ttype, _offset = struct.unpack("<IQ", raw_qt)
            tensor_names.add(name)
            qtype_counts[str(ttype)] = qtype_counts.get(str(ttype), 0) + 1
        header_end = fh.tell()
    if header_end >= file_size:
        raise ValueError(f"GGUF header extends past EOF: {header_end} >= {file_size}")
    if spec.expected_tensor_count is not None and tensor_count != spec.expected_tensor_count:
        raise ValueError(
            f"GGUF tensor count mismatch for {path.name}: {tensor_count} != {spec.expected_tensor_count}"
        )
    missing = [k for k in spec.required_keys if k not in tensor_names]
    if missing:
        raise ValueError(f"GGUF missing required keys in {path.name}: {missing}")
    visual_count = sum(1 for k in tensor_names if "visual" in k or "deepstack" in k)
    return {
        "format": "gguf",
        "gguf_version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "kv_preview": kv_preview,
        "qtype_id_counts": qtype_counts,
        "visual_tensor_count": visual_count,
        "required_keys_present": list(spec.required_keys),
    }


def verify_safetensors(path: Path, spec: ModelSpec) -> dict[str, Any]:
    file_size = path.stat().st_size
    if file_size < 16:
        raise ValueError(f"Safetensors file too small: {path.name}")
    with path.open("rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        if header_len < 2 or header_len > MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header_len {header_len} in {path.name}")
        if 8 + header_len > file_size:
            raise ValueError(f"Truncated safetensors header in {path.name}")
        header_raw = fh.read(header_len)
    header = json.loads(
        header_raw.decode("utf-8"),
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 token: {c}")),
    )
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path.name}")
    metadata = header.pop("__metadata__", {})
    tensor_count = len(header)
    if tensor_count == 0:
        raise ValueError(f"Empty safetensors header in {path.name}")
    data_start = 8 + header_len
    max_end = 0
    visual_count = 0
    for key, info in header.items():
        if not isinstance(info, dict) or "data_offsets" not in info or "shape" not in info:
            raise ValueError(f"Malformed tensor entry {key!r} in {path.name}")
        start_off, end_off = info["data_offsets"]
        if start_off < 0 or end_off < start_off:
            raise ValueError(f"Invalid data_offsets for {key!r} in {path.name}")
        if end_off > max_end:
            max_end = end_off
        if key.startswith("visual.") or "model.visual." in key:
            visual_count += 1
    if data_start + max_end != file_size:
        raise ValueError(
            f"Safetensors payload size mismatch in {path.name}: "
            f"{data_start + max_end} != {file_size}"
        )
    if spec.expected_tensor_count is not None and tensor_count != spec.expected_tensor_count:
        raise ValueError(
            f"Safetensors tensor count mismatch for {path.name}: "
            f"{tensor_count} != {spec.expected_tensor_count}"
        )
    missing = [k for k in spec.required_keys if k not in header]
    if missing:
        raise ValueError(f"Safetensors missing required keys in {path.name}: {missing}")
    shape_checks: dict[str, list[int]] = {}
    for key, exp_shape in spec.required_shapes.items():
        actual_shape = header[key].get("shape")
        if actual_shape != exp_shape:
            raise ValueError(
                f"Safetensors shape mismatch for {key} in {path.name}: "
                f"{actual_shape} != {exp_shape}"
            )
        shape_checks[key] = actual_shape
    return {
        "format": "safetensors",
        "header_bytes": header_len,
        "tensor_count": tensor_count,
        "metadata_keys": sorted(metadata.keys()) if isinstance(metadata, dict) else [],
        "visual_tensor_count": visual_count,
        "required_keys_present": list(spec.required_keys),
        "required_shapes_verified": shape_checks,
    }


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_BUFFER_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_file(path: Path, spec: ModelSpec) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing model file: {spec.relative_path}")
    actual_bytes = path.stat().st_size
    if actual_bytes != spec.expected_bytes:
        raise ValueError(
            f"Byte size mismatch for {spec.relative_path}: {actual_bytes} != {spec.expected_bytes}"
        )
    header_info = verify_gguf(path, spec) if spec.fmt == "gguf" else verify_safetensors(path, spec)
    sha256_hex = compute_sha256(path)
    if spec.expected_sha256 and sha256_hex != spec.expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {spec.relative_path}: {sha256_hex} != {spec.expected_sha256}"
        )
    return {
        "size_bytes": actual_bytes,
        "size_gib": round(actual_bytes / GIB, 4),
        "sha256": sha256_hex,
        "sha256_prefix": sha256_hex[:16],
        "sha256_matches_upstream": bool(spec.expected_sha256 and sha256_hex == spec.expected_sha256),
        "header_verification": header_info,
    }


def _resolve_direct_url(url: str) -> str:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": DEFAULT_USER_AGENT, "Range": "bytes=0-0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        _ = resp.read(1)
        return final_url


def _load_chunk_state(state_path: Path, total_size: int, chunk_bytes: int, total_chunks: int) -> set[int]:
    if not state_path.is_file():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return set()
    if (
        data.get("total_size") != total_size
        or data.get("chunk_bytes") != chunk_bytes
        or data.get("total_chunks") != total_chunks
    ):
        return set()
    done = data.get("completed_chunks", [])
    return {int(idx) for idx in done if 0 <= int(idx) < total_chunks}


def _save_chunk_state(state_path: Path, total_size: int, chunk_bytes: int, total_chunks: int, completed: set[int]) -> None:
    payload = {
        "total_size": total_size,
        "chunk_bytes": chunk_bytes,
        "total_chunks": total_chunks,
        "completed_chunks": sorted(completed),
    }
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, state_path)


def _download_chunk(
    url_box: dict[str, str],
    url_lock: threading.Lock,
    original_url: str,
    start: int,
    end: int,
    max_retries: int = 10,
) -> bytes:
    expected_len = end - start + 1
    last_err: Exception | None = None
    for attempt in range(max_retries):
        with url_lock:
            target_url = url_box["url"]
        req = urllib.request.Request(
            target_url,
            headers={
                "User-Agent": DEFAULT_USER_AGENT,
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                status = getattr(resp, "status", resp.getcode())
                if status not in (200, 206):
                    raise OSError(f"Unexpected HTTP {status} for range {start}-{end}")
                data = resp.read()
                if len(data) != expected_len:
                    raise OSError(
                        f"Short read for range {start}-{end}: got {len(data)}, expected {expected_len}"
                    )
                return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in RE_RESOLVE_HTTP_CODES:
                with url_lock:
                    try:
                        url_box["url"] = _resolve_direct_url(original_url)
                    except Exception:
                        url_box["url"] = original_url
            elif exc.code not in RETRYABLE_HTTP_CODES:
                raise
        except Exception as exc:
            last_err = exc
        backoff = min(30.0, (1.5 ** attempt)) + random.uniform(0.1, 0.9)
        time.sleep(backoff)
    raise RuntimeError(f"Failed range {start}-{end} after {max_retries} attempts: {last_err}")


def _spec_url(spec: ModelSpec, source: str) -> str:
    if source == "modelscope" and "huggingface.co/" in spec.url:
        return f"https://www.modelscope.cn/models/{spec.repo_id}/resolve/master/{spec.repo_filename}"
    return spec.url


def download_file_resumable(
    spec: ModelSpec,
    dest: Path,
    workers: int,
    chunk_bytes: int,
    source: str = "hf",
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".chunks.json")
    total_size = spec.expected_bytes
    total_chunks = (total_size + chunk_bytes - 1) // chunk_bytes
    download_url = _spec_url(spec, source)

    completed = _load_chunk_state(state_path, total_size, chunk_bytes, total_chunks)
    if not part_path.is_file() or part_path.stat().st_size != total_size:
        completed = set()
        with part_path.open("wb") as fh:
            fh.truncate(total_size)
        _save_chunk_state(state_path, total_size, chunk_bytes, total_chunks, completed)

    pending = [idx for idx in range(total_chunks) if idx not in completed]
    if not pending:
        print(f"[resume] {spec.model_id}: all {total_chunks} chunks already present", flush=True)
    else:
        url_box = {"url": _resolve_direct_url(download_url)}
        url_lock = threading.Lock()
        write_lock = threading.Lock()
        done_bytes = sum(
            min(chunk_bytes, total_size - idx * chunk_bytes) for idx in completed
        )
        session_bytes = 0
        t0 = time.monotonic()
        last_report = t0
        saved_since = 0

        print(
            f"[download] {spec.model_id} ({source}): {len(pending)}/{total_chunks} chunks remaining "
            f"({(total_size - done_bytes) / GIB:.3f} GiB, workers={workers})",
            flush=True,
        )

        with part_path.open("r+b") as out_fh:
            with ThreadPoolExecutor(max_workers=max(1, min(workers, len(pending)))) as pool:
                future_map = {}
                for idx in pending:
                    start = idx * chunk_bytes
                    end = min(total_size - 1, start + chunk_bytes - 1)
                    fut = pool.submit(_download_chunk, url_box, url_lock, download_url, start, end)
                    future_map[fut] = (idx, start, end - start + 1)

                for fut in as_completed(future_map):
                    idx, start, length = future_map[fut]
                    data = fut.result()
                    with write_lock:
                        out_fh.seek(start)
                        out_fh.write(data)
                        completed.add(idx)
                        done_bytes += length
                        session_bytes += length
                        saved_since += 1
                        now = time.monotonic()
                        if saved_since >= 4 or len(completed) == total_chunks:
                            out_fh.flush()
                            _save_chunk_state(state_path, total_size, chunk_bytes, total_chunks, completed)
                            saved_since = 0
                        if now - last_report >= 10.0 or len(completed) == total_chunks:
                            elapsed = max(0.001, now - t0)
                            pct = 100.0 * done_bytes / total_size
                            mb_s = (session_bytes / (1024 * 1024)) / elapsed if elapsed > 0 else 0.0
                            print(
                                f"  [{spec.model_id}:{source}] {pct:5.1f}% ({done_bytes / GIB:.2f}/{total_size / GIB:.2f} GiB) "
                                f"chunks={len(completed)}/{total_chunks} avg={mb_s:.2f} MiB/s",
                                flush=True,
                            )
                            last_report = now

    print(f"[verify] {spec.model_id}: checking size, header, and SHA-256...", flush=True)
    verified = verify_model_file(part_path, spec)
    os.replace(part_path, dest)
    if state_path.is_file():
        state_path.unlink()
    print(f"[ok] {spec.model_id}: verified and committed -> {spec.relative_path}", flush=True)
    return verified


def _format_bytes_fields(num_bytes: int) -> dict[str, Any]:
    return {
        "size_bytes_grouped": f"{num_bytes:_}",
        "size_bytes_hex": hex(num_bytes),
        "size_mib": round(num_bytes / (1024 * 1024), 2),
        "size_gib": round(num_bytes / GIB, 4),
    }


def _manifest_entry(spec: ModelSpec, ver: dict[str, Any]) -> dict[str, Any]:
    filename = Path(spec.relative_path).name
    subdir = spec.subdir or Path(spec.relative_path).parts[0]
    entry: dict[str, Any] = {
        "id": spec.model_id,
        "role": spec.role,
        "subdir": subdir,
        "filename": filename,
        "rel_path": spec.relative_path,
        "relative_path": spec.relative_path,
        "repo_id": spec.repo_id,
        "repo_filename": spec.repo_filename,
        "format": spec.fmt,
        "loader": spec.loader_node,
        "loader_node": spec.loader_node,
        "loader_args": spec.loader_args,
        "license": spec.license_name,
        **_format_bytes_fields(ver["size_bytes"]),
        "sha256": ver["sha256"],
        "sha256_prefix": ver["sha256_prefix"],
        "sha256_matches_upstream": ver["sha256_matches_upstream"],
        "header_verification": ver["header_verification"],
        "architecture_note": spec.architecture_note,
    }
    if spec.loader_args.get("type"):
        entry["clip_type"] = spec.loader_args["type"]
    if spec.optional_loader_node:
        entry["optional_loader_node"] = spec.optional_loader_node
    return entry


def build_manifest(
    specs: tuple[ModelSpec, ...],
    verified_map: dict[str, dict[str, Any]],
    models_root: Path,
    min_free_gib: float,
) -> dict[str, Any]:
    disk = shutil.disk_usage(models_root)
    files_out = []
    by_id: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for spec in specs:
        if spec.model_id not in verified_map:
            continue
        ver = verified_map[spec.model_id]
        total_bytes += ver["size_bytes"]
        entry = _manifest_entry(spec, ver)
        files_out.append(entry)
        by_id[spec.model_id] = entry

    role_map_spec = {
        "dit": "dit_ref2va_pruned_q4_k",
        "text_encoder": "text_encoder_qwen3vl_32b_nvfp4_awq",
        "video_vae": "video_vae_int8_convrot",
        "audio_vae": "audio_vae_fp32",
        "turbo_lora": "lora_ref2v_turbo_4step_v1_0",
        "turbo_lora_4step": "lora_ref2v_turbo_4step_v1_0",
        "turbo_lora_8step": "lora_ref2v_turbo_8step_v1_1",
        "taehv": "preview_taeh3",
        "seedvr2_dit": "seedvr2_dit",
        "seedvr2_vae": "seedvr2_vae",
        "real_cugan_2x": "real_cugan_2x",
    }
    roles_out = {
        role_key: by_id[mid]
        for role_key, mid in role_map_spec.items()
        if mid in by_id
    }

    return {
        "schema_version": "1.2",
        "stack_name": "MiniMax-H3-1A-Ref2VA-Local-8GB-Plus-4K",
        "weight_distribution": "user_fetched_upstream_only",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "transport": "stdlib_urllib_https_range_no_hf_xet",
        "paths_relative_to": "COMFYUI_MODELS_ROOT",
        **_format_bytes_fields(total_bytes),
        "total_gib": round(total_bytes / GIB, 4),
        "disk_free_gib_after": round(disk.free / GIB, 3),
        "min_free_gib_floor": min_free_gib,
        "roles": roles_out,
        "models": files_out,
        "rejected_alternatives": list(REJECTED_ALTERNATIVES),
    }


def write_strict_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and verify MiniMax-H3 1A models via HTTPS Range.")
    parser.add_argument(
        "--models-root",
        default=os.environ.get("COMFYUI_MODELS_ROOT", ""),
        help="Path to ComfyUI models/ directory (or set COMFYUI_MODELS_ROOT).",
    )
    parser.add_argument(
        "--manifest-out",
        default="config/h3_model_manifest.json",
        help="Output path for strict RFC-8259 manifest JSON.",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Parallel Range workers per file.")
    parser.add_argument("--chunk-mb", type=int, default=DEFAULT_CHUNK_BYTES // (1024 * 1024), help="Chunk size in MiB.")
    parser.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB, help="Minimum free disk floor in GiB.")
    parser.add_argument("--source", choices=("hf", "modelscope"), default="hf", help="Download mirror source.")
    parser.add_argument("--skip-manifest", action="store_true", help="Skip emitting manifest JSON (for parallel shards).")
    parser.add_argument("--include-seedvr2", action="store_true", help="Include SeedVR2-3B + EMA VAE + local Real-CUGAN in stack.")
    parser.add_argument("--seedvr2-only", action="store_true", help="Select only SeedVR2-3B + EMA VAE + local Real-CUGAN.")
    parser.add_argument("--only", action="append", default=[], help="Restrict to specific model_id(s).")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing files without downloading.")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and disk check without downloading.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.seedvr2_only:
        catalog = SEEDVR2_STACK_SPECS
    elif args.include_seedvr2 or args.only:
        catalog = ALL_STACK_SPECS
    else:
        catalog = H3_STACK_SPECS
    selected = tuple(s for s in catalog if not args.only or s.model_id in set(args.only))
    if not selected:
        print("ERROR: --only matched zero models", file=sys.stderr)
        return 2

    if args.dry_run:
        total_b = sum(s.expected_bytes for s in selected)
        summary = {
            "dry_run": True,
            "model_count": len(selected),
            "total_bytes": total_b,
            "total_gib": round(total_b / GIB, 4),
            "min_free_gib_floor": args.min_free_gib,
            "models": [
                {
                    "id": s.model_id,
                    "relative_path": s.relative_path,
                    "size_bytes": s.expected_bytes,
                    "size_gib": round(s.expected_bytes / GIB, 4),
                    "loader_node": s.loader_node,
                }
                for s in selected
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
        return 0

    if not args.models_root:
        print("ERROR: provide --models-root or set COMFYUI_MODELS_ROOT", file=sys.stderr)
        return 2
    models_root = Path(args.models_root).resolve()
    if not models_root.is_dir():
        print(f"ERROR: models root does not exist: {models_root}", file=sys.stderr)
        return 2

    chunk_bytes = max(1, args.chunk_mb) * 1024 * 1024
    need_bytes = 0
    for spec in selected:
        dest = models_root / Path(spec.relative_path)
        if not (dest.is_file() and dest.stat().st_size == spec.expected_bytes):
            need_bytes += spec.expected_bytes
    free_before = shutil.disk_usage(models_root).free
    if not args.verify_only:
        projected_free_gib = (free_before - need_bytes) / GIB
        print(
            f"[disk] free_before={free_before / GIB:.3f} GiB  need={need_bytes / GIB:.3f} GiB  "
            f"projected_free={projected_free_gib:.3f} GiB  floor={args.min_free_gib:.2f} GiB",
            flush=True,
        )
        if projected_free_gib < args.min_free_gib:
            print(
                f"ERROR: projected free space {projected_free_gib:.3f} GiB < floor {args.min_free_gib:.2f} GiB",
                file=sys.stderr,
            )
            return 3

    verified_map: dict[str, dict[str, Any]] = {}
    for spec in selected:
        dest = models_root / Path(spec.relative_path)
        if dest.is_file() and dest.stat().st_size == spec.expected_bytes:
            print(f"[check] {spec.model_id}: verifying existing file...", flush=True)
            verified_map[spec.model_id] = verify_model_file(dest, spec)
            print(f"[ok] {spec.model_id}: existing file verified ({verified_map[spec.model_id]['sha256_prefix']})", flush=True)
            continue
        if args.verify_only or spec.local_only:
            raise FileNotFoundError(
                f"Missing or incomplete {'local-only ' if spec.local_only else ''}file: {spec.relative_path}"
            )
        verified_map[spec.model_id] = download_file_resumable(
            spec, dest, workers=args.workers, chunk_bytes=chunk_bytes, source=args.source
        )

    if args.skip_manifest:
        disk = shutil.disk_usage(models_root)
        print(
            f"[done-shard:{args.source}] verified={len(verified_map)} disk_free_after={disk.free / GIB:.3f} GiB",
            flush=True,
        )
        return 0

    manifest = build_manifest(selected, verified_map, models_root, args.min_free_gib)
    manifest_path = Path(args.manifest_out)
    write_strict_json(manifest_path, manifest)
    print(
        f"[done] verified={len(verified_map)} total={manifest['total_gib']:.4f} GiB "
        f"disk_free_after={manifest['disk_free_gib_after']:.3f} GiB manifest={manifest_path}",
        flush=True,
    )
    if manifest["disk_free_gib_after"] < args.min_free_gib:
        print(
            f"ERROR: disk_free_after {manifest['disk_free_gib_after']:.3f} GiB < floor {args.min_free_gib:.2f} GiB",
            file=sys.stderr,
        )
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
