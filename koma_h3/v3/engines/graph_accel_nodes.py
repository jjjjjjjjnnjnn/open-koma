# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib ComfyUI JSON graph patcher for LiteCa, FirstBlockCache, RefMod & Wan2.2 NVFP4."""
from __future__ import annotations

from collections.abc import Mapping
import copy
import json
from typing import Any

from koma_h3.v3.ir.capabilities import normalize_region

# Exact ComfyUI custom-node class names as module-level constants (AGENTS.md invariant #7).
LITECA_NODE_CLASS = "LiteCaAttentionPatch"
FIRST_BLOCK_CACHE_NODE_CLASS = "FirstBlockCachePatch"
REFMOD_EXTRACT_NODE_CLASS = "MiniMaxH3RefModExtract"
REFMOD_LOAD_NODE_CLASS = "MiniMaxH3RefModLoad"
REFMOD_APPLY_NODE_CLASS = "MiniMaxH3RefModApply"
WAN22_NVFP4_LOADER_NODE_CLASS = "Wan22NVFP4Loader"
H3_REF_IMAGE_NODE_CLASS = "MiniMaxH3ReferenceToVideo"

H3_REF_IMAGE_SHORT_EDGE = 768
LITECA_SUPPORTED_MODES: tuple[str, ...] = ("K1", "K3")
FIRST_BLOCK_CACHE_MIN_STEPS = 9
_APACHE_ALLOWED_PREFIXES: tuple[str, ...] = ("wan22",)
_COMMUNITY_BLOCKED_PREFIXES: tuple[str, ...] = ("minimax_h3", "pi_h3", "ltx2")
_EXCLUDED_H3_REGIONS = frozenset({"EU", "UK", "US", "KR"})
_REFMOD_NODES = {
    "extract": REFMOD_EXTRACT_NODE_CLASS,
    "load": REFMOD_LOAD_NODE_CLASS,
    "apply": REFMOD_APPLY_NODE_CLASS,
}

__all__ = [
    "FIRST_BLOCK_CACHE_MIN_STEPS",
    "FIRST_BLOCK_CACHE_NODE_CLASS",
    "H3_REF_IMAGE_NODE_CLASS",
    "H3_REF_IMAGE_SHORT_EDGE",
    "LITECA_NODE_CLASS",
    "LITECA_SUPPORTED_MODES",
    "REFMOD_APPLY_NODE_CLASS",
    "REFMOD_EXTRACT_NODE_CLASS",
    "REFMOD_LOAD_NODE_CLASS",
    "WAN22_NVFP4_LOADER_NODE_CLASS",
    "assert_accel_backend_allowed",
    "patch_workflow_accel_nodes",
]


def _next_node_id(wf: Mapping[str, Any]) -> str:
    nums = [int(k) for k in wf if str(k).isdigit()]
    return str((max(nums) + 1) if nums else 100)


def _find_model_anchor(wf: Mapping[str, Any]) -> str | None:
    for nid, node in wf.items():
        if isinstance(node, Mapping) and str(node.get("class_type") or "") in (
            "UNETLoader", "CheckpointLoaderSimple", "Load pi-Flow Model", "Load pi-Flow Model (GGUF)", WAN22_NVFP4_LOADER_NODE_CLASS,
        ):
            return str(nid)
    for nid, node in wf.items():
        if isinstance(node, Mapping):
            return str(nid)
    return None


def assert_accel_backend_allowed(backend_id: str, *, apache_only: bool = False, region: str = "") -> str:
    """Enforce pure Apache-2.0 (`wan22*` only) under `--apache-only` and block EU/UK/US/KR community backends."""
    bid = str(backend_id or "").strip().lower()
    if not bid:
        raise ValueError("backend_id must be non-empty")
    norm_region = normalize_region(region)
    is_community = any(bid.startswith(pfx) for pfx in _COMMUNITY_BLOCKED_PREFIXES)
    is_wan22 = any(bid.startswith(pfx) for pfx in _APACHE_ALLOWED_PREFIXES)
    if apache_only:
        if is_community or not is_wan22:
            raise PermissionError(
                f"Backend {backend_id!r} blocked under --apache-only (only Apache-2.0 wan22* allowed; minimax_h3/pi_h3/ltx2 forbidden)."
            )
    if norm_region in _EXCLUDED_H3_REGIONS and is_community:
        raise PermissionError(f"Community-licensed backend {backend_id!r} excluded in region {norm_region!r}; use --apache-only.")
    return bid


def _rewire_downstream_model_inputs(wf: dict[str, Any], old_id: str, new_id: str) -> None:
    for nid, node in wf.items():
        if nid == new_id or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key, val in list(inputs.items()):
            if key == "model" and isinstance(val, list) and len(val) == 2 and str(val[0]) == old_id:
                inputs[key] = [new_id, 0]


def patch_workflow_accel_nodes(
    workflow: Mapping[str, Any],
    *,
    backend_id: str,
    steps: int,
    apache_only: bool = False,
    region: str = "",
    liteca_mode: str | None = "K1",
    enable_first_block_cache: bool = True,
    fbc_threshold: float = 0.08,
    refmod_mode: str | None = None,
    refmod_uri: str = "",
    ref_image_short_edge: int = H3_REF_IMAGE_SHORT_EDGE,
    use_nvfp4: bool = False,
) -> dict[str, Any]:
    """Return a deep-copied ComfyUI JSON graph patched with license-safe acceleration nodes."""
    if not isinstance(workflow, Mapping):
        raise ValueError("workflow must be a mapping")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive int")
    if isinstance(ref_image_short_edge, bool) or not isinstance(ref_image_short_edge, int) or ref_image_short_edge < 256:
        raise ValueError("ref_image_short_edge must be an int >= 256")
    bid = assert_accel_backend_allowed(backend_id, apache_only=apache_only, region=region)
    patched: dict[str, Any] = copy.deepcopy(dict(workflow))
    applied: list[str] = []
    skipped: list[str] = []
    anchor = _find_model_anchor(patched)

    # 1. Wan2.2 5B NVFP4 loader patch (pure Apache-2.0 path).
    if use_nvfp4:
        if bid.startswith("wan22_ti2v_5b") or bid.startswith("wan22"):
            nid = _next_node_id(patched)
            patched[nid] = {
                "class_type": WAN22_NVFP4_LOADER_NODE_CLASS,
                "inputs": {"model_id": "wan22_ti2v_5b", "quantization": "nvfp4", "compute_dtype": "bf16", "apache_only_safe": True},
            }
            if anchor is not None:
                _rewire_downstream_model_inputs(patched, anchor, nid)
            anchor = nid
            applied.append("wan22_nvfp4_loader")
        else:
            skipped.append("skipped_nvfp4_non_wan22_backend")

    # 2. LiteCa bf16 (K1 / K3) patch.
    if liteca_mode is not None:
        mode = str(liteca_mode).strip().upper()
        if mode not in LITECA_SUPPORTED_MODES:
            raise ValueError(f"liteca_mode must be one of {LITECA_SUPPORTED_MODES}, got {liteca_mode!r}")
        nid = _next_node_id(patched)
        inputs: dict[str, Any] = {"mode": mode, "dtype": "bf16"}
        if anchor is not None:
            inputs["model"] = [anchor, 0]
        patched[nid] = {"class_type": LITECA_NODE_CLASS, "inputs": inputs}
        if anchor is not None:
            _rewire_downstream_model_inputs(patched, anchor, nid)
        anchor = nid
        applied.append(f"liteca_bf16_{mode}")

    # 3. FirstBlockCache: strictly ONLY when steps > 8 and NEVER on pi_h3_dwd.
    if enable_first_block_cache:
        if "pi_h3_dwd" in bid:
            skipped.append("skipped_first_block_cache_pi_h3_dwd")
        elif steps <= 8:
            skipped.append("skipped_first_block_cache_low_steps")
        else:
            nid = _next_node_id(patched)
            inputs = {"residual_diff_threshold": round(float(fbc_threshold), 4), "min_steps": FIRST_BLOCK_CACHE_MIN_STEPS}
            if anchor is not None:
                inputs["model"] = [anchor, 0]
            patched[nid] = {"class_type": FIRST_BLOCK_CACHE_NODE_CLASS, "inputs": inputs}
            if anchor is not None:
                _rewire_downstream_model_inputs(patched, anchor, nid)
            anchor = nid
            applied.append("first_block_cache")

    # 4. MiniMax-H3 RefMod Extract / Load / Apply (blocked under --apache-only above for non-wan22).
    if refmod_mode is not None:
        rm = str(refmod_mode).strip().lower()
        if rm not in _REFMOD_NODES:
            raise ValueError(f"refmod_mode must be one of {sorted(_REFMOD_NODES)}, got {refmod_mode!r}")
        if apache_only or not bid.startswith("minimax_h3"):
            raise PermissionError(f"RefMod ({_REFMOD_NODES[rm]}) is only permitted on regional MiniMax-H3 backends, not {backend_id!r}.")
        nid = _next_node_id(patched)
        rm_inputs: dict[str, Any] = {"refmod_uri": str(refmod_uri or ""), "ref_image_short_edge": int(ref_image_short_edge)}
        if anchor is not None:
            rm_inputs["model"] = [anchor, 0]
        patched[nid] = {"class_type": _REFMOD_NODES[rm], "inputs": rm_inputs}
        if anchor is not None and rm == "apply":
            _rewire_downstream_model_inputs(patched, anchor, nid)
            anchor = nid
        applied.append(f"refmod_{rm}")

    # 5. Enforce H3 ref image short-edge cap on reference conditioning nodes.
    for node in patched.values():
        if isinstance(node, dict) and node.get("class_type") == H3_REF_IMAGE_NODE_CLASS:
            n_in = node.setdefault("inputs", {})
            if isinstance(n_in, dict):
                n_in["ref_image_short_edge"] = int(ref_image_short_edge)
                if "ref_image_short_edge_768" not in applied and ref_image_short_edge == H3_REF_IMAGE_SHORT_EDGE:
                    applied.append("ref_image_short_edge_768")

    result = {
        "backend_id": bid,
        "apache_only": bool(apache_only),
        "region": normalize_region(region),
        "steps": steps,
        "ref_image_short_edge": int(ref_image_short_edge),
        "applied_patches": applied,
        "skipped_patches": skipped,
        "workflow": patched,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result
