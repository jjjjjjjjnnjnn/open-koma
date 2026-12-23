"""Modular talking-head and acting backend adapters (zero top-level heavy imports)."""

from koma_h3.runtime.talking.ditto_cuda_backend import (
    APACHE_2_LICENSE_ID,
    DITTO_CORE_CONFIG_FILES,
    DITTO_CORE_ONNX_FILES,
    FORBIDDEN_DITTO_MODEL_SUBSTRINGS,
    DittoPyTorchCudaContract,
    DittoTalkingHeadAdapter,
    TalkingActingBackendProtocol,
    TalkingActingRequest,
    TalkingActingResult,
    discover_local_ditto_models,
    quantize_talking_frames_on_twos,
    require_cuda_onnx_providers,
    validate_ditto_model_path,
)
from koma_h3.runtime.talking.infinitetalk_adapter import (
    INFINITETALK_NODE,
    InfiniteTalkTalkingActingAdapter,
    align_infinitetalk_canvas,
    align_infinitetalk_frames,
    build_infinitetalk_workflow,
)
from koma_h3.runtime.talking.kuchipaku_draft import KuchipakuFallbackAdapter

__all__ = [
    "APACHE_2_LICENSE_ID",
    "DITTO_CORE_CONFIG_FILES",
    "DITTO_CORE_ONNX_FILES",
    "FORBIDDEN_DITTO_MODEL_SUBSTRINGS",
    "INFINITETALK_NODE",
    "DittoPyTorchCudaContract",
    "DittoTalkingHeadAdapter",
    "InfiniteTalkTalkingActingAdapter",
    "KuchipakuFallbackAdapter",
    "TalkingActingBackendProtocol",
    "TalkingActingRequest",
    "TalkingActingResult",
    "align_infinitetalk_canvas",
    "align_infinitetalk_frames",
    "build_infinitetalk_workflow",
    "discover_local_ditto_models",
    "quantize_talking_frames_on_twos",
    "require_cuda_onnx_providers",
    "validate_ditto_model_path",
]
