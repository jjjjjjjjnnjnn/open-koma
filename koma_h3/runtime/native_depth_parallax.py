"""Thin backward-compatible facade for 2.5D depth-parallax rendering (Apache-2.0)."""

from koma_h3.runtime._parallax_onnx import (
    DEFAULT_LAYER_FACTORS,
    DEPTH_INPUT_SIZE,
    DEPTH_REPO_ID,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MATTE_INPUT_SIZE,
    MATTE_REPO_ID,
    STAGE_ID,
)
from koma_h3.runtime._parallax_render import NativeDepthParallaxAnimator

__all__ = [
    "DEFAULT_LAYER_FACTORS",
    "DEPTH_INPUT_SIZE",
    "DEPTH_REPO_ID",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MATTE_INPUT_SIZE",
    "MATTE_REPO_ID",
    "NativeDepthParallaxAnimator",
    "STAGE_ID",
]
