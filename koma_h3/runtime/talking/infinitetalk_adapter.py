"""Apache-2.0 `WanInfiniteTalkToVideo` 2-speaker mask ComfyUI workflow adapter.

Pure stdlib implementation (zero top-level heavy imports). Node class names and
DynamicCombo dotted input keys match live `ComfyUI/comfy_extras/nodes_wan.py`
(`WanInfiniteTalkToVideo`), `nodes_audio_encoder.py`, and `nodes_model_patch.py`.
"""

from __future__ import annotations

import json
from typing import Any

from koma_h3.runtime.h3 import _GraphBuilder, validate_workflow_json
from koma_h3.runtime.talking.ditto_cuda_backend import (
    APACHE_2_LICENSE_ID,
    TalkingActingRequest,
    TalkingActingResult,
)

INFINITETALK_NODE = "WanInfiniteTalkToVideo"
INFINITETALK_DEFAULT_MOTION_FRAMES = 9
INFINITETALK_DEFAULT_FPS = 25.0


def align_infinitetalk_frames(length: int) -> int:
    """Align frame count to Wan InfiniteTalk's `4n + 1` grid (minimum 5)."""
    n = max(5, int(length))
    rem = (n - 1) % 4
    return n if rem == 0 else n + (4 - rem)


def align_infinitetalk_canvas(width: int, height: int) -> tuple[int, int]:
    """Align canvas dimensions to multiples of 16 (matching `nodes_wan.py`)."""
    w = max(16, int(round(max(16, int(width)) / 16.0)) * 16)
    h = max(16, int(round(max(16, int(height)) / 16.0)) * 16)
    return w, h


def build_infinitetalk_workflow(
    *,
    unet_name: str,
    model_patch_name: str,
    clip_name: str,
    vae_name: str,
    audio_encoder_name: str,
    prompt: str,
    speaker1_audio: str,
    speaker2_audio: str | None = None,
    speaker1_mask: str | None = None,
    speaker2_mask: str | None = None,
    start_image: str | None = None,
    previous_frames: str | None = None,
    negative_prompt: str = "",
    width: int = 832,
    height: int = 480,
    length: int = 81,
    steps: int = 6,
    cfg: float = 1.0,
    seed: int = 42,
    motion_frame_count: int = INFINITETALK_DEFAULT_MOTION_FRAMES,
    audio_scale: float = 1.0,
    fps: float = INFINITETALK_DEFAULT_FPS,
    portable_gguf: bool = True,
    filename_prefix: str = "open_koma/infinitetalk",
    video_crf: float = 18.0,
) -> dict[str, dict[str, Any]]:
    """Build a strict-JSON ComfyUI workflow for single- or 2-speaker `WanInfiniteTalkToVideo`."""
    if not str(unet_name or "").strip():
        raise ValueError("unet_name must be non-empty")
    if not str(model_patch_name or "").strip():
        raise ValueError("model_patch_name must be non-empty")
    if not str(audio_encoder_name or "").strip():
        raise ValueError("audio_encoder_name must be non-empty")
    if not str(speaker1_audio or "").strip():
        raise ValueError("speaker1_audio must be non-empty")
    if not str(start_image or "").strip() and not str(previous_frames or "").strip():
        raise ValueError(
            "WanInfiniteTalkToVideo requires start_image or previous_frames "
            "(nodes_wan.py accesses concat_latent_image when previous_frames is None)"
        )

    is_two_speaker = any(x is not None and str(x).strip() for x in (speaker2_audio, speaker1_mask, speaker2_mask))
    if is_two_speaker:
        if not (str(speaker2_audio or "").strip() and str(speaker1_mask or "").strip() and str(speaker2_mask or "").strip()):
            raise ValueError(
                "two_speakers mode requires speaker2_audio, speaker1_mask, and speaker2_mask together"
            )

    m_frames = int(motion_frame_count)
    if not (1 <= m_frames <= 33):
        raise ValueError(f"motion_frame_count must lie in [1, 33], got {motion_frame_count}")
    if not (-10.0 <= float(audio_scale) <= 10.0):
        raise ValueError(f"audio_scale must lie in [-10.0, 10.0], got {audio_scale}")

    w, h = align_infinitetalk_canvas(width, height)
    frames = align_infinitetalk_frames(length)
    gb = _GraphBuilder()

    is_gguf = str(unet_name).lower().endswith(".gguf")
    dit_loader = "UnetLoaderGGUF" if (is_gguf and portable_gguf) else ("UnetLoaderGGUFDynamicVRAM" if is_gguf else "UNETLoader")
    dit_inputs: dict[str, Any] = {"unet_name": str(unet_name)}
    if dit_loader == "UNETLoader":
        dit_inputs["weight_dtype"] = "default"
    model_id = gb.add(dit_loader, dit_inputs, title="Load Wan Base Model")
    patch_id = gb.add("ModelPatchLoader", {"name": str(model_patch_name)}, title="Load InfiniteTalk Model Patch")
    clip_id = gb.add(
        "CLIPLoaderGGUF" if str(clip_name).lower().endswith(".gguf") else "CLIPLoader",
        {"clip_name": str(clip_name), "type": "wan"},
        title="Load Wan Text Encoder",
    )
    pos_id = gb.add("CLIPTextEncode", {"clip": [clip_id, 0], "text": str(prompt)}, title="Positive Prompt")
    neg_id = gb.add("CLIPTextEncode", {"clip": [clip_id, 0], "text": str(negative_prompt)}, title="Negative Prompt")
    vae_id = gb.add("VAELoader", {"vae_name": str(vae_name)}, title="Load Wan Video VAE")
    ae_id = gb.add("AudioEncoderLoader", {"audio_encoder_name": str(audio_encoder_name)}, title="Load Wav2Vec2 Audio Encoder")

    aud1_id = gb.add("LoadAudio", {"audio": str(speaker1_audio)}, title="Speaker 1 Audio")
    enc1_id = gb.add("AudioEncoderEncode", {"audio_encoder": [ae_id, 0], "audio": [aud1_id, 0]}, title="Encode Speaker 1 Audio")

    it_inputs: dict[str, Any] = {
        "mode": "two_speakers" if is_two_speaker else "single_speaker",
        "model": [model_id, 0],
        "model_patch": [patch_id, 0],
        "positive": [pos_id, 0],
        "negative": [neg_id, 0],
        "vae": [vae_id, 0],
        "width": w,
        "height": h,
        "length": frames,
        "audio_encoder_output_1": [enc1_id, 0],
        "motion_frame_count": m_frames,
        "audio_scale": float(audio_scale),
    }

    if is_two_speaker:
        aud2_id = gb.add("LoadAudio", {"audio": str(speaker2_audio)}, title="Speaker 2 Audio")
        enc2_id = gb.add("AudioEncoderEncode", {"audio_encoder": [ae_id, 0], "audio": [aud2_id, 0]}, title="Encode Speaker 2 Audio")
        mask1_id = gb.add("LoadImageMask", {"image": str(speaker1_mask), "channel": "red"}, title="Speaker 1 Mask")
        mask2_id = gb.add("LoadImageMask", {"image": str(speaker2_mask), "channel": "red"}, title="Speaker 2 Mask")
        it_inputs["mode.audio_encoder_output_2"] = [enc2_id, 0]
        it_inputs["mode.mask_1"] = [mask1_id, 0]
        it_inputs["mode.mask_2"] = [mask2_id, 0]

    if start_image:
        it_inputs["start_image"] = [gb.add("LoadImage", {"image": str(start_image)}, title="Start Image"), 0]
    if previous_frames:
        prev_id = gb.add("LoadVideo", {"file": str(previous_frames)}, title="Previous Frames")
        it_inputs["previous_frames"] = [gb.add("GetVideoComponents", {"video": [prev_id, 0]}, title="Previous Components"), 0]

    it_id = gb.add(INFINITETALK_NODE, it_inputs, title="WanInfiniteTalkToVideo")
    sample_id = gb.add(
        "KSampler",
        {
            "model": [it_id, 0],
            "positive": [it_id, 1],
            "negative": [it_id, 2],
            "latent_image": [it_id, 3],
            "seed": int(seed),
            "steps": max(1, int(steps)),
            "cfg": float(cfg),
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
        },
        title="KSampler (InfiniteTalk)",
    )
    dec_id = gb.add("VAEDecode", {"samples": [sample_id, 0], "vae": [vae_id, 0]}, title="Decode Video")
    create_id = gb.add(
        "CreateVideo",
        {"images": [dec_id, 0], "audio": [aud1_id, 0], "fps": float(fps), "bit_depth": "auto", "color_space": "sRGB", "codec": "none"},
        title="CreateVideo (InfiniteTalk)",
    )
    gb.add(
        "SaveVideo",
        {
            "video": [create_id, 0],
            "filename_prefix": str(filename_prefix),
            "format": "mp4",
            "format.codec": "h264",
            "format.codec.encoding": "re-encode",
            "format.codec.encoding.crf": float(video_crf),
        },
        title="SaveVideo (InfiniteTalk MP4)",
    )
    return gb.nodes


class InfiniteTalkTalkingActingAdapter:
    """Apache-2.0 expressive anime talking-acting adapter wrapping `WanInfiniteTalkToVideo`."""

    def __init__(
        self,
        *,
        unet_name: str = "wan2.1_i2v_480p_14B-Q4_K_M.gguf",
        model_patch_name: str = "infinitetalk_model_patch.safetensors",
        clip_name: str = "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        vae_name: str = "wan_2.1_vae.safetensors",
        audio_encoder_name: str = "wav2vec2_chinese_base_fp16.safetensors",
    ) -> None:
        self.unet_name = str(unet_name)
        self.model_patch_name = str(model_patch_name)
        self.clip_name = str(clip_name)
        self.vae_name = str(vae_name)
        self.audio_encoder_name = str(audio_encoder_name)

    @property
    def backend_id(self) -> str:
        return "wan_infinitetalk"

    @property
    def license_id(self) -> str:
        return APACHE_2_LICENSE_ID

    @property
    def is_apache_only_compatible(self) -> bool:
        return True

    def build_workflow(self, request: TalkingActingRequest) -> dict[str, dict[str, Any]]:
        """Compile a validated 1- or 2-speaker `WanInfiniteTalkToVideo` workflow from request."""
        meta = request.metadata or {}
        sp1_audio = request.driving_audio or (request.ref_audios[0] if request.ref_audios else "")
        sp2_audio = meta.get("speaker2_audio") or (request.ref_audios[1] if len(request.ref_audios) > 1 else None)
        wf = build_infinitetalk_workflow(
            unet_name=str(meta.get("unet_name") or self.unet_name),
            model_patch_name=str(meta.get("model_patch_name") or self.model_patch_name),
            clip_name=str(meta.get("clip_name") or self.clip_name),
            vae_name=str(meta.get("vae_name") or self.vae_name),
            audio_encoder_name=str(meta.get("audio_encoder_name") or self.audio_encoder_name),
            prompt=request.prompt,
            speaker1_audio=sp1_audio,
            speaker2_audio=str(sp2_audio) if sp2_audio else None,
            speaker1_mask=meta.get("speaker1_mask"),
            speaker2_mask=meta.get("speaker2_mask"),
            start_image=request.frame0_image or request.source_image or None,
            previous_frames=meta.get("previous_frames"),
            width=request.width,
            height=request.height,
            length=request.length,
            steps=request.steps,
            seed=request.seed,
            fps=request.fps,
        )
        errors = validate_workflow_json(wf)
        if errors:
            raise ValueError(f"Generated InfiniteTalk workflow invalid: {errors}")
        return wf

    def run(self, request: TalkingActingRequest, *, dry_run: bool = True) -> TalkingActingResult:
        warnings: list[str] = []
        if not dry_run:
            warnings.append("Live ComfyUI dispatch is outside adapter scope; returning compiled InfiniteTalk workflow.")
        wf = self.build_workflow(request)
        is_two = any(n.get("inputs", {}).get("mode") == "two_speakers" for n in wf.values() if n["class_type"] == INFINITETALK_NODE)
        result = TalkingActingResult(
            backend_id=self.backend_id,
            license_id=self.license_id,
            output_path=request.out_path,
            frames=None,
            metadata={
                "status": "workflow_compiled",
                "apache_only_compatible": True,
                "mode": "two_speakers" if is_two else "single_speaker",
                "workflow_node_count": len(wf),
                "workflow": wf,
            },
            warnings=tuple(warnings),
        )
        json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False)
        return result
