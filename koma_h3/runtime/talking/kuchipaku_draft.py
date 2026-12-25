"""Apache-2.0 CPU draft talking-head fallback delegating lazily to `anime_kuchipaku`.

Zero top-level heavy imports. Suitable for rapid animatic/draft verification only.
"""

from __future__ import annotations

import json
from typing import Any

from koma_h3.runtime.talking.ditto_cuda_backend import (
    APACHE_2_LICENSE_ID,
    TalkingActingRequest,
    TalkingActingResult,
)


class KuchipakuFallbackAdapter:
    """Apache-2.0 CPU draft fallback delegating lazily to `_kuchipaku_composite`."""

    @property
    def backend_id(self) -> str:
        return "kuchipaku_fallback"

    @property
    def license_id(self) -> str:
        return APACHE_2_LICENSE_ID

    @property
    def is_apache_only_compatible(self) -> bool:
        return True

    def run(
        self,
        request: TalkingActingRequest,
        *,
        dry_run: bool = True,
    ) -> TalkingActingResult:
        from koma_h3.runtime._kuchipaku_composite import composite_kuchipaku_frames
        from koma_h3.runtime._kuchipaku_timeline import KuchipakuSpec, compute_audio_kuchipaku_timeline

        spec = KuchipakuSpec(
            fps=request.fps,
            on_twos=(request.on_twos_hold >= 2),
            seed=request.seed,
        )
        warnings: list[str] = []
        metadata: dict[str, Any] = {
            "status": "plan_only",
            "spec": spec.to_dict(),
            "apache_only_compatible": True,
            "source_image": request.source_image,
            "driving_audio": request.driving_audio,
            "dry_run": bool(dry_run),
        }
        out_frames: Any = None

        if request.audio_samples is not None and request.sr is not None:
            num_frames = (
                int(request.base_frames.shape[0])
                if request.base_frames is not None and hasattr(request.base_frames, "shape")
                else (len(request.base_frames) if request.base_frames is not None else None)
            )
            timeline = compute_audio_kuchipaku_timeline(
                request.audio_samples,
                int(request.sr),
                spec=spec,
                num_frames=num_frames,
            )
            metadata["timeline"] = timeline
            metadata["status"] = "timeline_computed"

            if (
                request.base_frames is not None
                and request.mouth_cels is not None
                and request.mouth_roi is not None
            ):
                comp, metrics = composite_kuchipaku_frames(
                    request.base_frames,
                    request.mouth_cels["closed"],
                    request.mouth_cels["half"],
                    request.mouth_cels["open"],
                    timeline,
                    mouth_roi=request.mouth_roi,
                    blink_rgb=request.mouth_cels.get("blink"),
                    eye_roi=request.mouth_cels.get("eye_roi"),
                    feather_px=spec.feather_px,
                )
                out_frames = comp
                metadata["composite_metrics"] = metrics
                metadata["status"] = "composited_cpu_draft"
        else:
            warnings.append("No in-memory audio_samples/sr supplied; returned Kuchipaku draft spec.")

        result = TalkingActingResult(
            backend_id=self.backend_id,
            license_id=self.license_id,
            output_path=request.out_path,
            frames=out_frames,
            metadata=metadata,
            warnings=tuple(warnings),
        )
        json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False)
        return result
