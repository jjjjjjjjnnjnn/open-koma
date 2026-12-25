"""Real-CUGAN streaming 4K upscale subprocess worker (Apache-2.0).

Invoked via `python -X utf8 -B -m koma_h3._workers.upscale_worker <job.json>`.
Zero heavy top-level imports.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


def run_upscale_job(job_path: Path | str) -> dict[str, Any]:
    """Execute one streaming Real-CUGAN upscale JSON job."""
    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    repo_root = str(job.get("repo_root") or "").strip()
    if repo_root and repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import torch  # type: ignore[import-not-found]
    from koma_h3.satsuei.canonical_upscale import upscale_video_real_cugan_streaming

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    res = upscale_video_real_cugan_streaming(
        job["input_mp4"],
        job["output_mp4"],
        model_path=job["model_path"],
        target_width=int(job["target_width"]),
        target_height=int(job["target_height"]),
        satsuei_polish=bool(job["satsuei_polish"]),
        use_gpu=bool(job["use_gpu"]),
    )
    res["torch_peak_alloc_mib"] = (
        round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    Path(job["result_path"]).write_text(
        json.dumps(res, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return res


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("Usage: python -X utf8 -B -m koma_h3._workers.upscale_worker <job.json>")
    run_upscale_job(args[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
