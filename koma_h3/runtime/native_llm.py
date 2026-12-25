"""In-process native creative GGUF writer (zero HTTP/Ollama/LM Studio daemons).

Zero top-level `torch`, `llama_cpp`, or `transformers` imports. All heavy backends
load lazily inside execution methods and unload cleanly via `unload()`. Falls back
deterministically to `DeterministicCreativeWriter` when no local `.gguf` or
in-process runtime is installed.
"""

from __future__ import annotations

from collections.abc import Sequence
import gc
import os
from pathlib import Path
import sys
from typing import Any

from koma_h3.contracts_types import CreativeModelProfile, StageExecutionReport
from koma_h3.runtime.native_vram_stage import NativeExecutionPolicy
from koma_h3.wish_brain._story_room_llm import select_creative_model
from koma_h3.wish_brain._story_room_offline import DeterministicCreativeWriter

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOCAL_LLM_DIR = STUDIO_ROOT / "models" / "llm"

EXCLUDED_GGUF_NAME_SUBSTRINGS: tuple[str, ...] = (
    "mmproj-", "qwen-image", "image-", "flux", "sdxl", "wan", "minimax",
    "decision", "hy-mt", "translate", "embed", "rerank", "clip", "siglip",
)

_VALID_BACKENDS = ("auto", "llama_cpp", "ctransformers", "transformers", "deterministic")


def is_creative_text_gguf(path: Path | str) -> bool:
    """Return True only for creative text LLMs (excludes vision/image/video/embed/translate GGUFs)."""
    name = Path(path).name.lower()
    if not name.endswith(".gguf"):
        return False
    return not any(tok in name for tok in EXCLUDED_GGUF_NAME_SUBSTRINGS)


def default_local_llm_search_dirs() -> list[Path]:
    """Return default local GGUF directories including LM Studio & `KOMA_LOCAL_LLM_DIRS`."""
    candidates: list[Path] = [
        DEFAULT_LOCAL_LLM_DIR,
        Path.home() / ".lmstudio" / "models",
        Path.home() / ".cache" / "lm-studio" / "models",
    ]
    env_dirs = os.environ.get("KOMA_LOCAL_LLM_DIRS", "").strip()
    if env_dirs:
        candidates.extend(Path(part.strip()) for part in env_dirs.split(os.pathsep) if part.strip())
    deduped: list[Path] = []
    seen: set[str] = set()
    for d in candidates:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(d)
    return deduped


def _lazy_cuda_empty_cache() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.empty_cache()
    except Exception:
        return


def discover_local_gguf_models(
    search_dirs: Sequence[Path | str] | None = None,
    *,
    profile: CreativeModelProfile | None = None,
    include_default_dirs: bool | None = None,
) -> list[Path]:
    """Scan local directories for creative-text `.gguf` models ranked for storytelling."""
    use_defaults = (search_dirs is None) if include_default_dirs is None else bool(include_default_dirs)
    dirs: list[Path] = default_local_llm_search_dirs() if use_defaults else []
    if search_dirs:
        dirs.extend(Path(d) for d in search_dirs)

    found: dict[str, Path] = {}
    for directory in dirs:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.rglob("*.gguf")):
            if not candidate.is_file() or not is_creative_text_gguf(candidate):
                continue
            try:
                key = str(candidate.resolve())
            except OSError:
                key = str(candidate)
            found.setdefault(key, candidate)

    if not found:
        return []

    # Rank using StoryRoom's creative-vs-STEM selector on stems/filenames.
    by_label: dict[str, list[Path]] = {}
    for p in found.values():
        label = p.name
        by_label.setdefault(label, []).append(p)

    remaining = sorted(by_label.keys())
    ranked_paths: list[Path] = []
    eff_profile = profile if profile is not None else CreativeModelProfile()
    while remaining:
        pick = select_creative_model(remaining, profile=eff_profile)
        if pick is None or pick not in remaining:
            # Append any remaining deprioritized/filtered models deterministically at the tail.
            for label in sorted(remaining):
                ranked_paths.extend(sorted(by_label[label], key=lambda x: str(x)))
            break
        ranked_paths.extend(sorted(by_label[pick], key=lambda x: str(x)))
        remaining.remove(pick)
    return ranked_paths


class NativeLocalCreativeWriter:
    """In-process StoryWriterProtocol implementation using local GGUF or deterministic fallback."""

    def __init__(
        self,
        *,
        gguf_path: Path | str | None = None,
        search_dirs: Sequence[Path | str] | None = None,
        profile: CreativeModelProfile | None = None,
        policy: NativeExecutionPolicy | None = None,
        backend: str = "auto",
        fallback_writer: Any | None = None,
        n_ctx: int = 8192,
        allow_auto_discovery: bool = True,
    ) -> None:
        self.policy = policy if policy is not None else NativeExecutionPolicy()
        self.profile = profile if profile is not None else CreativeModelProfile()
        b_mode = str(backend or "auto").strip().lower()
        if b_mode not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend {backend!r}; expected one of {_VALID_BACKENDS}")
        self.backend = b_mode
        self.n_ctx = max(1024, int(n_ctx))
        self._fallback = fallback_writer if fallback_writer is not None else DeterministicCreativeWriter()
        self._handle: Any | None = None
        self._tokenizer: Any | None = None
        self._active_backend: str = "deterministic"
        self._last_load_error: str = ""

        if gguf_path is not None:
            raw_path = str(gguf_path).strip()
            self.policy.assert_no_external_url(raw_path)
            self._gguf_path: Path | None = Path(raw_path)
        elif b_mode != "deterministic" and allow_auto_discovery:
            discovered = discover_local_gguf_models(search_dirs=search_dirs, profile=self.profile)
            self._gguf_path = discovered[0] if discovered else None
        else:
            self._gguf_path = None

    @property
    def gguf_path(self) -> Path | None:
        return self._gguf_path

    @property
    def last_load_error(self) -> str:
        """Most recent backend load failure (`""` when none occurred or after a successful load)."""
        return self._last_load_error

    @property
    def writer_kind(self) -> str:
        if self._active_backend == "llama_cpp":
            return "native_llama_cpp"
        if self._active_backend == "ctransformers":
            return "native_ctransformers"
        if self._active_backend == "transformers":
            return "native_transformers"
        return "native_deterministic_fallback"

    def stage_report(self) -> StageExecutionReport:
        """Emit an honest Stage 0 execution report reflecting live vs template fallback."""
        if self._active_backend in ("llama_cpp", "ctransformers", "transformers"):
            return StageExecutionReport(
                stage_id="stage_0_creative_brain",
                status="executed_in_process",
                backend_id=self.writer_kind,
                artifacts={
                    "gguf_path": "" if self._gguf_path is None else str(self._gguf_path),
                },
                metrics={"n_ctx": self.n_ctx},
                error="",
            )
        return StageExecutionReport(
            stage_id="stage_0_creative_brain",
            status="plan_only",
            backend_id="native_deterministic_fallback",
            artifacts={
                "gguf_path": "" if self._gguf_path is None else str(self._gguf_path),
            },
            metrics={"n_ctx": self.n_ctx},
            error=self._last_load_error,
        )

    def _ensure_loaded(self) -> bool:
        if self._handle is not None:
            return True
        if self.backend == "deterministic":
            return False
        if self._gguf_path is None or not self._gguf_path.is_file():
            return False

        load_errors: list[str] = []

        if self.backend in ("auto", "llama_cpp"):
            try:
                import llama_cpp  # type: ignore[import-not-found]

                self._handle = llama_cpp.Llama(
                    model_path=str(self._gguf_path),
                    n_ctx=self.n_ctx,
                    n_gpu_layers=-1,
                    verbose=False,
                )
                self._active_backend = "llama_cpp"
                self._last_load_error = ""
                return True
            except Exception as exc:
                load_errors.append(f"llama_cpp: {type(exc).__name__}: {exc}")
                self._last_load_error = "; ".join(load_errors)
                if self.backend == "llama_cpp":
                    return False

        if self.backend in ("auto", "ctransformers"):
            try:
                from ctransformers import AutoModelForCausalLM as CTAutoModel  # type: ignore[import-not-found]

                self._handle = CTAutoModel.from_pretrained(
                    str(self._gguf_path.parent),
                    model_file=self._gguf_path.name,
                    context_length=self.n_ctx,
                    local_files_only=not self.policy.allow_network_downloads,
                )
                self._active_backend = "ctransformers"
                self._last_load_error = ""
                return True
            except Exception as exc:
                load_errors.append(f"ctransformers: {type(exc).__name__}: {exc}")
                self._last_load_error = "; ".join(load_errors)
                if self.backend == "ctransformers":
                    return False

        if self.backend in ("auto", "transformers"):
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

                model_dir = str(self._gguf_path.parent)
                gguf_name = self._gguf_path.name
                local_only = not self.policy.allow_network_downloads
                self._tokenizer = AutoTokenizer.from_pretrained(
                    model_dir,
                    gguf_file=gguf_name,
                    local_files_only=local_only,
                )
                self._handle = AutoModelForCausalLM.from_pretrained(
                    model_dir,
                    gguf_file=gguf_name,
                    local_files_only=local_only,
                )
                self._active_backend = "transformers"
                self._last_load_error = ""
                return True
            except Exception as exc:
                load_errors.append(f"transformers: {type(exc).__name__}: {exc}")
                self._last_load_error = "; ".join(load_errors)
                return False

        return False

    def _generate_prose(self, prompt: str) -> str:
        # Creative sampling: unconstrained prose, zero tools, zero JSON schema constraints.
        if self._active_backend == "llama_cpp" and self._handle is not None:
            chat_fn = getattr(self._handle, "create_chat_completion", None)
            if callable(chat_fn):
                sys_msg = (
                    "You are a concise screenwriter. Output only the requested screenplay sections "
                    "with concrete visual action beats and natural spoken dialogue. "
                    "Do not output <think> blocks, reasoning traces, meta-commentary, or explanations."
                )
                try:
                    c_resp = chat_fn(
                        messages=[
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": prompt},
                        ],
                        max_tokens=1024,
                        temperature=self.profile.temperature,
                        top_p=self.profile.top_p,
                        min_p=self.profile.min_p,
                        repeat_penalty=self.profile.repeat_penalty,
                    )
                    c_choices = c_resp.get("choices") if isinstance(c_resp, dict) else None
                    if c_choices:
                        msg = c_choices[0].get("message") or {}
                        content = str(msg.get("content") or "").strip()
                        if content:
                            return content
                except (TypeError, AttributeError):
                    pass
            resp = self._handle(
                prompt,
                max_tokens=1024,
                temperature=self.profile.temperature,
                top_p=self.profile.top_p,
                min_p=self.profile.min_p,
                repeat_penalty=self.profile.repeat_penalty,
                echo=False,
            )
            choices = resp.get("choices") or []
            return str(choices[0].get("text") or "").strip() if choices else ""

        if self._active_backend == "ctransformers" and self._handle is not None:
            resp = self._handle(
                prompt,
                max_new_tokens=1024,
                temperature=self.profile.temperature,
                top_p=self.profile.top_p,
                repetition_penalty=self.profile.repeat_penalty,
            )
            return str(resp or "").strip()

        if self._active_backend == "transformers" and self._handle is not None and self._tokenizer is not None:
            inputs = self._tokenizer(prompt, return_tensors="pt")
            output_ids = self._handle.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=self.profile.temperature > 0.0,
                temperature=max(1e-4, self.profile.temperature),
                top_p=self.profile.top_p,
                repetition_penalty=self.profile.repeat_penalty,
            )
            return str(self._tokenizer.decode(output_ids[0], skip_special_tokens=True)).strip()

        return ""

    def draft_creative_treatment(
        self,
        wish_text: str,
        *,
        archetype_hint: str = "",
        reflection_notes: str = "",
    ) -> str:
        """Draft unconstrained creative prose using local GGUF or deterministic fallback."""
        if self._ensure_loaded():
            prompt = (
                "你是擅长潜台词、讽刺反转与克制日漫分镜的编剧。"
                "请用自由文本写作，使用轻量标题【标题】【主题】【冲突】【伏笔】【反转】【台词】。\n"
                f"创意愿望：{wish_text}\n"
            )
            if archetype_hint:
                prompt += f"叙事原型提示：{archetype_hint}\n"
            if reflection_notes:
                prompt += f"审稿修正意见：{reflection_notes}\n"
            text = self._generate_prose(prompt)
            if text:
                return text
        return self._fallback.draft_creative_treatment(
            wish_text,
            archetype_hint=archetype_hint,
            reflection_notes=reflection_notes,
        )

    def rewrite_with_editorial_notes(
        self,
        draft_text: str,
        editorial_notes: str,
    ) -> str:
        """Revise a prose draft from editorial feedback strictly in-process."""
        if self._ensure_loaded():
            prompt = (
                "请依据以下审稿意见重写草稿，保持自由文本与【标题】【主题】【冲突】【伏笔】【反转】【台词】标题结构：\n"
                f"草稿：\n{draft_text}\n\n"
                f"审稿意见：\n{editorial_notes}\n"
            )
            text = self._generate_prose(prompt)
            if text:
                return text
        return self._fallback.rewrite_with_editorial_notes(draft_text, editorial_notes)

    def unload(self) -> dict[str, Any]:
        """Release any loaded in-process model handle and flush CUDA cache if active."""
        had_handle = self._handle is not None or self._tokenizer is not None
        prev_kind = self.writer_kind
        close_fn = getattr(self._handle, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass
        self._handle = None
        self._tokenizer = None
        self._active_backend = "deterministic"
        gc.collect()
        _lazy_cuda_empty_cache()
        return {
            "unloaded": True,
            "had_handle": had_handle,
            "previous_writer_kind": prev_kind,
            "writer_kind": self.writer_kind,
        }


__all__ = [
    "DEFAULT_LOCAL_LLM_DIR",
    "EXCLUDED_GGUF_NAME_SUBSTRINGS",
    "NativeLocalCreativeWriter",
    "default_local_llm_search_dirs",
    "discover_local_gguf_models",
    "is_creative_text_gguf",
]
