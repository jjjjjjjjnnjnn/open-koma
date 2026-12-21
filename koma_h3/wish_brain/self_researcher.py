"""Read-only intel/*.jsonl & optional EngramVault craft primitive researcher.

Returns abstract structural craft primitives strictly marked ideas_only_do_not_copy.
Gracefully handles missing/empty intel directories and malformed JSONL lines.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

STUDIO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INTEL_DIR = STUDIO_ROOT / "intel"

_ASCII_TOK_RE = re.compile(r"[a-z0-9_]{2,}", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]{2,}")

_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "motion_cadence": ("motion", "cadence", "on-2s", "on-3s", "smear", "limited", "anime", "作画", "节奏", "日漫", "卡点"),
    "camera_grammar": ("camera", "dolly", "pan", "parallax", "focal", "match", "framing", "运镜", "构图", "镜头", "转场"),
    "lighting_satsuei": ("light", "satsuei", "depth", "fog", "mist", "cel", "color", "shadow", "光影", "摄影", "赛璐璐", "雾气"),
    "audio_acting": ("audio", "voice", "tts", "prosody", "lip", "foley", "sound", "配音", "口型", "台词", "音效"),
    "retention_hook": ("hook", "viral", "retention", "twist", "loop", "爆款", "完播", "留存", "反转"),
    "anti_slop_guard": ("reward", "flicker", "anti", "slop", "artifact", "haze", "boil", "去ai", "零ai", "无ai"),
}


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _extract_tokens(text: str) -> set[str]:
    low = str(text or "").lower()
    tokens = set(_ASCII_TOK_RE.findall(low))
    for run in _CJK_RUN_RE.findall(low):
        if len(run) <= 4:
            tokens.add(run)
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def _infer_craft_axis(text: str) -> str:
    low = str(text or "").lower()
    best_axis = "general_craft"
    best_hits = 0
    for axis, words in _DOMAIN_TERMS.items():
        hits = sum(1 for w in words if w in low)
        if hits > best_hits:
            best_hits = hits
            best_axis = axis
    return best_axis


def _abstract_takeaway(record: dict[str, Any]) -> str:
    summary = str(record.get("summary") or record.get("takeaway") or record.get("note") or "").strip()
    if "| Takeaway:" in summary:
        summary = summary.split("| Takeaway:", 1)[1].strip()
    elif "Takeaway:" in summary:
        summary = summary.split("Takeaway:", 1)[1].strip()
    # Keep abstract structural principle short and clean; strip URLs.
    summary = re.sub(r"https?://\S+", "", summary).strip()
    if not summary:
        summary = str(record.get("title") or "Structural craft reference").strip()
    if len(summary) > 180:
        summary = summary[:177].rstrip() + "..."
    return summary


@dataclass(frozen=True)
class ResearchPrimitive:
    """Abstract structural craft primitive extracted without copying source assets."""

    primitive_id: str
    craft_axis: str
    abstract_pattern: str
    source_file: str
    relevance_score: float
    epistemic_tier: str
    license_guard: str = "ideas_only_do_not_copy"

    def to_dict(self) -> dict[str, Any]:
        return {
            "primitive_id": self.primitive_id,
            "craft_axis": self.craft_axis,
            "abstract_pattern": self.abstract_pattern,
            "source_file": self.source_file,
            "relevance_score": round(self.relevance_score, 3),
            "epistemic_tier": self.epistemic_tier,
            "license_guard": self.license_guard,
        }


class SelfResearcher:
    """Read-only scanner across intel/*.jsonl and optional EngramVault lookups."""

    def __init__(self, intel_dir: Path | str | None = None, *, engram_vault: Any | None = None) -> None:
        self.intel_dir = Path(intel_dir) if intel_dir is not None else DEFAULT_INTEL_DIR
        self.engram_vault = engram_vault
        self.last_skipped_lines = 0
        self.last_scanned_files = 0

    def _iter_intel_records(self) -> Iterable[tuple[str, dict[str, Any]]]:
        self.last_skipped_lines = 0
        self.last_scanned_files = 0
        if not self.intel_dir.is_dir():
            return
        for jp in sorted(self.intel_dir.glob("*.jsonl")):
            if not jp.is_file():
                continue
            self.last_scanned_files += 1
            try:
                lines = jp.read_text(encoding="utf-8").splitlines()
            except Exception:
                self.last_skipped_lines += 1
                continue
            for ln in lines:
                s = ln.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s, parse_constant=_reject_nonfinite)
                except Exception:
                    self.last_skipped_lines += 1
                    continue
                if isinstance(rec, dict):
                    yield jp.name, rec

    def _lookup_engram_vault(self, query_text: str, top_k: int) -> list[ResearchPrimitive]:
        if self.engram_vault is None:
            return []
        raw_hits: Sequence[Any] = ()
        for method_name in ("query", "search", "lookup", "retrieve"):
            fn = getattr(self.engram_vault, method_name, None)
            if callable(fn):
                try:
                    res = fn(query_text, top_k=top_k)
                except TypeError:
                    try:
                        res = fn(limit=top_k)
                    except TypeError:
                        try:
                            res = fn(query_text)
                        except Exception:
                            res = ()
                    except Exception:
                        res = ()
                except Exception:
                    res = ()
                if isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
                    raw_hits = res
                    break

        out: list[ResearchPrimitive] = []
        for idx, hit in enumerate(raw_hits[:top_k]):
            if isinstance(hit, dict):
                pid = str(hit.get("key") or hit.get("engram_id") or hit.get("id") or f"engram_{idx}")
                text = str(hit.get("abstract_pattern") or hit.get("payload") or hit.get("summary") or hit)
                score = float(hit.get("score") or hit.get("relevance_score") or 75.0)
            else:
                pid = f"engram_{idx}"
                text = str(hit)
                score = 75.0
            out.append(
                ResearchPrimitive(
                    primitive_id=f"engram:{pid}",
                    craft_axis=_infer_craft_axis(text),
                    abstract_pattern=text[:180],
                    source_file="engram_vault",
                    relevance_score=score,
                    epistemic_tier="E",
                    license_guard="ideas_only_do_not_copy",
                )
            )
        return out

    def research(self, query_text: str, *, intent_flags: dict[str, bool] | None = None, top_k: int = 6) -> list[ResearchPrimitive]:
        """Return top-k abstract structural craft primitives matching the wish."""
        flags = intent_flags or {}
        q_tokens = _extract_tokens(query_text)
        # Augment token pool with structural intent concepts so Chinese wishes match English intel cards.
        if flags.get("jp_anime") or flags.get("zero_ai_slop"):
            q_tokens.update({"anime", "cel", "on-2s", "on-3s", "cadence", "flicker", "lineart", "satsuei"})
        if flags.get("contest_innovation"):
            q_tokens.update({"camera", "depth", "atmosphere", "stylized", "timing", "parallax", "composition"})
        if flags.get("viral"):
            q_tokens.update({"motion", "timing", "audio", "hook", "cadence", "contrast"})
        if flags.get("dialogue_heavy"):
            q_tokens.update({"audio", "voice", "lip", "tts", "prosody", "acting"})

        scored: list[tuple[float, ResearchPrimitive]] = []
        seen_ids: set[str] = set()
        for src_name, rec in self._iter_intel_records():
            uid = str(rec.get("uid") or rec.get("id") or "").strip()
            if not uid or uid in seen_ids:
                continue
            seen_ids.add(uid)
            corpus = " ".join(
                str(rec.get(k) or "")
                for k in ("title", "summary", "takeaway", "primary_track", "signal_type", "category")
            )
            r_tokens = _extract_tokens(corpus)
            overlap = len(q_tokens & r_tokens)
            base_rel = float(rec.get("relevance_score") or 50.0)
            axis = _infer_craft_axis(corpus)
            axis_bonus = 6.0 if (
                (axis == "motion_cadence" and flags.get("jp_anime"))
                or (axis == "lighting_satsuei" and (flags.get("contest_innovation") or flags.get("zero_ai_slop")))
                or (axis == "camera_grammar" and flags.get("contest_innovation"))
                or (axis == "anti_slop_guard" and flags.get("zero_ai_slop"))
            ) else 0.0
            final_score = base_rel * 0.55 + overlap * 7.5 + axis_bonus
            prim = ResearchPrimitive(
                primitive_id=uid,
                craft_axis=axis,
                abstract_pattern=_abstract_takeaway(rec),
                source_file=f"intel/{src_name}",
                relevance_score=final_score,
                epistemic_tier=str(rec.get("epistemic_tier") or "B"),
                license_guard="ideas_only_do_not_copy",
            )
            scored.append((final_score, prim))

        engram_hits = self._lookup_engram_vault(query_text, top_k=max(2, top_k // 2))
        for hit in engram_hits:
            scored.append((hit.relevance_score, hit))

        scored.sort(key=lambda pair: (-pair[0], pair[1].primitive_id))
        chosen: list[ResearchPrimitive] = []
        axis_counts: dict[str, int] = {}
        # Light diversity cap so results span camera, cadence, lighting, audio, anti-slop.
        for _, prim in scored:
            if len(chosen) >= top_k:
                break
            if axis_counts.get(prim.craft_axis, 0) >= 2 and len(scored) > top_k:
                continue
            chosen.append(prim)
            axis_counts[prim.craft_axis] = axis_counts.get(prim.craft_axis, 0) + 1

        if len(chosen) < top_k:
            picked_ids = {p.primitive_id for p in chosen}
            for _, prim in scored:
                if len(chosen) >= top_k:
                    break
                if prim.primitive_id not in picked_ids:
                    chosen.append(prim)
                    picked_ids.add(prim.primitive_id)

        if not chosen:
            chosen.append(
                ResearchPrimitive(
                    primitive_id="builtin:cel_hold_cadence",
                    craft_axis="motion_cadence",
                    abstract_pattern="Pair 2-3 frame limited-animation holds with crisp anticipatory poses to avoid blurry AI motion drift.",
                    source_file="builtin_defaults",
                    relevance_score=60.0,
                    epistemic_tier="B",
                    license_guard="ideas_only_do_not_copy",
                )
            )
        return chosen
