# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib per-shot seed override and `--reroll-shots` helpers for v3 Mode A funnel."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from koma_h3.v3.ir.shot_graph_v3 import ShotGraphV3

__all__ = [
    "apply_shot_seed_overrides",
    "parse_reroll_shots",
    "parse_shot_seeds",
]


def parse_reroll_shots(raw_values: str | Sequence[str] | None) -> tuple[str, ...]:
    """Parse comma-separated or repeated shot IDs into a deduplicated tuple."""
    if not raw_values:
        return ()
    items = [raw_values] if isinstance(raw_values, str) else list(raw_values)
    out: list[str] = []
    for raw in items:
        for tok in str(raw or "").split(","):
            sid = tok.strip()
            if sid and sid not in out:
                out.append(sid)
    return tuple(out)


def parse_shot_seeds(raw_specs: Sequence[str] | Mapping[str, int] | None) -> dict[str, int]:
    """Parse `SHOT=SEED` entries (e.g. `S05=7312`) into a validated `{shot_id: int}` map."""
    if not raw_specs:
        return {}
    if isinstance(raw_specs, Mapping):
        out: dict[str, int] = {}
        for k, v in raw_specs.items():
            sid = str(k or "").strip()
            if not sid:
                raise ValueError("shot_seeds key must be non-empty")
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ValueError(f"shot_seeds[{sid!r}] must be a non-bool int >= 0, got {v!r}")
            out[sid] = v
        return out
    parsed: dict[str, int] = {}
    for raw in raw_specs:
        for chunk in str(raw or "").split(","):
            entry = chunk.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(f"Invalid --shot-seed entry {entry!r}; expected SHOT=INT (e.g. S05=7312)")
            sid, sval = (p.strip() for p in entry.split("=", 1))
            if not sid:
                raise ValueError(f"Invalid --shot-seed entry {entry!r}; empty shot_id")
            try:
                seed_int = int(sval)
            except ValueError as exc:
                raise ValueError(f"Invalid seed integer in --shot-seed {entry!r}") from exc
            if seed_int < 0:
                raise ValueError(f"Seed must be >= 0 in --shot-seed {entry!r}")
            parsed[sid] = seed_int
    return parsed


def apply_shot_seed_overrides(
    graph: ShotGraphV3,
    *,
    reroll_shots: Sequence[str] = (),
    shot_seeds: Mapping[str, int] | None = None,
    base_seed: int = 42,
) -> tuple[ShotGraphV3, dict[str, int]]:
    """Apply explicit `--shot-seed` and `--reroll-shots` overrides via immutable replace."""
    reroll_set = set(parse_reroll_shots(reroll_shots))
    seed_map = parse_shot_seeds(shot_seeds)
    valid_ids = {s.shot_id for s in graph.shots}
    unknown = sorted((reroll_set | set(seed_map)) - valid_ids)
    if unknown:
        raise ValueError(f"Unknown shot_id(s) in reroll/shot_seeds: {unknown}")

    changed = False
    new_shots = []
    resolved: dict[str, int] = {}
    for idx, shot in enumerate(graph.shots):
        cur_seed = shot.seed
        if shot.shot_id in seed_map:
            nxt_seed = seed_map[shot.shot_id]
            new_shots.append(replace(shot, seed=nxt_seed))
            changed = changed or (nxt_seed != cur_seed)
            resolved[shot.shot_id] = nxt_seed
        elif shot.shot_id in reroll_set:
            origin = cur_seed if cur_seed is not None else int(base_seed) + idx
            nxt_seed = (origin + 1009) & 0x7FFFFFFF
            if nxt_seed == cur_seed:
                nxt_seed = (nxt_seed + 1) & 0x7FFFFFFF
            new_shots.append(replace(shot, seed=nxt_seed))
            changed = True
            resolved[shot.shot_id] = nxt_seed
        else:
            new_shots.append(shot)
            resolved[shot.shot_id] = cur_seed if cur_seed is not None else int(base_seed)

    updated = replace(graph, shots=tuple(new_shots)) if changed else graph
    return updated, resolved


def collect_graph_shot_seeds(graph: ShotGraphV3, *, base_seed: int = 42) -> dict[str, int]:
    """Return resolved per-shot seed map for summary/ledger receipts."""
    return {s.shot_id: (s.seed if s.seed is not None else int(base_seed)) for s in graph.shots}


def add_reroll_cli_args(ap: Any) -> None:
    """Attach `--reroll-shots` and `--shot-seed` flags to the v3 CLI parser."""
    ap.add_argument("--reroll-shots", action="append", default=[], help="Shot ID(s) to reroll deterministically (comma-separated or repeatable).")
    ap.add_argument("--shot-seed", action="append", default=[], help="Per-shot seed override SHOT=INT (e.g. --shot-seed S05=7312).")
