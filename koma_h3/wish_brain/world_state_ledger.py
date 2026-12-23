# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade over `koma_h3.memory.world_ledger`.

Pure stdlib (zero torch/numpy imports). Preserves `WorldStateLedger` and
`WorldStateSnapshot` while delegating Scene/Event provenance, DipMem sinks,
dependency recall, and checkpoint rollback to `GroundedWorldLedger`.
"""

from __future__ import annotations

from koma_h3.memory.world_ledger import (
    DipMemShotSink,
    GroundedWorldLedger,
    ProvenanceFact,
    WorldStateSnapshot,
)


class WorldStateLedger(GroundedWorldLedger):
    """Backward-compatible alias allowing legacy non-empty `reason` on empty transitions.

    Direct hollow commits with neither transitions, WorldMem fields, `no_op_reason`,
    nor `reason` are rejected. Use `GroundedWorldLedger` for strict `no_op_reason` enforcement.
    """

    _allow_legacy_reason_noop: bool = True


__all__ = [
    "DipMemShotSink",
    "GroundedWorldLedger",
    "ProvenanceFact",
    "WorldStateLedger",
    "WorldStateSnapshot",
]
