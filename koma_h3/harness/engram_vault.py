"""Persistent NVMe mmap 64-byte fixed-width index + CRC32-checked EngramVault."""

from __future__ import annotations

import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
from typing import Any, Iterable, Mapping
import zlib

# Exact 64-byte fixed-width little-endian record:
#   32s key_sha256 | Q offset | I length | I crc32 | I flags | I version | d delta_score
INDEX_STRUCT = struct.Struct("<32sQIIIId")
INDEX_RECORD_SIZE: int = INDEX_STRUCT.size
assert INDEX_RECORD_SIZE == 64

FLAG_ACTIVE: int = 1
FLAG_EVAL_CLEAN: int = 2


class EvalContaminationError(ValueError):
    """Raised when an entry overlaps protected evaluation sets (`eval_overlap != 0`)."""


class EngramCorruptionError(ValueError):
    """Raised when index/payload integrity checks (CRC32, bounds, or JSON) fail."""


def _canon_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hash_key(key: str) -> bytes:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("key must be a non-empty string")
    return hashlib.sha256(key.strip().encode("utf-8")).digest()


def _collect_strings(obj: Any, out: set[str]) -> None:
    if isinstance(obj, str):
        out.add(obj.strip())
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if isinstance(k, str):
                out.add(k.strip())
            _collect_strings(v, out)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            _collect_strings(item, out)


class EngramVault:
    """Persistent mmap-backed 64-byte index + CRC32 payload store with counterfactual gating."""

    def __init__(
        self,
        vault_dir: str | Path,
        *,
        protected_eval_ids: Iterable[str] = (),
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.vault_dir / "engram.idx"
        self.data_path = self.vault_dir / "engram.dat"
        self._protected_eval_hashes: set[bytes] = {
            _hash_key(str(eid)) for eid in protected_eval_ids if str(eid).strip()
        }
        self._protected_eval_raw: set[str] = {
            str(eid).strip() for eid in protected_eval_ids if str(eid).strip()
        }
        if not self.index_path.exists():
            self.index_path.write_bytes(b"")
        if not self.data_path.exists():
            self.data_path.write_bytes(b"")
        self._idx_fh = self.index_path.open("r+b")
        self._dat_fh = self.data_path.open("r+b")
        self._idx_mmap: mmap.mmap | None = None
        self._slot_map: dict[bytes, int] = {}
        self._record_count: int = 0
        self._reload_index()

    def __enter__(self) -> "EngramVault":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._idx_mmap is not None:
            self._idx_mmap.close()
            self._idx_mmap = None
        if not self._idx_fh.closed:
            self._idx_fh.close()
        if not self._dat_fh.closed:
            self._dat_fh.close()

    def _reload_index(self) -> None:
        if self._idx_mmap is not None:
            self._idx_mmap.close()
            self._idx_mmap = None
        self._idx_fh.flush()
        self._idx_fh.seek(0, 2)
        idx_size = self._idx_fh.tell()
        if idx_size % INDEX_RECORD_SIZE != 0:
            raise EngramCorruptionError(
                f"Index size {idx_size} is not a multiple of {INDEX_RECORD_SIZE} bytes"
            )
        self._record_count = idx_size // INDEX_RECORD_SIZE
        self._slot_map.clear()
        if idx_size == 0:
            return
        self._idx_mmap = mmap.mmap(self._idx_fh.fileno(), 0, access=mmap.ACCESS_READ)
        for slot in range(self._record_count):
            base = slot * INDEX_RECORD_SIZE
            key_digest, _off, _ln, _crc, flags, _ver, _delta = INDEX_STRUCT.unpack_from(self._idx_mmap, base)
            if flags & FLAG_ACTIVE:
                self._slot_map[key_digest] = slot

    @property
    def record_count(self) -> int:
        return self._record_count

    @property
    def active_keys_count(self) -> int:
        return len(self._slot_map)

    def _assert_eval_clean(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        eval_overlap: int,
        eval_ids: Iterable[str],
        source_id: str | None,
    ) -> None:
        if int(eval_overlap) != 0:
            raise EvalContaminationError(
                f"Fail-closed: eval_overlap={eval_overlap} must be 0 for key={key!r}"
            )
        local_protected = set(self._protected_eval_raw)
        local_hashes = set(self._protected_eval_hashes)
        for eid in eval_ids:
            s = str(eid).strip()
            if s:
                local_protected.add(s)
                local_hashes.add(_hash_key(s))
        if _hash_key(key) in local_hashes:
            raise EvalContaminationError(f"Fail-closed: key={key!r} collides with protected eval set")
        if source_id is not None and source_id.strip():
            sid = source_id.strip()
            if sid in local_protected or _hash_key(sid) in local_hashes:
                raise EvalContaminationError(f"Fail-closed: source_id={sid!r} collides with protected eval set")
        # Also inspect explicit eval reference fields inside payload.
        for field_name in ("eval_ids", "eval_refs", "source_id"):
            if field_name in payload and payload[field_name] is not None:
                found: set[str] = set()
                _collect_strings(payload[field_name], found)
                overlap = found & local_protected
                if overlap:
                    raise EvalContaminationError(
                        f"Fail-closed: payload '{field_name}' overlaps protected eval ids: {sorted(overlap)}"
                    )

    def _append_record(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        delta_score: float,
        version: int = 1,
    ) -> dict[str, Any]:
        key_digest = _hash_key(key)
        raw = _canon_bytes({"key": key.strip(), "payload": dict(payload)})
        crc = zlib.crc32(raw) & 0xFFFFFFFF

        self._dat_fh.seek(0, 2)
        offset = self._dat_fh.tell()
        self._dat_fh.write(raw)
        self._dat_fh.flush()

        # Close mmap before extending index file (required on Windows).
        if self._idx_mmap is not None:
            self._idx_mmap.close()
            self._idx_mmap = None

        flags = FLAG_ACTIVE | FLAG_EVAL_CLEAN
        rec = INDEX_STRUCT.pack(key_digest, offset, len(raw), crc, flags, int(version), float(delta_score))
        self._idx_fh.seek(0, 2)
        slot = self._idx_fh.tell() // INDEX_RECORD_SIZE
        self._idx_fh.write(rec)
        self._idx_fh.flush()
        self._reload_index()
        return {
            "key": key.strip(),
            "slot": slot,
            "offset": offset,
            "length": len(raw),
            "crc32": crc,
            "delta_score": round(float(delta_score), 6),
        }

    def admit_if_counterfactually_better(
        self,
        key: str,
        payload: Mapping[str, Any],
        *,
        arm_with_engram_score: float,
        arm_without_engram_score: float,
        eval_overlap: int = 0,
        min_margin: float = 1e-6,
        eval_ids: Iterable[str] = (),
        source_id: str | None = None,
        higher_is_better: bool = True,
        version: int = 1,
    ) -> dict[str, Any]:
        """Admit an engram ONLY when `eval_overlap == 0` AND dual-arm delta exceeds `min_margin`."""
        if not isinstance(payload, Mapping):
            raise ValueError("payload must be a mapping")
        self._assert_eval_clean(key, payload, eval_overlap=eval_overlap, eval_ids=eval_ids, source_id=source_id)

        s_with = float(arm_with_engram_score)
        s_without = float(arm_without_engram_score)
        margin = float(min_margin)
        if not (math.isfinite(s_with) and math.isfinite(s_without) and math.isfinite(margin)):
            raise ValueError("Counterfactual arm scores and min_margin must be finite")
        delta = (s_with - s_without) if higher_is_better else (s_without - s_with)
        if delta <= margin:
            return {
                "admitted": False,
                "key": key.strip(),
                "delta_score": round(delta, 6),
                "min_margin": round(margin, 6),
                "reason": "counterfactual_not_better",
            }
        rec_info = self._append_record(key, payload, delta_score=delta, version=version)
        return {
            "admitted": True,
            "reason": "counterfactual_improved",
            **rec_info,
        }

    def _read_slot(self, slot: int) -> dict[str, Any]:
        if self._idx_mmap is None or slot < 0 or slot >= self._record_count:
            raise EngramCorruptionError(f"Slot {slot} out of bounds (count={self._record_count})")
        base = slot * INDEX_RECORD_SIZE
        key_digest, offset, length, expected_crc, flags, version, delta_score = INDEX_STRUCT.unpack_from(
            self._idx_mmap, base
        )
        self._dat_fh.seek(0, 2)
        dat_size = self._dat_fh.tell()
        if offset + length > dat_size:
            raise EngramCorruptionError(
                f"Slot {slot} payload range [{offset}, {offset + length}) exceeds data size {dat_size}"
            )
        self._dat_fh.seek(offset)
        raw = self._dat_fh.read(length)
        actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise EngramCorruptionError(
                f"CRC32 mismatch at slot {slot}: expected={expected_crc:#010x}, actual={actual_crc:#010x}"
            )
        try:
            decoded = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise EngramCorruptionError(f"Corrupted JSON payload at slot {slot}: {exc}") from exc
        if not isinstance(decoded, dict) or "key" not in decoded or "payload" not in decoded:
            raise EngramCorruptionError(f"Malformed payload envelope at slot {slot}")
        if _hash_key(str(decoded["key"])) != key_digest:
            raise EngramCorruptionError(f"Key digest mismatch at slot {slot}")
        return {
            "slot": slot,
            "key": decoded["key"],
            "payload": decoded["payload"],
            "crc32": actual_crc,
            "flags": flags,
            "version": version,
            "delta_score": round(float(delta_score), 6),
        }

    def get(self, key: str) -> dict[str, Any] | None:
        """Fetch latest active entry for *key*, verifying CRC32 + key digest via mmap."""
        slot = self._slot_map.get(_hash_key(key))
        if slot is None:
            return None
        return self._read_slot(slot)

    def query(self, *, limit: int = 10, domain: str | None = None) -> list[dict[str, Any]]:
        """Return top active engrams ordered by `delta_score` descending."""
        rows: list[dict[str, Any]] = []
        for slot in self._slot_map.values():
            rec = self._read_slot(slot)
            if domain is not None:
                p_dom = str(rec["payload"].get("domain", ""))
                if p_dom != domain:
                    continue
            rows.append(rec)
        rows.sort(key=lambda r: (-float(r["delta_score"]), r["key"]))
        return rows[: max(0, int(limit))]

    def verify_integrity(self) -> dict[str, Any]:
        """Verify every 64-byte index slot and CRC32-protected payload."""
        checked = 0
        for slot in range(self._record_count):
            self._read_slot(slot)
            checked += 1
        self._idx_fh.seek(0, 2)
        idx_bytes = self._idx_fh.tell()
        return {
            "ok": True,
            "index_record_size": INDEX_RECORD_SIZE,
            "index_bytes": idx_bytes,
            "records_checked": checked,
            "active_keys": len(self._slot_map),
        }


__all__ = [
    "INDEX_RECORD_SIZE",
    "INDEX_STRUCT",
    "FLAG_ACTIVE",
    "FLAG_EVAL_CLEAN",
    "EvalContaminationError",
    "EngramCorruptionError",
    "EngramVault",
]
