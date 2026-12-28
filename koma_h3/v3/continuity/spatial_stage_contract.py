# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib 2D spatial stage floorplan, 180-degree axis, eyeline, light projection, and SVG blocking diagram."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from html import escape
import json
import math
from typing import Any

REQUIRED_DIALOGUE_ANCHORS: tuple[str, ...] = ("wide", "ots_a", "ots_b", "detail_insert")
VALID_CROSSING_MOTIVATIONS: tuple[str, ...] = ("neutral_bridge", "camera_move", "character_cross", "new_scene")
VALID_LIGHT_SIDES: tuple[str, ...] = ("screen_left", "screen_right", "center", "top")
VALID_EYELINES: frozenset[str] = frozenset({"left", "right", "look_left", "look_right", "center", "camera", "up", "down"})
_NEUTRAL_SCALES: frozenset[str] = frozenset({"EWS", "WS", "FS", "TITLE"})
_EPS = 1e-6

__all__ = [
    "ActorPlacement2D", "CameraStation2D", "LightPlacement2D", "REQUIRED_DIALOGUE_ANCHORS",
    "StageAnchorView", "StageFloorplan2D", "VALID_CROSSING_MOTIVATIONS",
    "audit_spatial_stage_and_180_axis", "render_floorplan_180_svg",
]


def _dump(payload: dict[str, Any]) -> dict[str, Any]:
    json.dumps(payload, ensure_ascii=False, allow_nan=False)
    return payload


def _add(bucket: list[str], code: str) -> None:
    if code not in bucket:
        bucket.append(code)


def _num(v: Any, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise ValueError(f"{name} must be finite numeric, got {v!r}")
    fv = float(v)
    if (lo is not None and (fv <= lo if strict_lo else fv < lo)) or (hi is not None and fv > hi): raise ValueError(f"{name} out of range: {v!r}")
    return fv

def _str(v: Any, name: str, *, nonempty: bool = False) -> str:
    if not isinstance(v, str): raise ValueError(f"{name} must be str, got {v!r}")
    s = v.strip()
    if nonempty and not s: raise ValueError(f"{name} must be non-empty str")
    return s

def _bool(v: Any, name: str) -> bool:
    if not isinstance(v, bool): raise ValueError(f"{name} must be bool, got {v!r}")
    return v

def _xy(v: Any, name: str) -> tuple[float, float]:
    if isinstance(v, (str, bytes)) or not isinstance(v, Sequence) or len(v) != 2: raise ValueError(f"{name} must be (x, y) pair")
    return (_num(v[0], f"{name}[0]"), _num(v[1], f"{name}[1]"))


@dataclass(frozen=True)
class ActorPlacement2D:
    actor_id: str
    xy: tuple[float, float]
    facing_xy: tuple[float, float] = (1.0, 0.0)
    def __post_init__(self) -> None: _str(self.actor_id, "actor_id", nonempty=True); _xy(self.xy, "xy"); _xy(self.facing_xy, "facing_xy")
    def to_dict(self) -> dict[str, Any]: return _dump({"actor_id": self.actor_id, "xy": list(self.xy), "facing_xy": list(self.facing_xy)})

@dataclass(frozen=True)
class LightPlacement2D:
    light_id: str
    xy: tuple[float, float]
    is_practical: bool = True
    def __post_init__(self) -> None: _str(self.light_id, "light_id", nonempty=True); _xy(self.xy, "xy"); _bool(self.is_practical, "is_practical")
    def to_dict(self) -> dict[str, Any]: return _dump({"light_id": self.light_id, "xy": list(self.xy), "is_practical": self.is_practical})

@dataclass(frozen=True)
class StageAnchorView:
    anchor_id: str
    view_kind: str
    def __post_init__(self) -> None: _str(self.anchor_id, "anchor_id", nonempty=True); _str(self.view_kind, "view_kind", nonempty=True)
    def to_dict(self) -> dict[str, Any]: return _dump(asdict(self))


@dataclass(frozen=True)
class StageFloorplan2D:
    stage_id: str
    width_m: float
    depth_m: float
    actors: tuple[ActorPlacement2D, ...]
    lights: tuple[LightPlacement2D, ...] = ()
    anchor_views: tuple[StageAnchorView, ...] = ()
    axis_pair: tuple[str, str] = ()  # type: ignore[assignment]
    is_dialogue_stage: bool = True

    def __post_init__(self) -> None:
        _str(self.stage_id, "stage_id", nonempty=True)
        _num(self.width_m, "width_m", lo=0.0, strict_lo=True)
        _num(self.depth_m, "depth_m", lo=0.0, strict_lo=True)
        _bool(self.is_dialogue_stage, "is_dialogue_stage")
        if self.axis_pair and len(self.axis_pair) != 2:
            raise ValueError("axis_pair must be empty or (actor_a, actor_b)")

    def to_dict(self) -> dict[str, Any]:
        return _dump({
            "stage_id": self.stage_id, "width_m": self.width_m, "depth_m": self.depth_m,
            "actors": [a.to_dict() for a in self.actors], "lights": [lt.to_dict() for lt in self.lights],
            "anchor_views": [av.to_dict() for av in self.anchor_views],
            "axis_pair": list(self.axis_pair), "is_dialogue_stage": self.is_dialogue_stage,
        })


@dataclass(frozen=True)
class CameraStation2D:
    shot_id: str
    cam_xy: tuple[float, float]
    target_xy: tuple[float, float]
    shot_scale: str = "MS"
    subject_id: str = ""
    stage_anchor_id: str = ""
    screen_slots: Mapping[str, str] | None = None
    eyelines: Mapping[str, str] | None = None
    declared_light_side: str = ""
    axis_crossing_motivation: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _str(self.shot_id, "shot_id", nonempty=True))
        object.__setattr__(self, "cam_xy", _xy(self.cam_xy, "cam_xy"))
        object.__setattr__(self, "target_xy", _xy(self.target_xy, "target_xy"))
        object.__setattr__(self, "shot_scale", _str(self.shot_scale, "shot_scale", nonempty=True).upper())
        for nm in ("subject_id", "stage_anchor_id", "declared_light_side", "axis_crossing_motivation"):
            object.__setattr__(self, nm, _str(getattr(self, nm), nm).lower() if nm in ("declared_light_side", "axis_crossing_motivation") else _str(getattr(self, nm), nm))
        if self.declared_light_side and self.declared_light_side not in VALID_LIGHT_SIDES:
            raise ValueError(f"invalid declared_light_side: {self.declared_light_side!r}")
        if self.axis_crossing_motivation and self.axis_crossing_motivation not in VALID_CROSSING_MOTIVATIONS:
            raise ValueError(f"invalid axis_crossing_motivation: {self.axis_crossing_motivation!r}")
        if self.screen_slots is not None:
            if not isinstance(self.screen_slots, Mapping): raise ValueError("screen_slots must be a mapping")
            norm_ss = {}
            for k, v in self.screen_slots.items():
                sk, sv = _str(k, "screen_slots key", nonempty=True), _str(v, "screen_slots val", nonempty=True).upper()
                if sv not in ("L", "C", "R"): raise ValueError(f"invalid screen_slot: {sv!r}")
                norm_ss[sk] = sv
            object.__setattr__(self, "screen_slots", norm_ss)
        if self.eyelines is not None:
            if not isinstance(self.eyelines, Mapping): raise ValueError("eyelines must be a mapping")
            norm_el = {}
            for k, v in self.eyelines.items():
                sk, sv = _str(k, "eyelines key", nonempty=True), _str(v, "eyelines val", nonempty=True).lower()
                if sv not in VALID_EYELINES: raise ValueError(f"invalid eyeline value: {sv!r}")
                norm_el[sk] = sv
            object.__setattr__(self, "eyelines", norm_el)

    def to_dict(self) -> dict[str, Any]:
        return _dump({
            "shot_id": self.shot_id, "cam_xy": list(self.cam_xy), "target_xy": list(self.target_xy),
            "shot_scale": self.shot_scale, "subject_id": self.subject_id,
            "stage_anchor_id": self.stage_anchor_id,
            "screen_slots": dict(self.screen_slots) if self.screen_slots else {},
            "eyelines": dict(self.eyelines) if self.eyelines else {},
            "declared_light_side": self.declared_light_side,
            "axis_crossing_motivation": self.axis_crossing_motivation,
        })


def _req_seq(m: Mapping[str, Any], key: str, ctx: str) -> Sequence[Any]:
    val = m.get(key)
    if val is None or isinstance(val, (str, bytes)) or not isinstance(val, Sequence): raise ValueError(f"{ctx}.{key} must be a sequence")
    return val

def _coerce_floorplan(fp: StageFloorplan2D | Mapping[str, Any]) -> StageFloorplan2D:
    if isinstance(fp, StageFloorplan2D): return fp
    if not isinstance(fp, Mapping): raise ValueError("floorplan must be StageFloorplan2D or mapping")
    for k in ("stage_id", "width_m", "depth_m"):
        if k not in fp: raise ValueError(f"floorplan missing required key: {k}")
    actors = []
    for i, a in enumerate(_req_seq(fp, "actors", "floorplan") if "actors" in fp else ()):
        if isinstance(a, ActorPlacement2D): actors.append(a)
        elif isinstance(a, Mapping) and "actor_id" in a and "xy" in a:
            actors.append(ActorPlacement2D(actor_id=a["actor_id"], xy=_xy(a["xy"], f"actors[{i}].xy"), facing_xy=_xy(a.get("facing_xy", (1.0, 0.0)), f"actors[{i}].facing_xy")))
        else: raise ValueError(f"floorplan.actors[{i}] invalid")
    lights = []
    for i, lt in enumerate(_req_seq(fp, "lights", "floorplan") if "lights" in fp else ()):
        if isinstance(lt, LightPlacement2D): lights.append(lt)
        elif isinstance(lt, Mapping) and "light_id" in lt and "xy" in lt:
            lights.append(LightPlacement2D(light_id=lt["light_id"], xy=_xy(lt["xy"], f"lights[{i}].xy"), is_practical=lt.get("is_practical", True)))
        else: raise ValueError(f"floorplan.lights[{i}] invalid")
    anchors = []
    for i, av in enumerate(_req_seq(fp, "anchor_views", "floorplan") if "anchor_views" in fp else ()):
        if isinstance(av, StageAnchorView): anchors.append(av)
        elif isinstance(av, Mapping) and "anchor_id" in av and "view_kind" in av:
            anchors.append(StageAnchorView(anchor_id=av["anchor_id"], view_kind=av["view_kind"]))
        else: raise ValueError(f"floorplan.anchor_views[{i}] invalid")
    raw_ap = fp.get("axis_pair")
    ap = () if raw_ap is None else tuple(_req_seq(fp, "axis_pair", "floorplan"))
    return StageFloorplan2D(stage_id=fp["stage_id"], width_m=fp["width_m"], depth_m=fp["depth_m"], actors=tuple(actors), lights=tuple(lights), anchor_views=tuple(anchors), axis_pair=ap, is_dialogue_stage=fp.get("is_dialogue_stage", True))  # type: ignore[arg-type]

def _coerce_stations(stations: Sequence[CameraStation2D | Mapping[str, Any]]) -> list[CameraStation2D]:
    if isinstance(stations, (str, bytes)) or not isinstance(stations, Sequence) or not stations: raise ValueError("stations must be a non-empty sequence")
    out: list[CameraStation2D] = []
    for i, s in enumerate(stations):
        if isinstance(s, CameraStation2D): out.append(s)
        elif isinstance(s, Mapping):
            for k in ("shot_id", "cam_xy", "target_xy"):
                if k not in s: raise ValueError(f"stations[{i}] missing required key: {k}")
            data = dict(s); data["cam_xy"] = _xy(data["cam_xy"], f"stations[{i}].cam_xy"); data["target_xy"] = _xy(data["target_xy"], f"stations[{i}].target_xy")
            try: out.append(CameraStation2D(**data))
            except TypeError as exc: raise ValueError(f"stations[{i}] invalid: {exc}") from exc
        else: raise ValueError("each station must be CameraStation2D or mapping")
    return out


def _cross_2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _cam_basis(cam_xy: tuple[float, float], target_xy: tuple[float, float]) -> tuple[tuple[float, float], tuple[float, float]]:
    fx, fy = target_xy[0] - cam_xy[0], target_xy[1] - cam_xy[1]
    flen = math.hypot(fx, fy)
    if flen <= _EPS:
        return (0.0, 1.0), (1.0, 0.0)
    uf = (fx / flen, fy / flen)
    # Screen-right vector in standard X-right, Y-up top-down coordinates: forward x up => (fy, -fx).
    return uf, (uf[1], -uf[0])


def _proj_side(pt: tuple[float, float], right: tuple[float, float], target_xy: tuple[float, float], tol: float = 0.05) -> str:
    dx, dy = pt[0] - target_xy[0], pt[1] - target_xy[1]
    r = dx * right[0] + dy * right[1]
    if abs(r) <= tol:
        return "C"
    return "L" if r < 0.0 else "R"


def audit_spatial_stage_and_180_axis(
    floorplan: StageFloorplan2D | Mapping[str, Any],
    stations: Sequence[CameraStation2D | Mapping[str, Any]],
) -> dict[str, Any]:
    """Audit 180-degree axis crossings, screen-slot/eyeline geometry, 30-degree rule, practical light side, and Stage Pack anchors."""
    fp = _coerce_floorplan(floorplan)
    sts = _coerce_stations(stations)
    defects: list[str] = []
    warnings: list[str] = []
    actor_map = {a.actor_id: a for a in fp.actors}
    anchor_map = {av.anchor_id: av.view_kind.lower() for av in fp.anchor_views}

    # SPC-05: Canonical multi-angle Stage Pack completeness & shot bindings.
    if fp.is_dialogue_stage:
        present_views = set(anchor_map.values())
        if any(req not in present_views for req in REQUIRED_DIALOGUE_ANCHORS):
            _add(defects, "stage_anchor_pack_incomplete")
    for st in sts:
        if not st.stage_anchor_id or st.stage_anchor_id not in anchor_map:
            _add(defects, "unbound_stage_anchor")

    # Line of action from axis_pair or first two actors.
    axis_ids: tuple[str, str] | None = None
    if len(fp.axis_pair) == 2 and fp.axis_pair[0] in actor_map and fp.axis_pair[1] in actor_map:
        axis_ids = (fp.axis_pair[0], fp.axis_pair[1])
    elif len(fp.actors) >= 2:
        axis_ids = (fp.actors[0].actor_id, fp.actors[1].actor_id)

    prev_sign: int | None = None
    axis_crossings: list[str] = []
    practical_lights = [lt for lt in fp.lights if lt.is_practical]
    last_eye_slot: dict[str, tuple[str, str]] = {}

    for i, st in enumerate(sts):
        if st.axis_crossing_motivation == "new_scene": last_eye_slot.clear()
        if math.hypot(st.target_xy[0] - st.cam_xy[0], st.target_xy[1] - st.cam_xy[1]) <= _EPS:
            _add(defects, "degenerate_camera_station"); continue
        _, right = _cam_basis(st.cam_xy, st.target_xy)
        # SPC-01: 180-degree axis signed cross product.
        if axis_ids is not None:
            pa, pb = actor_map[axis_ids[0]].xy, actor_map[axis_ids[1]].xy
            abx, aby = pb[0] - pa[0], pb[1] - pa[1]
            if math.hypot(abx, aby) <= _EPS:
                _add(defects, "degenerate_axis_pair")
            else:
                val = _cross_2d(abx, aby, st.cam_xy[0] - pa[0], st.cam_xy[1] - pa[1])
                if abs(val) <= 1e-4: _add(warnings, f"collinear_axis_camera:{st.shot_id}")
                else:
                    sign = 1 if val > 0.0 else -1
                    if prev_sign is not None and sign != prev_sign:
                        mot_ok = st.axis_crossing_motivation in ("camera_move", "character_cross", "new_scene") or (
                            st.axis_crossing_motivation == "neutral_bridge" and (st.shot_scale in _NEUTRAL_SCALES or abs(val) <= 0.15)
                        )
                        if mot_ok: prev_sign = sign; _add(warnings, f"motivated_axis_cross:{st.shot_id}")
                        else: axis_crossings.append(st.shot_id); _add(defects, "unmotivated_180_axis_crossing")
                    else: prev_sign = sign

        # SPC-02: Screen-slot geometry check (strict on L/C/R) & opposing eyeline check.
        if st.screen_slots:
            for aid, decl_slot in st.screen_slots.items():
                if aid not in actor_map: continue
                geom_slot = _proj_side(actor_map[aid].xy, right, st.target_xy)
                if decl_slot != geom_slot: _add(defects, "screen_side_geometry_mismatch")
        if st.eyelines:
            for aid, eye in st.eyelines.items():
                if aid not in actor_map: continue
                ev = eye.removeprefix("look_")
                slot = (st.screen_slots or {}).get(aid, _proj_side(actor_map[aid].xy, right, st.target_xy))
                if (slot == "L" and ev == "left") or (slot == "R" and ev == "right"):
                    _add(defects, "eyeline_direction_mismatch")
                last_eye_slot[aid] = (slot, ev)
            if len(last_eye_slot) >= 2 and axis_ids and axis_ids[0] in last_eye_slot and axis_ids[1] in last_eye_slot:
                s_a, e_a = last_eye_slot[axis_ids[0]]; s_b, e_b = last_eye_slot[axis_ids[1]]
                if e_a in ("left", "right") and e_b in ("left", "right") and s_a != s_b and e_a == e_b:
                    _add(defects, "eyeline_direction_mismatch")

        # SPC-03: 30-degree camera angle rule on consecutive same-subject shots.
        if i > 0:
            prev = sts[i - 1]
            if st.subject_id and st.subject_id == prev.subject_id and st.shot_scale == prev.shot_scale:
                v1x, v1y = prev.cam_xy[0] - prev.target_xy[0], prev.cam_xy[1] - prev.target_xy[1]
                v2x, v2y = st.cam_xy[0] - st.target_xy[0], st.cam_xy[1] - st.target_xy[1]
                n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                if n1 > _EPS and n2 > _EPS:
                    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
                    if math.degrees(math.acos(cos_t)) < 30.0 - 1e-6:
                        _add(defects, "camera_angle_delta_under_30_deg")

        # SPC-04: Validate ALL practical lights against declared screen side (including "center").
        if st.declared_light_side in ("screen_left", "screen_right", "center") and practical_lights:
            for lt in practical_lights:
                geom_l = _proj_side(lt.xy, right, st.target_xy)
                expected = "screen_left" if geom_l == "L" else ("screen_right" if geom_l == "R" else "center")
                if st.declared_light_side != expected:
                    _add(defects, "practical_light_side_flip_mismatch")

    return _dump({
        "passed": not defects,
        "defects": defects,
        "warnings": warnings,
        "stage_id": fp.stage_id,
        "station_count": len(sts),
        "axis_pair": list(axis_ids) if axis_ids else [],
        "axis_crossings": axis_crossings,
        "anchor_views_present": sorted(set(anchor_map.values())),
    })


def render_floorplan_180_svg(
    floorplan: StageFloorplan2D | Mapping[str, Any],
    stations: Sequence[CameraStation2D | Mapping[str, Any]],
    *, svg_size: int = 560,
) -> str:
    """Render a pure-stdlib top-down SVG blocking diagram with legal 180-degree half-plane, cameras, and practical lights."""
    if isinstance(svg_size, bool) or not isinstance(svg_size, int) or svg_size < 120:
        raise ValueError("svg_size must be int >= 120")
    fp = _coerce_floorplan(floorplan)
    sts = _coerce_stations(stations)
    pad = 40.0
    scale = (svg_size - 2.0 * pad) / max(fp.width_m, fp.depth_m, 1.0)

    def _px(xy: tuple[float, float]) -> tuple[float, float]:
        return pad + xy[0] * scale, svg_size - pad - xy[1] * scale

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{svg_size}" height="{svg_size}" viewBox="0 0 {svg_size} {svg_size}">',
        '<rect width="100%" height="100%" fill="#161b22"/>',
        f'<rect x="{pad:.1f}" y="{svg_size - pad - fp.depth_m * scale:.1f}" width="{fp.width_m * scale:.1f}" height="{fp.depth_m * scale:.1f}" fill="#1f2937" stroke="#64748b" stroke-width="2"/>',
    ]
    actor_map = {a.actor_id: a for a in fp.actors}
    if len(fp.axis_pair) == 2 and fp.axis_pair[0] in actor_map and fp.axis_pair[1] in actor_map:
        pa, pb = actor_map[fp.axis_pair[0]].xy, actor_map[fp.axis_pair[1]].xy
    elif len(fp.actors) >= 2:
        pa, pb = fp.actors[0].xy, fp.actors[1].xy
    else:
        pa = pb = None
    if pa is not None and pb is not None:
        x1, y1 = _px(pa)
        x2, y2 = _px(pb)
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        dlen = max(math.hypot(dx, dy), _EPS)
        nx, ny = -dy / dlen, dx / dlen
        ext = max(fp.width_m, fp.depth_m) * 1.2
        c1, c2 = (pa[0] - dx / dlen * ext, pa[1] - dy / dlen * ext), (pb[0] + dx / dlen * ext, pb[1] + dy / dlen * ext)
        c3, c4 = (c2[0] + nx * ext, c2[1] + ny * ext), (c1[0] + nx * ext, c1[1] + ny * ext)
        poly = " ".join(f"{_px(p)[0]:.1f},{_px(p)[1]:.1f}" for p in (c1, c2, c3, c4))
        parts.append(f'<polygon points="{poly}" fill="#22c55e" fill-opacity="0.10"/>')
        parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#f59e0b" stroke-width="2" stroke-dasharray="6,4"/>')

    for lt in fp.lights:
        lx, ly = _px(lt.xy)
        col = "#fde047" if lt.is_practical else "#93c5fd"
        parts.append(f'<polygon points="{lx:.1f},{ly - 8:.1f} {lx + 7:.1f},{ly + 6:.1f} {lx - 7:.1f},{ly + 6:.1f}" fill="{col}"/>')
        parts.append(f'<text x="{lx + 10:.1f}" y="{ly + 4:.1f}" fill="{col}" font-size="10">{escape(lt.light_id)}</text>')

    for a in fp.actors:
        ax, ay = _px(a.xy)
        parts.append(f'<circle cx="{ax:.1f}" cy="{ay:.1f}" r="10" fill="#38bdf8" stroke="#e2e8f0" stroke-width="1.5"/>')
        parts.append(f'<text x="{ax + 12:.1f}" y="{ay + 4:.1f}" fill="#f8fafc" font-size="11">{escape(a.actor_id)}</text>')

    for st in sts:
        cx, cy = _px(st.cam_xy)
        tx, ty = _px(st.target_xy)
        parts.append(f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#f43f5e" stroke-width="1.5" stroke-opacity="0.75"/>')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#f43f5e"/>')
        parts.append(f'<text x="{cx + 7:.1f}" y="{cy - 5:.1f}" fill="#fda4af" font-size="10">{escape(st.shot_id)}</text>')

    parts.append(f'<text x="{pad:.1f}" y="22" fill="#e2e8f0" font-size="13">{escape(fp.stage_id)} (180-deg axis)</text></svg>')
    return "\n".join(parts)
