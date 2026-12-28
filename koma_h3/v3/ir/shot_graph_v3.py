# SPDX-License-Identifier: Apache-2.0
"""v3 Typed Shot-Graph IR with PaperContract hashing, ViMax DAG sort, and OTIO bridge (pure stdlib)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from typing import Any

from koma_h3.ir.shot_graph import AssetRef, CameraOpticsRig, Clip, RationalTime, SetupPayoffEdge, ShotGraph, TimeRange, Track
from koma_h3.v3.ir.capabilities import ENGINE_CAPABILITY_REGISTRY, LICENSE_POLICIES, assert_backend_allowed
from koma_h3.v3.ir.continuity_state import (
    ActionPhysicsSpec, VisualStateHandover, VoiceIdentitySpec, compute_net_frame_budget,
    lint_keyframe_instant_prompt, lint_motion_process_prompt,
)

ENGINE_TIERS: tuple[str, ...] = ("tier_1_code_only", "tier_2_proxy_guided_diffusion", "tier_3_hybrid_vfx_over_diffusion", "tier_4_pure_diffusion")
CADENCE_MODES: tuple[str, ...] = ("on_ones", "on_twos", "on_threes", "hold_ma")
EDGE_KINDS: tuple[str, ...] = ("last_frame", "ref_sheet", "eye_trace", "audio_jcut", "callback_prop")
_CADENCE_TO_KOMA_UCHI: dict[str, str] = {"on_ones": "on-1s", "on_twos": "on-2s", "on_threes": "on-3s", "hold_ma": "tome"}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _nonempty(val: Any, name: str) -> str:
    s = str(val or "").strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


def snap_h3_frame_count(frame_count: int) -> int:
    """Snap a requested frame count upward onto the H3 `17k + 5` latent grid (`>= 22`)."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 1:
        raise ValueError(f"frame_count must be an int >= 1, got {frame_count!r}")
    k = max(1, math.ceil((max(5, frame_count) - 5) / 17.0))
    return 17 * k + 5


def lint_clean_visual_prompt(text: str) -> list[str]:
    """Return scaffold/meta/path/label/duplicate-clause violations found in a visual prompt."""
    return lint_motion_process_prompt(text)


@dataclass(frozen=True)
class StylePresetSpec:
    """Non-glossy visual medium preset free of hardcoded story props."""

    preset_id: str
    label: str
    medium_prompt: str
    linework_hint: str
    default_cadence: str = "on_twos"
    palette_discipline: str = "restrained_matte"

    def to_dict(self) -> dict[str, Any]:
        return {"preset_id": self.preset_id, "label": self.label, "medium_prompt": self.medium_prompt, "linework_hint": self.linework_hint, "default_cadence": self.default_cadence, "palette_discipline": self.palette_discipline}


STYLE_PRESETS: dict[str, StylePresetSpec] = {
    "ink_wash_shanhai": StylePresetSpec("ink_wash_shanhai", "Ink Wash Shanhai", "hand-brushed sumi ink wash painting on textured rice paper, mineral pigment washes, expressive dry-brush contours", "variable calligraphic brush weight with crisp paper grain", "on_twos", "mineral_earth_and_ink"),
    "matte_cel_tv": StylePresetSpec("matte_cel_tv", "Matte Cel TV Anime", "traditional 2D matte cel TV animation, hand-painted gouache backgrounds, flat unglossy two-tone shadow shapes", "uniform crisp sepia-black ink outlines", "on_twos", "muted_broadcast_cel"),
    "woodblock_fable": StylePresetSpec("woodblock_fable", "Woodblock Fable Print", "layered relief woodblock print animation, matte opaque inks, subtle misregistration texture, graphic silhouette clarity", "carved bold keyblock contours with flat color fills", "on_threes", "limited_four_ink"),
    "modern_tv_cel": StylePresetSpec("modern_tv_cel", "Modern TV Cel", "clean theatrical 2D cel anime, sharp graphic shadows, restrained matte highlights, natural hand-drawn timing", "thin tapered digital-g-pen linework", "on_twos", "balanced_cinematic_cel"),
    "neon_night_cel": StylePresetSpec("neon_night_cel", "Neon Night Cel", "midnight indigo and neon magenta urban night 2D cel anime, flat matte cel color planes, luminous violet-indigo shadows, wide breathing negative space, selective vending-machine neon halation", "crisp fill-relative colored lineart with clean studio paint separation", "on_twos", "yofukashi_neon_matte"),
    "painterly_npr_25d": StylePresetSpec("painterly_npr_25d", "Painterly NPR 2.5D", "2.5D painterly NPR film still, angular sculptural facial planes, rough oil and gouache impasto matte texture, dual-polarity warm and cool rim with volumetric lighting, neutral color-reflector matte wardrobe", "broken impasto brushstroke edges with sculpted plane transitions", "on_twos", "dual_polarity_painterly_matte"),
}


@dataclass(frozen=True)
class CanonicalAssetLock:
    """Content-locked character, prop, or location anchor propagated across shots."""

    asset_id: str
    kind: str
    label: str
    anchor_prompt: str
    sha256: str
    ref_sheet_uri: str = ""
    storyboard_grid_uri: str = ""
    voice_ref_uri: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "asset_id", _nonempty(self.asset_id, "CanonicalAssetLock.asset_id"))
        object.__setattr__(self, "kind", _nonempty(self.kind, "CanonicalAssetLock.kind").lower())
        object.__setattr__(self, "label", _nonempty(self.label, "CanonicalAssetLock.label"))
        object.__setattr__(self, "anchor_prompt", _nonempty(self.anchor_prompt, "CanonicalAssetLock.anchor_prompt"))
        digest = str(self.sha256 or "").strip().lower()
        if not _SHA256_RE.match(digest):
            raise ValueError(f"CanonicalAssetLock.sha256 must be 64 lowercase hex chars, got {self.sha256!r}")
        object.__setattr__(self, "sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return {"asset_id": self.asset_id, "kind": self.kind, "label": self.label, "anchor_prompt": self.anchor_prompt, "sha256": self.sha256, "ref_sheet_uri": self.ref_sheet_uri, "storyboard_grid_uri": self.storyboard_grid_uri, "voice_ref_uri": self.voice_ref_uri}


@dataclass(frozen=True)
class DiegeticSignageSpec:
    """Isolated post-upscale vector signage overlay (`prompt_isolated=True` enforced)."""

    signage_id: str
    text: str
    corner_quad_norm: tuple[tuple[float, float], ...]
    style_hint: str = ""
    prompt_isolated: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "signage_id", _nonempty(self.signage_id, "DiegeticSignageSpec.signage_id"))
        object.__setattr__(self, "text", _nonempty(self.text, "DiegeticSignageSpec.text"))
        if self.prompt_isolated is not True:
            raise ValueError("DiegeticSignageSpec.prompt_isolated must be True to prevent diffusion text gibberish.")
        quad = tuple((float(p[0]), float(p[1])) for p in self.corner_quad_norm)
        if len(quad) != 4 or not all(math.isfinite(x) and math.isfinite(y) and 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in quad):
            raise ValueError("corner_quad_norm must contain 4 finite (x, y) pairs in [0.0, 1.0].")
        object.__setattr__(self, "corner_quad_norm", quad)

    def to_dict(self) -> dict[str, Any]:
        return {"signage_id": self.signage_id, "text": self.text, "corner_quad_norm": [[x, y] for x, y in self.corner_quad_norm], "style_hint": self.style_hint, "prompt_isolated": True}


@dataclass(frozen=True)
class ShotNodeV3:
    """Single authoritative v3 shot node with PaperContract content hash."""

    shot_id: str
    beat_role: str
    frame_count: int
    engine_tier: str
    backend_id: str
    clean_visual_prompt: str
    cadence_mode: str = "on_twos"
    impact_frame_at_ms: tuple[int, ...] = ()
    hitstop_frames: int = 0
    has_dialogue: bool = False
    speaker_id: str = ""
    dialogue_text: str = ""
    emotion_arc_tag: str = "neutral"
    audio_in_offset_ms: int = 0
    audio_out_tail_ms: int = 0
    blocking_geometry: str = ""
    practical_light_source: str = ""
    callback_prop_id: str = ""
    signage_overlays: tuple[DiegeticSignageSpec, ...] = ()
    code_scene_spec: dict[str, Any] = field(default_factory=dict)
    director_rationale: str = ""
    content_hash: str = ""
    keyframe_instant_prompt: str = ""
    motion_process_prompt: str = ""
    visual_handover_in: VisualStateHandover | None = None
    voice_identity: VoiceIdentitySpec | None = None
    action_physics: ActionPhysicsSpec | None = None
    trim_head_frames: int = 0
    trim_tail_frames: int = 0
    listener_silent_action: str = ""
    end_state_ongoing_motion: str = ""
    continuity_ambient_bed: str = ""
    seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "shot_id", _nonempty(self.shot_id, "ShotNodeV3.shot_id"))
        object.__setattr__(self, "beat_role", _nonempty(self.beat_role, "ShotNodeV3.beat_role"))
        if self.engine_tier not in ENGINE_TIERS:
            raise ValueError(f"Unknown engine_tier {self.engine_tier!r}; expected {ENGINE_TIERS}")
        if self.cadence_mode not in CADENCE_MODES:
            raise ValueError(f"Unknown cadence_mode {self.cadence_mode!r}; expected {CADENCE_MODES}")
        bid = _nonempty(self.backend_id, "ShotNodeV3.backend_id")
        object.__setattr__(self, "backend_id", bid)
        spec_tier = (ENGINE_CAPABILITY_REGISTRY.get(bid) or {}).get("engine_tier")
        if spec_tier and (self.engine_tier == "tier_1_code_only") != (spec_tier == "tier_1_code_only"):
            raise ValueError(
                f"Shot {self.shot_id!r} engine_tier {self.engine_tier!r} incompatible with backend {bid!r} ({spec_tier!r})."
            )
        if isinstance(self.frame_count, bool) or not isinstance(self.frame_count, int) or self.frame_count < 1:
            raise ValueError(f"ShotNodeV3.frame_count must be an int >= 1, got {self.frame_count!r}")
        fc = snap_h3_frame_count(self.frame_count) if bid.startswith("minimax_h3_") else self.frame_count
        object.__setattr__(self, "frame_count", fc)
        if isinstance(self.hitstop_frames, bool) or not isinstance(self.hitstop_frames, int) or self.hitstop_frames < 0:
            raise ValueError(f"ShotNodeV3.hitstop_frames must be an int >= 0, got {self.hitstop_frames!r}")
        if not isinstance(self.impact_frame_at_ms, (tuple, list)) or any(
            isinstance(v, bool) or not isinstance(v, int) for v in self.impact_frame_at_ms
        ):
            raise ValueError(f"ShotNodeV3.impact_frame_at_ms must be a tuple/list of non-bool ints, got {self.impact_frame_at_ms!r}")
        object.__setattr__(self, "impact_frame_at_ms", tuple(self.impact_frame_at_ms))
        spk = str(self.speaker_id or "").strip()
        if self.has_dialogue and not spk:
            raise ValueError(f"Shot {self.shot_id!r} has_dialogue=True requires speaker_id FK.")
        if not self.has_dialogue and spk:
            raise ValueError(f"Shot {self.shot_id!r} has_dialogue=False must keep speaker_id empty.")
        object.__setattr__(self, "speaker_id", spk)
        object.__setattr__(self, "callback_prop_id", str(self.callback_prop_id or "").strip())
        prompt = _nonempty(self.clean_visual_prompt, "ShotNodeV3.clean_visual_prompt")
        lint_issues = lint_clean_visual_prompt(prompt)
        if lint_issues:
            raise ValueError(f"Shot {self.shot_id!r} clean_visual_prompt lint failed: {lint_issues}")
        object.__setattr__(self, "clean_visual_prompt", prompt)
        object.__setattr__(self, "signage_overlays", tuple(self.signage_overlays))
        clean_code = json.loads(json.dumps(dict(self.code_scene_spec), allow_nan=False))
        object.__setattr__(self, "code_scene_spec", clean_code)
        kf = str(self.keyframe_instant_prompt or "").strip()
        if kf and (iss := lint_keyframe_instant_prompt(kf)):
            raise ValueError(f"Shot {self.shot_id!r} keyframe_instant_prompt lint failed: {iss}")
        mp = str(self.motion_process_prompt or "").strip()
        if mp and (iss := lint_motion_process_prompt(mp)):
            raise ValueError(f"Shot {self.shot_id!r} motion_process_prompt lint failed: {iss}")
        object.__setattr__(self, "keyframe_instant_prompt", kf)
        object.__setattr__(self, "motion_process_prompt", mp)
        compute_net_frame_budget(fc, self.trim_head_frames, self.trim_tail_frames)
        if self.visual_handover_in is not None and not isinstance(self.visual_handover_in, VisualStateHandover):
            raise ValueError("visual_handover_in must be VisualStateHandover or None")
        if self.action_physics is not None and not isinstance(self.action_physics, ActionPhysicsSpec):
            raise ValueError("action_physics must be ActionPhysicsSpec or None")
        if self.voice_identity is not None:
            if not isinstance(self.voice_identity, VoiceIdentitySpec):
                raise ValueError("voice_identity must be VoiceIdentitySpec or None")
            if not self.has_dialogue or self.voice_identity.speaker_id != spk:
                raise ValueError(f"Shot {self.shot_id!r} voice_identity requires has_dialogue=True and matching speaker_id {spk!r}")
        for _f in ("listener_silent_action", "end_state_ongoing_motion", "continuity_ambient_bed"):
            object.__setattr__(self, _f, str(getattr(self, _f) or "").strip())
        if self.seed is not None and (isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0):
            raise ValueError(f"ShotNodeV3.seed must be None or a non-bool int >= 0, got {self.seed!r}")
        # PaperContract: exclude director_rationale so prose edits never trigger rerenders.
        chash = _sha256_json(self._canonical_render_payload())
        object.__setattr__(self, "content_hash", chash)

    def _canonical_render_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "shot_id": self.shot_id, "beat_role": self.beat_role, "frame_count": self.frame_count,
            "engine_tier": self.engine_tier, "backend_id": self.backend_id, "cadence_mode": self.cadence_mode,
            "impact_frame_at_ms": list(self.impact_frame_at_ms), "hitstop_frames": self.hitstop_frames,
            "has_dialogue": self.has_dialogue, "speaker_id": self.speaker_id, "dialogue_text": self.dialogue_text,
            "emotion_arc_tag": self.emotion_arc_tag, "audio_in_offset_ms": self.audio_in_offset_ms,
            "audio_out_tail_ms": self.audio_out_tail_ms, "blocking_geometry": self.blocking_geometry,
            "practical_light_source": self.practical_light_source, "callback_prop_id": self.callback_prop_id,
            "signage_overlays": [s.to_dict() for s in self.signage_overlays],
            "code_scene_spec": self.code_scene_spec, "clean_visual_prompt": self.clean_visual_prompt,
            "keyframe_instant_prompt": self.keyframe_instant_prompt, "motion_process_prompt": self.motion_process_prompt,
            "visual_handover_in": self.visual_handover_in.to_dict() if self.visual_handover_in is not None else None,
            "voice_identity": self.voice_identity.to_dict() if self.voice_identity is not None else None,
            "action_physics": self.action_physics.to_dict() if self.action_physics is not None else None,
            "trim_head_frames": self.trim_head_frames, "trim_tail_frames": self.trim_tail_frames,
            "listener_silent_action": self.listener_silent_action, "end_state_ongoing_motion": self.end_state_ongoing_motion,
            "continuity_ambient_bed": self.continuity_ambient_bed,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload

    @property
    def net_frame_count(self) -> int:
        return self.frame_count - self.trim_head_frames - self.trim_tail_frames

    def to_dict(self) -> dict[str, Any]:
        return {**self._canonical_render_payload(), "director_rationale": self.director_rationale, "content_hash": self.content_hash}


@dataclass(frozen=True)
class DependencyEdgeV3:
    """Directed render/continuity dependency between two shot nodes."""

    src_shot_id: str
    dst_shot_id: str
    edge_kind: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "src_shot_id", _nonempty(self.src_shot_id, "DependencyEdgeV3.src_shot_id"))
        object.__setattr__(self, "dst_shot_id", _nonempty(self.dst_shot_id, "DependencyEdgeV3.dst_shot_id"))
        if self.edge_kind not in EDGE_KINDS:
            raise ValueError(f"Unknown edge_kind {self.edge_kind!r}; expected {EDGE_KINDS}")

    def to_dict(self) -> dict[str, Any]:
        return {"src_shot_id": self.src_shot_id, "dst_shot_id": self.dst_shot_id, "edge_kind": self.edge_kind}


@dataclass(frozen=True)
class ShotGraphV3:
    """Root v3 Shot-Graph IR enforcing FK integrity, licenses, and DAG acyclicity."""

    graph_id: str
    title: str
    wish_raw: str
    license_policy: str
    style_preset_id: str
    shots: tuple[ShotNodeV3, ...]
    region: str = ""
    target_canvas: tuple[int, int] = (3840, 2160)
    fps: float = 24.0
    asset_vault: tuple[CanonicalAssetLock, ...] = ()
    edges: tuple[DependencyEdgeV3, ...] = ()
    retry_budget: dict[str, Any] = field(default_factory=lambda: {"max_global_retries": 3, "max_per_shot_retries": 1})
    contract_hash: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "graph_id", _nonempty(self.graph_id, "ShotGraphV3.graph_id"))
        object.__setattr__(self, "title", _nonempty(self.title, "ShotGraphV3.title"))
        object.__setattr__(self, "wish_raw", _nonempty(self.wish_raw, "ShotGraphV3.wish_raw"))
        if self.license_policy not in LICENSE_POLICIES:
            raise ValueError(f"Unknown license_policy {self.license_policy!r}; expected {LICENSE_POLICIES}")
        if not isinstance(self.region, str):
            raise ValueError(f"region must be a string, got {self.region!r}")
        if self.style_preset_id not in STYLE_PRESETS:
            raise ValueError(f"Unknown style_preset_id {self.style_preset_id!r}; expected {tuple(STYLE_PRESETS)}")
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)):
            raise ValueError(f"fps must be a finite number > 0, got {self.fps!r}")
        fps_f = float(self.fps)
        if not (math.isfinite(fps_f) and fps_f > 0.0):
            raise ValueError(f"fps must be finite and > 0, got {self.fps!r}")
        object.__setattr__(self, "fps", fps_f)
        if not isinstance(self.target_canvas, (tuple, list)) or len(self.target_canvas) != 2:
            raise ValueError(f"target_canvas must be a (width, height) pair, got {self.target_canvas!r}")
        tw, th = self.target_canvas
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (tw, th)) or tw < 16 or th < 16:
            raise ValueError(f"target_canvas must be two non-bool ints >= 16, got {self.target_canvas!r}")
        object.__setattr__(self, "target_canvas", (tw, th))
        vault_ids = {a.asset_id for a in self.asset_vault}
        shot_ids: list[str] = []
        for s in self.shots:
            if s.shot_id in shot_ids:
                raise ValueError(f"Duplicate shot_id {s.shot_id!r}")
            shot_ids.append(s.shot_id)
            assert_backend_allowed(s.backend_id, self.license_policy, self.region)
            if s.speaker_id and s.speaker_id not in vault_ids:
                raise ValueError(f"Shot {s.shot_id!r} speaker_id {s.speaker_id!r} missing from asset_vault.")
            if s.callback_prop_id and s.callback_prop_id not in vault_ids:
                raise ValueError(f"Shot {s.shot_id!r} callback_prop_id {s.callback_prop_id!r} missing from asset_vault.")
        shot_set = set(shot_ids)
        seen_shot_ids: set[str] = set()
        for s in self.shots:
            ho = s.visual_handover_in
            if ho is not None and ho.source_shot_id not in seen_shot_ids:
                raise ValueError(f"Shot {s.shot_id!r} visual_handover_in source_shot_id {ho.source_shot_id!r} must reference an earlier shot.")
            seen_shot_ids.add(s.shot_id)
        for e in self.edges:
            if e.src_shot_id not in shot_set or e.dst_shot_id not in shot_set:
                raise ValueError(f"Edge ({e.src_shot_id!r} -> {e.dst_shot_id!r}) references unknown shot_id.")
        object.__setattr__(self, "retry_budget", json.loads(json.dumps(dict(self.retry_budget), allow_nan=False)))
        topological_render_order(self)
        chash = _sha256_json({
            "graph_id": self.graph_id, "title": self.title, "wish_raw": self.wish_raw,
            "license_policy": self.license_policy, "region": self.region,
            "style_preset_id": self.style_preset_id, "target_canvas": list(self.target_canvas), "fps": self.fps,
            "asset_vault": [a.to_dict() for a in self.asset_vault],
            "shot_hashes": [s.content_hash for s in self.shots],
            "edges": [e.to_dict() for e in self.edges],
        })
        object.__setattr__(self, "contract_hash", chash)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "schema_version": "3.0", "graph_id": self.graph_id, "title": self.title, "wish_raw": self.wish_raw,
            "license_policy": self.license_policy, "region": self.region, "style_preset_id": self.style_preset_id,
            "target_canvas": list(self.target_canvas), "fps": self.fps,
            "asset_vault": [a.to_dict() for a in self.asset_vault], "shots": [s.to_dict() for s in self.shots],
            "edges": [e.to_dict() for e in self.edges], "retry_budget": dict(self.retry_budget),
            "contract_hash": self.contract_hash,
        }
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
        return payload


def topological_render_order(graph: ShotGraphV3) -> list[str]:
    """Return deterministic ViMax-style topological shot render order; raise on cycles."""
    order_idx = {s.shot_id: idx for idx, s in enumerate(graph.shots)}
    indeg: dict[str, int] = {s.shot_id: 0 for s in graph.shots}
    adj: dict[str, list[str]] = {s.shot_id: [] for s in graph.shots}
    for e in graph.edges:
        adj[e.src_shot_id].append(e.dst_shot_id)
        indeg[e.dst_shot_id] += 1
    q = deque(sorted((sid for sid, d in indeg.items() if d == 0), key=order_idx.__getitem__))
    out: list[str] = []
    while q:
        cur = q.popleft()
        out.append(cur)
        for nxt in sorted(adj[cur], key=order_idx.__getitem__):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if len(out) != len(graph.shots):
        raise ValueError("ShotGraphV3 dependency DAG contains a cycle/deadlock.")
    return out


def diff_shot_graphs(prev: ShotGraphV3 | None, curr: ShotGraphV3) -> dict[str, list[str]]:
    """PaperContract structural diff classifying changed/unchanged/added/removed shot IDs."""
    if prev is None:
        return {"changed": [], "unchanged": [], "added": [s.shot_id for s in curr.shots], "removed": []}
    prev_map = {s.shot_id: s.content_hash for s in prev.shots}
    curr_map = {s.shot_id: s.content_hash for s in curr.shots}
    changed = [s.shot_id for s in curr.shots if s.shot_id in prev_map and prev_map[s.shot_id] != s.content_hash]
    unchanged = [s.shot_id for s in curr.shots if s.shot_id in prev_map and prev_map[s.shot_id] == s.content_hash]
    added = [s.shot_id for s in curr.shots if s.shot_id not in prev_map]
    removed = [s.shot_id for s in prev.shots if s.shot_id not in curr_map]
    return {"changed": changed, "unchanged": unchanged, "added": added, "removed": removed}


def bridge_to_otio_shot_graph(graph_v3: ShotGraphV3) -> ShotGraph:
    """Bridge a `ShotGraphV3` cleanly into the existing OTIO-aligned `koma_h3.ir.shot_graph.ShotGraph`."""
    assets = tuple(
        AssetRef(asset_id=a.asset_id, uri=a.ref_sheet_uri or f"asset://{a.asset_id}", sha256=a.sha256,
                 media_type="image" if a.kind in ("character", "prop", "location") else "other", license_spdx="Apache-2.0")
        for a in graph_v3.asset_vault
    )
    clips: list[Clip] = []
    kf_ids: list[str] = []
    cursor = 0
    for s in graph_v3.shots:
        kf_id = f"kf_{s.shot_id}"
        kf_ids.append(kf_id)
        clips.append(Clip(
            clip_id=s.shot_id, name=f"{s.shot_id}:{s.beat_role}",
            source_range=TimeRange(RationalTime(float(cursor), graph_v3.fps), RationalTime(float(s.frame_count), graph_v3.fps)),
            camera_rig=CameraOpticsRig(framing="MCU", camera_movement="static", is_flat_2d_style=True),
            voice_mode="on_screen", speaker_id=s.speaker_id, dialogue_text=s.dialogue_text, emotion=s.emotion_arc_tag,
            koma_uchi=_CADENCE_TO_KOMA_UCHI[s.cadence_mode],
            asset_ids=tuple(x for x in (s.speaker_id, s.callback_prop_id) if x),
            keyframe_id=kf_id, generation_unit_id=f"gen_{s.shot_id}",
            metadata={"engine_tier": s.engine_tier, "backend_id": s.backend_id, "content_hash": s.content_hash},
        ))
        cursor += s.frame_count
    payoffs = tuple(
        SetupPayoffEdge(edge_id=f"sp_{idx}", prop_id=e.src_shot_id, setup_clip_id=e.src_shot_id, payoff_clip_id=e.dst_shot_id, setup_note="callback_prop")
        for idx, e in enumerate(graph_v3.edges) if e.edge_kind == "callback_prop"
    )
    track = Track(track_id="V1", name="video_main", kind="Video", children=tuple(clips))
    sids = tuple(s.shot_id for s in graph_v3.shots)
    return ShotGraph(
        graph_id=graph_v3.graph_id, title=graph_v3.title, fps=graph_v3.fps, tracks=(track,),
        assets=assets, setup_payoffs=payoffs, keyframe_ids=tuple(kf_ids), edit_cut_ids=sids,
        generation_unit_ids=tuple(f"gen_{sid}" for sid in sids), is_flat_2d_style=True,
    )


__all__ = [
    "CADENCE_MODES", "EDGE_KINDS", "ENGINE_TIERS", "STYLE_PRESETS", "CanonicalAssetLock",
    "DependencyEdgeV3", "DiegeticSignageSpec", "ShotGraphV3", "ShotNodeV3", "StylePresetSpec",
    "bridge_to_otio_shot_graph", "diff_shot_graphs", "lint_clean_visual_prompt",
    "snap_h3_frame_count", "topological_render_order",
]
