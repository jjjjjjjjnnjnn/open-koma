# SPDX-License-Identifier: Apache-2.0
"""Director continuity state IR: visual handover, synthetic voice identity, action physics, and prompt lints (pure stdlib)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BASE_SCAFFOLD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("scaffold_cold_open", re.compile(r"cold_open", re.IGNORECASE)),
    ("scaffold_motivate", re.compile(r"motivate\s+", re.IGNORECASE)),
    ("scaffold_locked_off_shot", re.compile(r"locked-off-shot", re.IGNORECASE)),
    ("meta_title_optical_reversal", re.compile(r"光学谜题反转")),
)
_KEYFRAME_MOTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("push_in", re.compile(r"\b(?:push[\s-]in|pushes?\s+in)\b", re.IGNORECASE)),
    ("pull_out", re.compile(r"\b(?:pull[\s-]out|pulls?\s+out)\b", re.IGNORECASE)),
    ("pan_left", re.compile(r"\bpans?\s+left\b", re.IGNORECASE)),
    ("pan_right", re.compile(r"\bpans?\s+right\b", re.IGNORECASE)),
    ("tilt_up", re.compile(r"\btilts?\s+up\b", re.IGNORECASE)),
    ("tilt_down", re.compile(r"\btilts?\s+down\b", re.IGNORECASE)),
    ("dolly", re.compile(r"\bdoll(?:y|ies|ying)\b", re.IGNORECASE)),
    ("whip_pan", re.compile(r"\bwhip[\s-]?pan\b", re.IGNORECASE)),
    ("crane_up", re.compile(r"\bcranes?\s+up\b", re.IGNORECASE)),
    ("crane_down", re.compile(r"\bcranes?\s+down\b", re.IGNORECASE)),
    ("tracking_shot", re.compile(r"\btracking[\s-]+shot\b", re.IGNORECASE)),
    ("camera_moves", re.compile(
        r"\bcamera\s+(?:\w+\s+){0,2}(?:moves?|moving|tracks?|tracking|sweeps?|sweeping|pans?|tilts?|"
        r"dollies|dollying|pushes?|pulls?|cranes?|orbits?|orbiting|zooms?|zooming)\b", re.IGNORECASE,
    )),
    ("slowly_turns", re.compile(r"\bslowly\s+(?:turns?|turning)\b", re.IGNORECASE)),
    ("walks_across", re.compile(r"\bwalk(?:s|ing)?\s+across\b", re.IGNORECASE)),
    ("runs_across", re.compile(r"\brun(?:s|ning)?\s+across\b", re.IGNORECASE)),
    ("over_duration", re.compile(r"\bover\s+\d+(?:\.\d+)?\s*(?:seconds?|secs?)\b", re.IGNORECASE)),
    ("zoom", re.compile(r"\bzoom(?:s|ing)?\s+(?:in|out)\b", re.IGNORECASE)),
    ("rack_focus", re.compile(r"\brack\s+focus\b", re.IGNORECASE)),
    ("orbit_around", re.compile(r"\borbits?\s+around\b", re.IGNORECASE)),
    ("cn_push_in", re.compile(r"镜头推进")),
    ("cn_pull_out", re.compile(r"镜头拉远")),
    ("cn_slow_drift", re.compile(r"缓慢推移")),
    ("cn_pan", re.compile(r"横摇")),
    ("cn_duration", re.compile(r"持续\s*\d+(?:\.\d+)?\s*秒")),
    ("cn_camera_track", re.compile(r"推镜|拉镜|镜头移动|镜头平移")),
    ("cn_slow_push_in", re.compile(r"缓缓推近|缓慢推进|逐渐拉近|镜头拉近")),
    ("cn_follow_shot", re.compile(r"跟拍")),
    ("cn_orbit_shot", re.compile(r"环绕")),
    ("cn_tilt_move", re.compile(r"上移|下移|俯拍|仰拍")),
    ("en_progressive_camera", re.compile(
        r"\b(?:pushing|pulling|panning|tilting|tracking|dolly(?:ing)?|dollying)\s+"
        r"(?:in|out|left|right|up|down|toward|across)\b", re.IGNORECASE,
    )),
)
_MOTION_FORBIDDEN_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("refs_dir", "path", re.compile(r"\brefs/", re.IGNORECASE)),
    ("media_extension", "path", re.compile(r"\.(?:png|jpe?g|webp|mp4|wav|flac)\b", re.IGNORECASE)),
    ("windows_drive", "path", re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")),
    ("unc_path", "path", re.compile(r"\\\\[^\\\s]+\\")),
    ("data_uri", "path", re.compile(r"data:[a-z]+/", re.IGNORECASE)),
    ("html_embed", "path", re.compile(r"<\s*/?\s*(?:script|img|svg|iframe|object)\b", re.IGNORECASE)),
    ("javascript_uri", "path", re.compile(r"javascript:", re.IGNORECASE)),
    ("content_root", "path", re.compile(r"/content/", re.IGNORECASE)),
    ("home_root", "path", re.compile(r"/home/", re.IGNORECASE)),
    ("users_root", "path", re.compile(r"/Users/", re.IGNORECASE)),
    ("blocking_geometry", "label", re.compile(r"\bblocking[\s_]geometry\s*[:：]", re.IGNORECASE)),
    ("primary_light_source", "label", re.compile(r"\bprimary[\s_]light[\s_]source\s*[:：]", re.IGNORECASE)),
    (
        "reference_multi_angle_layout_sheet",
        "label",
        re.compile(r"\breference[\s_-]multi[- ]angle[\s_]layout[\s_]sheet\s*[:：]", re.IGNORECASE),
    ),
    ("color_palette", "label", re.compile(r"\bcolor[\s_]palette\s*[:：]", re.IGNORECASE)),
    ("blocking", "label", re.compile(r"\bblocking\s*[:：]", re.IGNORECASE)),
    ("shot_id_label", "label", re.compile(r"\bshot_id\s*[:：]", re.IGNORECASE)),
    ("frame_count_label", "label", re.compile(r"\bframe_count\s*[:：]", re.IGNORECASE)),
    ("content_hash_label", "label", re.compile(r"\bcontent_hash\s*[:：]", re.IGNORECASE)),
)


def _nonempty(val: Any, name: str) -> str:
    s = str(val or "").strip()
    if not s:
        raise ValueError(f"{name} must be non-empty")
    return s


def _base_lint(src: str) -> list[str]:
    issues: list[str] = []
    for code, pat in _BASE_SCAFFOLD_PATTERNS:
        if pat.search(src):
            issues.append(code)
    counts: dict[str, int] = {}
    order: list[str] = []
    for seg in re.split(r"[,;，；。!?\n]+", src):
        cl = re.sub(r"\s+", " ", seg.strip().lower())
        if len(cl) < 6:
            continue
        if cl not in counts:
            counts[cl] = 0
            order.append(cl)
        counts[cl] += 1
    for cl in order:
        if counts[cl] >= 2:
            issues.append(f"duplicate_clause:{cl[:32]}")
    return issues


@dataclass(frozen=True)
class VisualStateHandover:
    """Carry-over visual state handed from one rendered shot to the next."""

    source_shot_id: str
    screen_layout_depth: str
    body_support_posture: str
    eyeline_target: str
    prop_state: str
    residual_env_effect: str
    end_frame_sha256: str = ""

    def __post_init__(self) -> None:
        for fname in (
            "source_shot_id",
            "screen_layout_depth",
            "body_support_posture",
            "eyeline_target",
            "prop_state",
            "residual_env_effect",
        ):
            object.__setattr__(self, fname, _nonempty(getattr(self, fname), f"VisualStateHandover.{fname}"))
        digest = str(self.end_frame_sha256 or "").strip().lower()
        if digest and not _SHA256_RE.match(digest):
            raise ValueError(f"VisualStateHandover.end_frame_sha256 must be 64 lowercase hex chars, got {self.end_frame_sha256!r}")
        object.__setattr__(self, "end_frame_sha256", digest)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_shot_id": self.source_shot_id,
            "screen_layout_depth": self.screen_layout_depth,
            "body_support_posture": self.body_support_posture,
            "eyeline_target": self.eyeline_target,
            "prop_state": self.prop_state,
            "residual_env_effect": self.residual_env_effect,
            "end_frame_sha256": self.end_frame_sha256,
        }

    def to_prompt_clause(self) -> str:
        return (
            f"Continue from the previous frame with {self.screen_layout_depth}, {self.body_support_posture}, "
            f"eyeline held toward {self.eyeline_target}, {self.prop_state}, "
            f"while {self.residual_env_effect} lingers in the air."
        )


@dataclass(frozen=True)
class VoiceIdentitySpec:
    """Synthetic-only voice identity lock (zero biometric cloning by construction)."""

    speaker_id: str
    fixed_voiceprint_descriptor: str
    language_dialect: str = "Mandarin Chinese"
    synthetic_only: bool = True
    delivery_style: str = "natural"
    acoustic_environment: str = "close_dry_interior"
    emotion_intensity: float = 0.5

    def __post_init__(self) -> None:
        object.__setattr__(self, "speaker_id", _nonempty(self.speaker_id, "VoiceIdentitySpec.speaker_id"))
        object.__setattr__(
            self,
            "fixed_voiceprint_descriptor",
            _nonempty(self.fixed_voiceprint_descriptor, "VoiceIdentitySpec.fixed_voiceprint_descriptor"),
        )
        if self.synthetic_only is not True:
            raise ValueError("VoiceIdentitySpec.synthetic_only must be strictly True (biometric_clones == 0).")
        for fname in ("language_dialect", "delivery_style", "acoustic_environment"):
            object.__setattr__(self, fname, str(getattr(self, fname) or "").strip())
        if isinstance(self.emotion_intensity, bool) or not isinstance(self.emotion_intensity, (int, float)):
            raise ValueError(f"VoiceIdentitySpec.emotion_intensity must be numeric in [0.0, 1.0], got {self.emotion_intensity!r}")
        intensity = float(self.emotion_intensity)
        if not (math.isfinite(intensity) and 0.0 <= intensity <= 1.0):
            raise ValueError(f"VoiceIdentitySpec.emotion_intensity must be finite in [0.0, 1.0], got {self.emotion_intensity!r}")
        object.__setattr__(self, "emotion_intensity", intensity)

    def to_dict(self) -> dict[str, Any]:
        return {
            "speaker_id": self.speaker_id,
            "fixed_voiceprint_descriptor": self.fixed_voiceprint_descriptor,
            "language_dialect": self.language_dialect,
            "synthetic_only": True,
            "delivery_style": self.delivery_style,
            "acoustic_environment": self.acoustic_environment,
            "emotion_intensity": self.emotion_intensity,
        }

    def compile_voxcpm2_lock_instruction(self) -> str:
        def _clean(value: Any) -> str:
            text = str(value or "")
            for ch in "()（）":
                text = text.replace(ch, " ")
            return re.sub(r"\s+", " ", text).strip()

        desc = _clean(self.fixed_voiceprint_descriptor)
        lang = _clean(self.language_dialect) or "Mandarin Chinese"
        style = _clean(self.delivery_style) or "natural"
        env = _clean(self.acoustic_environment) or "close_dry_interior"
        return (
            f"fixed synthetic voiceprint {desc}; language {lang}; delivery {style}; "
            f"acoustic space {env}; emotion intensity {self.emotion_intensity:.2f}"
        )


@dataclass(frozen=True)
class ActionPhysicsSpec:
    """Four-slot physical action chain: windup, contact, consequence, recovery."""

    windup: str
    contact_point: str
    environment_consequence: str
    recovery_balance: str

    def __post_init__(self) -> None:
        for fname in ("windup", "contact_point", "environment_consequence", "recovery_balance"):
            object.__setattr__(self, fname, _nonempty(getattr(self, fname), f"ActionPhysicsSpec.{fname}"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "windup": self.windup,
            "contact_point": self.contact_point,
            "environment_consequence": self.environment_consequence,
            "recovery_balance": self.recovery_balance,
        }

    def to_motion_clause(self) -> str:
        return (
            f"Anticipation gathers through {self.windup}, force resolves at {self.contact_point}, "
            f"triggering {self.environment_consequence}, then {self.recovery_balance} settles the pose."
        )


def lint_keyframe_instant_prompt(text: str) -> list[str]:
    """Lint a single-frame static keyframe prompt: reject motion verbs, scaffold, meta, and duplicates."""
    src = str(text or "")
    issues = _base_lint(src)
    for code, pat in _KEYFRAME_MOTION_PATTERNS:
        if pat.search(src):
            issues.append(f"motion_term:{code}")
    return issues


def lint_motion_process_prompt(text: str) -> list[str]:
    """Lint a motion-process prompt: reject local file paths, internal scaffold labels, meta, and duplicates."""
    src = str(text or "")
    issues = _base_lint(src)
    for name, kind, pat in _MOTION_FORBIDDEN_PATTERNS:
        if pat.search(src):
            issues.append(f"forbidden_{kind}:{name}")
    return issues


def compute_net_frame_budget(
    frame_count: int,
    trim_head_frames: int = 0,
    trim_tail_frames: int = 0,
    fps: float = 24.0,
) -> dict[str, Any]:
    """Validate head/tail trim frame counts and return raw vs net duration budget."""
    for name, value in (
        ("frame_count", frame_count),
        ("trim_head_frames", trim_head_frames),
        ("trim_tail_frames", trim_tail_frames),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be a non-bool int, got {value!r}")
    if frame_count < 1:
        raise ValueError(f"frame_count must be >= 1, got {frame_count!r}")
    if trim_head_frames < 0 or trim_tail_frames < 0:
        raise ValueError("trim_head_frames and trim_tail_frames must be >= 0")
    net = frame_count - trim_head_frames - trim_tail_frames
    if net < 1:
        raise ValueError(f"net frame count must be >= 1, got {net}")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError(f"fps must be a finite number > 0, got {fps!r}")
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be a finite number > 0, got {fps!r}")
    return {
        "raw_frames": frame_count,
        "trim_head_frames": trim_head_frames,
        "trim_tail_frames": trim_tail_frames,
        "net_frames": net,
        "raw_duration_s": frame_count / fps_f,
        "net_duration_s": net / fps_f,
    }


__all__ = [
    "ActionPhysicsSpec",
    "VisualStateHandover",
    "VoiceIdentitySpec",
    "compute_net_frame_budget",
    "lint_keyframe_instant_prompt",
    "lint_motion_process_prompt",
]
