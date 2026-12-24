# SPDX-License-Identifier: Apache-2.0
"""v3 capability registry enforcing SPDX license & territorial bans (pure stdlib)."""

from __future__ import annotations

from typing import Any

LICENSE_POLICIES: tuple[str, ...] = ("apache_only", "regional_community_opt_in")
_EU_COUNTRY_CODES: frozenset[str] = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
})
_REGION_ALIASES: dict[str, str] = {"GB": "UK", "GBR": "UK", "USA": "US", "KOR": "KR", "EU27": "EU"}

ENGINE_CAPABILITY_REGISTRY: dict[str, dict[str, Any]] = {
    "hyperframes_html": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 0,
        "supports_native_4k": True,
        "requires_insightface": False,
        "engine_tier": "tier_1_code_only",
    },
    "svg_canvas_2d": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 0,
        "supports_native_4k": True,
        "requires_insightface": False,
        "engine_tier": "tier_1_code_only",
    },
    "liveportrait_silent": {
        "spdx": "MIT",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 4096,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
    "minimax_h3_a2": {
        "spdx": "MiniMax-H3 Community License",
        "license_class": "community_opt_in",
        "excluded_regions": ("EU", "UK", "US", "KR"),
        "vram_est_mib": 7400,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
    "minimax_h3_a3": {
        "spdx": "MiniMax-H3 Community License",
        "license_class": "community_opt_in",
        "excluded_regions": ("EU", "UK", "US", "KR"),
        "vram_est_mib": 7400,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
    "wan22_ti2v_5b": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 7200,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
    "infinitetalk_wan": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 7600,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
}


def normalize_region(region: str = "") -> str:
    """Normalize a region/country code (mapping EU-27 member states to `'EU'`)."""
    raw = str(region or "").strip().upper()
    if not raw:
        return ""
    if raw in _EU_COUNTRY_CODES:
        return "EU"
    return _REGION_ALIASES.get(raw, raw)


def resolve_allowed_backends(apache_only: bool, region: str = "") -> tuple[str, ...]:
    """Return ordered backend IDs permitted under license flag and region."""
    norm_region = normalize_region(region)
    allowed: list[str] = []
    for bid, cap in ENGINE_CAPABILITY_REGISTRY.items():
        if cap.get("requires_insightface"):
            continue
        if apache_only and cap["license_class"] != "permissive":
            continue
        if norm_region and norm_region in cap["excluded_regions"]:
            continue
        allowed.append(bid)
    return tuple(allowed)


def assert_backend_allowed(backend_id: str, license_policy: str, region: str = "") -> dict[str, Any]:
    """Validate backend existence, license policy, and territorial eligibility."""
    policy = str(license_policy or "").strip()
    if policy not in LICENSE_POLICIES:
        raise ValueError(f"Unknown license_policy {license_policy!r}; expected one of {LICENSE_POLICIES}")
    bid = str(backend_id or "").strip()
    cap = ENGINE_CAPABILITY_REGISTRY.get(bid)
    if cap is None:
        raise ValueError(f"Unknown backend_id {backend_id!r}; registered={tuple(ENGINE_CAPABILITY_REGISTRY)}")
    if cap.get("requires_insightface"):
        raise PermissionError(f"Backend {bid!r} requires banned insightface dependency.")
    if policy == "apache_only" and cap["license_class"] != "permissive":
        raise PermissionError(
            f"Backend {bid!r} ({cap['spdx']}) is forbidden under license_policy='apache_only'."
        )
    norm_region = normalize_region(region)
    if norm_region and norm_region in cap["excluded_regions"]:
        raise PermissionError(
            f"Backend {bid!r} ({cap['spdx']}) is excluded in region {norm_region!r}; use --apache-only."
        )
    return dict(cap)


__all__ = [
    "ENGINE_CAPABILITY_REGISTRY",
    "LICENSE_POLICIES",
    "assert_backend_allowed",
    "normalize_region",
    "resolve_allowed_backends",
]
