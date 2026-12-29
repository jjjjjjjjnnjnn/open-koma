# SPDX-License-Identifier: Apache-2.0
"""v3 capability registry enforcing SPDX license & territorial bans (pure stdlib)."""

from __future__ import annotations

from typing import Any

LICENSE_POLICIES: tuple[str, ...] = ("apache_only", "regional_community_opt_in")
_EU_COUNTRY_CODES: frozenset[str] = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE",
    "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
})
_REGION_ALIASES: dict[str, str] = {
    # EU-27 member-state aliases (3-letter codes, English names, EL) and EU labels -> EU.
    "EL": "EU", "GRC": "EU", "GREECE": "EU", "DEU": "EU", "GERMANY": "EU",
    "FRA": "EU", "FRANCE": "EU", "ITA": "EU", "ITALY": "EU", "ESP": "EU", "SPAIN": "EU",
    "NLD": "EU", "NETHERLANDS": "EU", "SWE": "EU", "SWEDEN": "EU", "POL": "EU", "BEL": "EU",
    "AUT": "EU", "PRT": "EU", "IRL": "EU", "FIN": "EU", "DNK": "EU", "CZE": "EU", "HUN": "EU",
    "ROU": "EU", "BGR": "EU", "HRV": "EU", "SVK": "EU", "SVN": "EU", "EST": "EU", "LVA": "EU",
    "LTU": "EU", "LUX": "EU", "MLT": "EU", "CYP": "EU", "EU-27": "EU", "EU27": "EU",
    # Excluded jurisdiction aliases -> canonical codes.
    "GB": "UK", "GBR": "UK", "UK": "UK", "UNITED KINGDOM": "UK", "BRITAIN": "UK",
    "US": "US", "USA": "US", "UNITED STATES": "US",
    "KR": "KR", "KOR": "KR", "SOUTH KOREA": "KR", "REPUBLIC OF KOREA": "KR",
    # Permitted-region 3-letter aliases -> canonical ISO-2 codes.
    "CHN": "CN", "JPN": "JP", "SGP": "SG", "CAN": "CA", "AUS": "AU", "NZL": "NZ",
    "BRA": "BR", "IND": "IN", "MEX": "MX", "THA": "TH", "VNM": "VN", "MYS": "MY",
    "IDN": "ID", "PHL": "PH", "CHE": "CH", "NOR": "NO", "ARE": "AE", "SAU": "SA",
    "ZAF": "ZA", "ARG": "AR", "CHL": "CL", "TUR": "TR", "ISR": "IL",
}
# Whitelist of known non-excluded licensing regions (fail-closed for everything else).
_KNOWN_PERMITTED_REGIONS: frozenset[str] = frozenset({
    "CN", "CHN", "JP", "JPN", "SG", "SGP", "TW", "HK", "MO",
    "CA", "CAN", "AU", "AUS", "NZ", "NZL", "BR", "BRA", "IN", "IND", "MX", "MEX",
    "TH", "THA", "VN", "VNM", "MY", "MYS", "ID", "IDN", "PH", "PHL",
    "CH", "CHE", "NO", "NOR", "AE", "ARE", "SA", "SAU", "ZA", "ZAF",
    "AR", "ARG", "CL", "CHL", "TR", "TUR", "IL", "ISR",
})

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
    "diegetic_homography_insert": {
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
    "minimax_h3_prefix_stream": {
        "spdx": "MiniMax-H3 Community License",
        "license_class": "community_opt_in",
        "excluded_regions": ("EU", "UK", "US", "KR"),
        "vram_est_mib": 7600,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
        "supports_prefix_stream": True,
        "max_continuous_frames": 243,
    },
    "byo_multishot_api": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 0,
        "supports_native_4k": True,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
        "supports_multishot_single_pass": True,
        "byo_api_adapter": True,
        "notes": "Apache-2.0 covers the local adapter interface only; external Google Veo/Flow service is governed by Google terms.",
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
    "google_flow_veo": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 0,
        "supports_native_4k": True,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
        "byo_api_adapter": True,
        "supports_start_end_frames": True,
        "recommended_max_clip_s": 5.0,
        "notes": "Apache-2.0 covers the local adapter interface only; external Google Veo/Flow service is governed by Google terms.",
    },
    "framepack_local": {
        "spdx": "Apache-2.0",
        "license_class": "permissive",
        "excluded_regions": (),
        "vram_est_mib": 6144,
        "supports_native_4k": False,
        "requires_insightface": False,
        "engine_tier": "tier_4_pure_diffusion",
    },
}


def normalize_region(region: str = "") -> str:
    """Normalize a region/country code (mapping EU-27 member states to `'EU'`)."""
    if not isinstance(region, str):
        raise ValueError(f"region must be a string, got {region!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in region):
        raise ValueError("region must not contain control characters")
    raw = region.strip().upper()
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
        if cap["license_class"] != "permissive" and norm_region not in _KNOWN_PERMITTED_REGIONS:
            continue
        allowed.append(bid)
    return tuple(allowed)


def assert_backend_allowed(backend_id: str, license_policy: str, region: str = "") -> dict[str, Any]:
    """Validate backend existence, license policy, and territorial eligibility."""
    policy = str(license_policy or "").strip()
    if policy not in LICENSE_POLICIES:
        raise ValueError(f"Unknown license_policy {license_policy!r}; expected one of {LICENSE_POLICIES}")
    norm_region = normalize_region(region)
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
    if norm_region and norm_region in cap["excluded_regions"]:
        raise PermissionError(
            f"Backend {bid!r} ({cap['spdx']}) is excluded in region {norm_region!r}; use --apache-only."
        )
    if cap["license_class"] != "permissive" and norm_region not in _KNOWN_PERMITTED_REGIONS:
        raise PermissionError(
            f"Backend {bid!r} ({cap['spdx']}) is fail-closed for empty/unlisted region {norm_region!r}; provide an explicit permitted region or use --apache-only."
        )
    return dict(cap)


__all__ = [
    "ENGINE_CAPABILITY_REGISTRY",
    "LICENSE_POLICIES",
    "assert_backend_allowed",
    "normalize_region",
    "resolve_allowed_backends",
]
