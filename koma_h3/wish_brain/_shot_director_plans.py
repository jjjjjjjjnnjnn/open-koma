# SPDX-License-Identifier: Apache-2.0
"""Archetype scale, camera, and ColorScript tables for ShotDirector (pure stdlib)."""

from __future__ import annotations

from koma_h3.wish_brain._shot_director_types import ColorScriptCue

_ARCHETYPE_SCALE_PLANS: dict[str, tuple[str, ...]] = {
    "folklore_irony_satire": ("WS", "MCU", "MS", "OTS", "ECU", "WS"),
    "intimate_pov_micro_acting": ("MCU", "MCU", "CU", "MCU", "MCU", "CU"),
    "absurd_workplace_inversion": ("EWS", "MCU", "WS", "CU", "MS", "WS"),
    "optical_mystery_reversal": ("MS", "CU", "OTS", "ECU", "WS", "MCU"),
    "kinetic_chase_match_cut": ("WS", "MS", "MCU", "WS", "ECU", "MS"),
    "tactile_object_subtext": ("MS", "CU", "MCU", "OTS", "CU", "WS"),
}

_ARCHETYPE_CAMERA_PLANS: dict[str, tuple[tuple[str, ...], ...]] = {
    "folklore_irony_satire": (("establishing-shot", "pan"), ("freeze-frame", "locked-off-shot", "tilt"), ("dolly-in", "pan"), ("over-the-shoulder", "rack-focus"), ("extreme-close-up", "dolly-in"), ("crane-up", "tilt")),
    "intimate_pov_micro_acting": (("locked-off-shot", "pov-shot", "pan"), ("pov-shot", "locked-off-shot", "dolly-in"), ("locked-off-shot", "insert-shot", "rack-focus"), ("locked-off-shot", "pov-shot", "tilt"), ("dolly-in", "locked-off-shot"), ("locked-off-shot", "rack-focus")),
    "absurd_workplace_inversion": (("low-angle", "dolly-in"), ("dolly-in", "pan"), ("smash-cut", "whip-pan"), ("insert-shot", "rack-focus"), ("dolly-zoom-vertigo", "dolly-in"), ("locked-off-shot", "pan")),
    "optical_mystery_reversal": (("dolly-in", "pan"), ("rack-focus", "insert-shot"), ("over-the-shoulder", "dolly-in"), ("dutch-angle", "tilt"), ("dolly-zoom-vertigo", "crane-up"), ("locked-off-shot", "rack-focus")),
    "kinetic_chase_match_cut": (("tracking-shot", "pan"), ("whip-pan", "tracking-shot"), ("follow-shot", "tracking-shot"), ("match-cut", "whip-pan"), ("speed-ramp", "dolly-in"), ("crane-up", "pan")),
    "tactile_object_subtext": (("deep-focus", "locked-off-shot", "pan"), ("insert-shot", "rack-focus"), ("over-the-shoulder", "dolly-in"), ("rack-focus", "dolly-in"), ("extreme-close-up", "dolly-in"), ("pull-back", "crane-up", "tilt")),
}

_SCALE_FOCAL_MM: dict[str, int] = {"EWS": 21, "WS": 28, "MS": 40, "MCU": 50, "OTS": 65, "CU": 85, "ECU": 90}

_COLOR_SCRIPTS: dict[str, tuple[ColorScriptCue, ...]] = {
    "folklore_irony_satire": (
        ColorScriptCue("woodblock_dusk_amber", "#D29D54", "#B53E2A", "#26282A", 3900, 5400, "mineral_medium", "ukiyo_flat_woodblock", "folklore cold open establishes warm dusk ink print"),
        ColorScriptCue("mineral_vermilion_title_drop", "#B53E2A", "#EADBC2", "#1E1D1B", 4400, 5200, "mineral_bold", "poster_ink_jump", "title-card drop jumps cleanly into vermilion & sumi ink"),
        ColorScriptCue("verdigris_courtyard_tension", "#4C736B", "#C9643B", "#222C2A", 5100, 3800, "mineral_muted", "split_woodblock_cel", "mineral verdigris cools the air before literal reversal"),
        ColorScriptCue("jade_gold_ots_payoff", "#3E5C5E", "#D9A84E", "#1A2224", 4200, 6200, "mineral_rich", "high_depth_woodblock", "climax OTS payoff separates foreground eaves from swarming rooftops"),
    ),
    "intimate_pov_micro_acting": (
        ColorScriptCue("pastel_3color_stage_a", "#E8DFD1", "#D99B7B", "#8EA89D", 5200, 4800, "high_key_pastel", "soft_3color_stage", "disciplined 3-color cream/sage/apricot stage keeps focus on micro-acting"),
        ColorScriptCue("pastel_3color_stage_b", "#E8DFD1", "#E0916F", "#8EA89D", 5000, 4600, "high_key_pastel", "soft_3color_accent_lift", "apricot accent warms slightly during the micro-expression gag"),
        ColorScriptCue("pastel_3color_stage_c", "#E5DCD0", "#C9886B", "#819C91", 5300, 4700, "high_key_pastel", "soft_3color_close", "sage shadow steadies the frame while corner gag pays off"),
    ),
    "absurd_workplace_inversion": (
        ColorScriptCue("epic_trailer_gold", "#C99A3B", "#D6622A", "#1E242B", 3600, 6200, "cinematic_rich", "high_key_trailer_drama", "mock-blockbuster opening grades mundane action as epic gold"),
        ColorScriptCue("fluorescent_grey_flop", "#9AA1A6", "#C4B99B", "#5F666C", 5900, 5600, "desaturated_flat", "deadpan_office_wash", "turn smash-cuts from epic gold into desaturated grey office reality"),
        ColorScriptCue("dry_beige_punchline", "#B5ADA0", "#D69F3A", "#555A5E", 5500, 5200, "muted_neutral", "dry_comedy_flat", "tiny gold accent returns strictly for the five-star punchline"),
    ),
    "optical_mystery_reversal": (
        ColorScriptCue("slate_observation", "#566B7A", "#B8C3CA", "#232B33", 5800, 6600, "cool_restrained", "crisp_optical_mid", "cool slate keeps geometric reflection cues readable"),
        ColorScriptCue("mercury_anomaly", "#8C9AA3", "#6D9CB5", "#252E36", 6400, 4800, "silver_cool", "high_edge_separation", "silver contrast heightens half-beat reflection lag"),
        ColorScriptCue("tungsten_flip_reveal", "#C88A4B", "#E2C08D", "#292420", 3500, 5800, "warm_reveal", "warm_cool_reversal", "tungsten shift announces perspective inversion at climax"),
    ),
    "kinetic_chase_match_cut": (
        ColorScriptCue("sunlit_terracotta_launch", "#B85A3A", "#E3B261", "#2B2426", 4500, 6000, "energetic_warm", "cel_graphic_punch", "warm terracotta drives forward chase velocity"),
        ColorScriptCue("cobalt_wipe_acceleration", "#315E8A", "#E06D3B", "#182230", 6200, 4200, "high_contrast_sakuga", "complementary_split", "cobalt background wipe sharpens silhouette speed lines"),
        ColorScriptCue("chalk_apex_release", "#D0CAC0", "#C94A32", "#2A2B2E", 5300, 5000, "bright_accent_pop", "impact_frame_release", "bright chalk backdrop isolates the apex hang-time pose"),
    ),
    "tactile_object_subtext": (
        ColorScriptCue("tea_paper_ochre", "#C7B18A", "#8E6C52", "#46382E", 4700, 5400, "warm_natural", "kyoani_soft_cel", "warm tea-paper tones keep handoff intimacy calm"),
        ColorScriptCue("cedar_quiet_turn", "#8C745D", "#C9734B", "#352A22", 4100, 5800, "tactile_intimate", "window_shaft_cel", "persimmon warmth lifts strictly when the hidden mark flips into view"),
        ColorScriptCue("amber_afterglow_hold", "#BFA074", "#D18854", "#3E3229", 3900, 5200, "gentle_warm", "soft_afterglow", "gentle amber holds the unspoken closing beat"),
    ),
}
