# SPDX-License-Identifier: Apache-2.0
"""Thin backward-compatibility facade for K=5 divergent ideation."""

from __future__ import annotations

from koma_h3.wish_brain._concept_engine import (
    FIRST_PRINCIPLES_OPERATORS,
    ConceptTreatment,
    DivergentSelectionResult,
    apply_first_principles_operator,
    generate_divergent_concepts,
)

__all__ = [
    "ConceptTreatment",
    "DivergentSelectionResult",
    "FIRST_PRINCIPLES_OPERATORS",
    "apply_first_principles_operator",
    "generate_divergent_concepts",
]
