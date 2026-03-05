"""Baseline pseudo-model definitions so they appear in leaderboard like real LLMs.

Design choices:
  - provider: "baseline"
  - modality: empty (no real model inference); represented with empty lists
  - size.parameters: encode effective search space (number of option labels considered) or heuristic complexity.
    We map:
      * random_choice -> parameters = 0 (pure stochastic)
      * frequent_choice -> parameters = {"option_vocab": "N"} (depends on option label set size)
      * stratified_random_choice -> parameters = {"option_vocab": "N", "strata": "k"}
    Since N/k unknown globally, we use symbolic placeholders.
  - pricing: "open-source"
  - version: single stable tag per baseline
  - features: minimal metadata for context

If downstream expects numeric parameter counts only, adapt mapping as needed.
"""

from schemas import (
    LanguageModel,
    ModelSize,
    ModelVersion,
    Modality,
)
from models import LLMBase


class BaselineModels(LLMBase):
    def __init__(self, provider: str = "baseline", docs: str | None = None):
        # provider must remain exactly 'baseline' for leaderboard overrides
        super().__init__(provider, docs or "")

    models = [
        LanguageModel(
            name="Random Choice",
            description="Uniform random choice over available options per question (no learning).",
            size=ModelSize(parameters=0, aunounced=True),
            # stable id must match directory name 'random_choice'
            version=ModelVersion(releases=["random_choice"], stable="random_choice"),
            modality=Modality(input_type=[], output_type=[]),
            features={
                "license": "-",
                "deterministic": False,
                "uses_training_data": False,
            },
            pricing="open-source",
        ),
        LanguageModel(
            name="Frequent Choice",
            description="Chooses single most frequent answer label across the split (global majority).",
            size=ModelSize(parameters=1, aunounced=True),
            version=ModelVersion(releases=["frequent_choice"], stable="frequent_choice"),
            modality=Modality(input_type=[], output_type=[]),
            features={
                "license": "-",
                "deterministic": True,
                "uses_training_data": False,
            },
            pricing="open-source",
        ),
        LanguageModel(
            name="Stratified Random Choice",
            description="Weighted random over labels using per-option empirical frequencies stratified by option count.",
            size=ModelSize(parameters=2, aunounced=True),
            version=ModelVersion(releases=["stratified_random_choice"], stable="stratified_random_choice"),
            modality=Modality(input_type=[], output_type=[]),
            features={
                "license": "-",
                "deterministic": False,
                "uses_training_data": False,
            },
            pricing="open-source",
        ),
    ]


__all__ = ["BaselineModels"]


