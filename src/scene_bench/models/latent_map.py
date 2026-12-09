from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from numpy.typing import NDArray
import numpy as np

from ..datasets.gridworld import Grid
from ..evaluation.records import XYZ, LocationCandidate, VisitContext
from ..protocol.sessions import Session




@dataclass(frozen=True)
class _SceneDistribution:
    latent_weights: NDArray[np.float64]  # [latent settings]
    cell_probs: NDArray[np.float64]      # [latent settings, objects, cells]


class LatentMAPModel:
    def __init__(
        self,
        *,
        grid: Grid,
        object_ids: Sequence[str],
        latent_dim: int = 1,
        quadrature_order: int = 15,
        l2: float = 1.0,
        em_steps: int = 3,
        seed: int = 0,
    ) -> None:
        """Initialize the cell vocabulary, quadrature, and decoder parameters."""

    # Existing ScenePredictionModel interface

    def observe(self, session: Session) -> None:
        """Condition on this visit, then train the decoder for the next visit."""


    def predict(
        self, context: VisitContext
    ) -> Mapping[str, tuple[LocationCandidate, ...]]:
        """Marginalize the latent and rank each object's cells."""

    # Joint prediction and evaluation

    def sample_scene(
        self, context: VisitContext, rng: np.random.Generator
    ) -> dict[str, XYZ]:
        """Draw one shared latent node, then one cell per object."""

    def joint_log_prob(
        self, context: VisitContext, locations: Mapping[str, XYZ]
    ) -> float:
        """Score a hidden arrangement by integrating over the shared latent."""

    # Inference and fitting

    def _allowed_cells(self, session: Session) -> np.ndarray:
        """Return a boolean mask of shape [objects, cells]."""

    def _condition(self, allowed: np.ndarray) -> _SceneDistribution:
        """Compute latent weights and cell probabilities under the current decoder."""


    def _fit_map_em(self) -> None:
        """Refit the decoder from recorded visits, warm-starting from current weights."""

    def _distribution_for(self, context: VisitContext) -> _SceneDistribution:
        """Return the cached current-visit posterior or the next visit's prior."""