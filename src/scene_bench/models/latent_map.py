"""Starting template for a dataset-agnostic scene model fitted with MAP EM.

Place this file in src/scene_bench/models/latent_map.py.
Method bodies are intentionally left for you to implement.

Array conventions:
    N: objects; K: candidate locations; D: latent dimensions; J: samples.
    Z:     [J, D]           fixed samples drawn from N(0, I).
    H:     [J, D + 1]       Z with a leading column of ones.
    theta: [D + 1, N * K]   one column per object-location pair.
    L:     [N, K]           observation likelihoods for one visit.

Column i * K + c of theta stores [b_i(c), phi_i(c)...].
Logits are (H @ theta).reshape(J, N, K); normalize over K only.
Object order, location order, and the coordinate frame stay fixed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ..evaluation.records import XYZ, LocationCandidate, VisitContext
from ..protocol.sessions import Session


FloatArray = NDArray[np.float64]


class SceneAdapter(Protocol):
    """The interface supplied by each dataset/observation adapter.

    Implementations can live in this same file. They define the location
    vocabulary and interpret observations and search coverage. Use known
    geometry/configuration and observed evidence, not future ground truth.
    """

    object_ids: tuple[str, ...]  # [N], stable object ordering.
    location_xyz: FloatArray   # [K, 3], representative XYZs in meters.

    def location_index(self, xyz: XYZ) -> int | None:
        """Map XYZ to a location index; return None outside the support.

        Use the same coordinate frame and mapping for observations,
        predictions, and joint scoring.
        """
        distances = np.linalg.norm(self.location_xyz - xyz, axis=1)
        min_idx = np.argmin(distances)
        return min_idx


    def observation_likelihoods(self, session: Session) -> FloatArray:
        """Return L[i, c], shape [N, K], in the ordering above.

        Values must be finite and nonnegative. Rows need not sum to one.
        No evidence: all ones. Exact location: one-hot. Reliable negative
        search: zero at excluded locations and one at the others.
        Each row must retain at least one positive value.
        """
        N = len(self.object_ids)
        K = len(self.location_xyz)
        observation_likelihoods = np.zeros((N, K))
        observed_obj_ids = [obj.id for obj in session.observed_objects]
        for obj_id in self.object_ids:
            if obj_id in observed_obj_ids:
                


@dataclass(frozen=True)
class _SceneDistribution:
    """A prior or posterior on the model's fixed latent samples.

    latent_weights[j] is the probability mass assigned to sample j.
    location_probs[j, i, c] is P(X_i=c | z_j), optionally conditioned
    on the current visit's evidence as well.
    """

    latent_weights: FloatArray  # [J], sums to 1.
    location_probs: FloatArray  # [J, N, K], sums to 1 over K.


class LatentMAPModel:
    """Learn shared parameters while retaining explicit evidence per visit.

    The annotations below describe attributes to create in __init__;
    annotations alone do not initialize them.
    """

    # Dataset interface and stable indexing.
    _scene: SceneAdapter
    _object_ids: tuple[str, ...]
    _object_index: dict[str, int]
    _location_xyz: FloatArray  # [K, 3]

    # Dimensions and fitting settings.
    _n_objects: int
    _n_locations: int
    _latent_dim: int
    _n_latent_samples: int
    _l2: float
    _em_steps: int

    # Fixed latent samples and shared learned parameters.
    _Z: FloatArray              # [J, D]
    _H: FloatArray              # [J, D + 1]
    _prior_weights: FloatArray  # [J], always 1 / J.
    _theta: FloatArray          # [D + 1, N * K]

    # One copied likelihood matrix per visit; the adapter stays fixed.
    _likelihood_history: list[FloatArray]  # Each entry is [N, K].

    # Current visit's posterior, computed before training on that visit.
    _current_visit_index: int | None
    _current_distribution: _SceneDistribution | None

    def __init__(
        self,
        *,
        scene: SceneAdapter,
        latent_dim: int = 1,
        n_latent_samples: int = 256,
        l2: float = 1.0,
        em_steps: int = 3,
        seed: int = 0,
    ) -> None:
        """Implement this method first.

        1. Validate nonempty, unique object IDs; finite location_xyz with
           shape [K, 3], K > 0; positive integer latent_dim/sample count;
           finite nonnegative l2; and a nonnegative integer em_steps.
        2. Store scene, preserve its object/location order, build the
           object-index lookup, and copy location_xyz as float64.
        3. Store N, K, D, J and the fitting settings.
        4. Use np.random.default_rng(seed) to draw Z from N(0, I).
           Keep these samples fixed across visits and EM iterations.
        5. Build H by prepending a column of ones to Z.
        6. Set prior_weights to 1 / J for every sample. Sampling from the
           Gaussian already accounts for the prior; do not weight again
           by the Gaussian density.
        7. Initialize theta: zero biases in row 0 and small random latent
           coefficients in rows 1:, so the decoder initially uses z.
        8. Initialize empty likelihood history and set both cache fields
           to None. No observations or EM fitting happen in __init__.

        l2 specifies the log-prior penalty -0.5 * l2 * sum(theta**2).
        """
        self._scene = scene
        self._object_ids = scene.object_ids
        self._object_index = {i: id_str for i, id_str in enumerate(self._object_ids)}
        self._location_xyz = scene.location_xyz

        self._n_objects = len(self._object_ids) # N objects in the scene
        self._n_locations = len(self._location_xyz) # K locations in the scene
        self._latent_dim = latent_dim # D dimensional latent
        self._n_latent_samples = n_latent_samples # J sampled latents

        # optimization parameters
        self._l2 = l2
        self._em_steps = em_steps

        rng = np.random.default_rng(seed=seed)  # Omit seed for non-reproducible results
        self._Z = rng.standard_normal((self._n_latent_samples, self.latent_dim)) # [J, D]
        self._H = np.column_stack((np.ones(self._n_latent_samples), self._Z))  # [J, D + 1]
        self._prior_weights = np.full(self._n_latent_samples, 1 / self._n_latent_samples)

        # One column for every object-location pair.
        n_columns = self._n_objects * self._n_locations

        # Row 0: biases. Rows 1 onward: latent coefficients.
        self._theta = np.zeros(
            (self._latent_dim + 1, n_columns),
            dtype=np.float64,
        )

        # Give the decoder a small initial dependence on z.
        self._theta[1:, :] = rng.normal(
            loc=0.0,
            scale=0.05 / np.sqrt(self._latent_dim),
            size=(self._latent_dim, n_columns),
        )

        self._likelihood_history = []
        self._current_visit_index = 0
        self._current_distribution = None



    # Decoder and conditioning.

    def _decoder_log_probs(self, theta: FloatArray | None = None) -> FloatArray:
        """Return unconditioned log probabilities with shape [J, N, K].

        Use self._theta unless candidate parameters are supplied.
        Form H @ theta, reshape, and apply stable log-softmax over K.
        Supplying candidate theta must not change self._theta.
        """
        raise NotImplementedError

    def _observation_likelihoods(self, session: Session) -> FloatArray:
        """Call the adapter and validate its [N, K] likelihood matrix.

        Require finite, nonnegative values and at least one positive
        entry per object. Return a float64 copy. Do not interpret room
        IDs or visible cells here; the adapter handles their meaning.
        """
        raise NotImplementedError

    def _condition(self, likelihoods: FloatArray) -> _SceneDistribution:
        """Compute the E-step distribution under the current theta.

        Return posterior weights over Z and conditional location
        probabilities for each object at each sample. All-one
        likelihoods recover the prior. Use stable log-space calculations
        and fresh output arrays. Do not change theta, history, or caches.
        """
        raise NotImplementedError

    # Learning from all recorded visits.

    def _fit_map_em(self) -> None:
        """Run em_steps iterations, warm-starting from the current theta.

        E-step: recompute distributions for every historical likelihood
        matrix under the same current theta.
        M-step: hold those distributions fixed and improve their weighted
        decoder log scores, adding the l2 prior penalty once.
        Keep Z and H fixed and preserve the current visit's cached
        pre-training posterior. With em_steps=0, make no parameter update.
        """
        raise NotImplementedError

    # Existing ScenePredictionModel interface.

    def observe(self, session: Session) -> None:
        """Condition on this visit, then train for subsequent visits.

        Build likelihoods and compute the posterior before training.
        Cache that distribution with visit_index=len(_likelihood_history),
        append a copy of the likelihoods, and run _fit_map_em().
        This assumes observe is called once per visit, starting at index 0.
        """
        raise NotImplementedError

    def predict(
        self, context: VisitContext
    ) -> Mapping[str, tuple[LocationCandidate, ...]]:
        """Use _distribution_for, marginalize z, and rank locations.

        Return each object's candidates in descending probability order,
        using _location_xyz for coordinates and marginal probabilities
        for confidences.
        """
        raise NotImplementedError

    # Joint sampling and scoring.

    def sample_scene(
        self, context: VisitContext, rng: np.random.Generator
    ) -> dict[str, XYZ]:
        """Use _distribution_for and draw one shared latent index.

        Then draw one location per object using that index's conditional
        probabilities. Return the representative XYZ for each location.
        """
        raise NotImplementedError

    def joint_log_prob(
        self, context: VisitContext, locations: Mapping[str, XYZ]
    ) -> float:
        """Score the supplied object subset using _distribution_for.

        Map XYZs through scene.location_index and integrate over one
        shared latent index. Unspecified objects are marginalized out;
        an empty subset has log probability 0. Reject unknown object IDs;
        return -inf for a location outside the support. This scores
        discrete location/bin probability mass, not continuous density.
        """
        raise NotImplementedError

    def _distribution_for(self, context: VisitContext) -> _SceneDistribution:
        """Select the cached current posterior or the next visit's prior.

        Match the posterior cache using context.visit_index. For the next
        visit (index=len(_likelihood_history)), use uniform prior latent
        weights and the current decoder's unconditioned probabilities.
        Reject other visit indices. All prediction methods use this helper
        so cached posterior weights are paired with cached probabilities.
        """
        raise NotImplementedError