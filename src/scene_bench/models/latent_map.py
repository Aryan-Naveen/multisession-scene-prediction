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

from collections.abc import Sequence

from ..datasets.gridworld import Grid

from scipy.optimize import minimize


FloatArray = NDArray[np.float64]


class SceneAdapter(Protocol):
    """The dataset-independent interface expected by LatentMAPModel."""

    object_ids: tuple[str, ...]  # [N], fixed object ordering.
    location_xyz: FloatArray   # [K, 3], fixed candidate ordering.

    def location_index(self, xyz: XYZ) -> int | None:
        """Map XYZ to a candidate index, or None outside the support."""
        ...

    def observation_likelihoods(self, session: Session) -> FloatArray:
        """Return nonnegative likelihoods [N, K]; rows need not sum to one."""
        ...


class GridworldAdapter(SceneAdapter):
    """Gridworld implementation using exact detections in visible cells.

    One candidate is one grid cell, represented by its center in XYZ.
    Only grid geometry and the chosen object IDs are needed.
    """

    def __init__(self, *, grid: Grid, object_ids: Sequence[str]) -> None:
        if grid.width <= 0 or grid.height <= 0:
            raise ValueError("Grid dimensions must be positive.")
        if not np.isfinite(grid.cell_m) or grid.cell_m <= 0:
            raise ValueError("Grid cell size must be finite and positive.")

        self.object_ids = tuple(object_ids)
        if not self.object_ids or len(set(self.object_ids)) != len(self.object_ids):
            raise ValueError("Provide a nonempty sequence of unique object IDs.")

        self._grid = grid
        self._object_index = {
            object_id: i for i, object_id in enumerate(self.object_ids)
        }

        # Include every cell: objects can sit on furniture cells too.
        self._cells = grid.cells()
        self._cell_index = {
            cell: c for c, cell in enumerate(self._cells)
        }
        self.location_xyz = np.array(
            [grid.xyz((col + 0.5, row + 0.5)) for col, row in self._cells],
            dtype=np.float64,
        )

    def location_index(self, xyz: XYZ) -> int | None:
        """Return the index of the containing cell in grid.cells() order."""
        x, y, z = xyz

        if not np.isfinite((x, y, z)).all():
            return None

        # This dataset uses the x/z plane at y=0, in meters.
        if abs(y) > 1e-8:
            return None

        cell_m = self._grid.cell_m
        if not (
            0.0 <= x < self._grid.width * cell_m
            and 0.0 <= z < self._grid.height * cell_m
        ):
            return None

        col = int(np.floor(x / cell_m))
        row = int(np.floor(z / cell_m))
        return self._cell_index.get((col, row))

    def observation_likelihoods(self, session: Session) -> FloatArray:
        """Encode positive detections and visible-cell negative evidence."""
        N = len(self.object_ids)
        K = len(self._cells)

        # Initially, the evidence rules out no object-location pair.
        likelihoods = np.ones((N, K), dtype=np.float64)

        # Exclude searched cells; observed objects get their own rows below.
        try:
            visible_indices = [
                self._cell_index[cell] for cell in session.visible_cells
            ]
        except KeyError as exc:
            raise ValueError(
                f"Visible cell is outside this grid: {exc.args[0]}"
            ) from exc

        likelihoods[:, visible_indices] = 0.0

        for obj in session.observed_objects:
            i = self._object_index.get(obj.id)
            if i is None:
                continue  # The session may include objects we are not modeling.

            c = self.location_index(obj.position_xyz)
            if c is None:
                raise ValueError(
                    f"Observed object {obj.id!r} is outside the grid support: "
                    f"{obj.position_xyz}"
                )

            # A positive detection fixes this object's location.
            likelihoods[i, :] = 0.0
            likelihoods[i, c] = 1.0

        impossible = np.flatnonzero(~likelihoods.any(axis=1))
        if impossible.size:
            ids = [self.object_ids[i] for i in impossible]
            raise ValueError(f"No possible location remains for objects: {ids}")

        return likelihoods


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
        self._object_index = {id_str: i for i, id_str in enumerate(self._object_ids)}
        self._location_xyz = np.array(
            scene.location_xyz,
            dtype=np.float64,
            copy=True,
        )

        self._n_objects = len(self._object_ids) # N objects in the scene
        self._n_locations = len(self._location_xyz) # K locations in the scene
        self._latent_dim = latent_dim # D dimensional latent
        self._n_latent_samples = n_latent_samples # J sampled latents

        # optimization parameters
        self._l2 = l2
        self._em_steps = em_steps

        rng = np.random.default_rng(seed=seed)  # Omit seed for non-reproducible results
        self._Z = rng.standard_normal((self._n_latent_samples, self._latent_dim)) # [J, D]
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
        self._current_visit_index = None
        self._current_distribution = None



    # Decoder and conditioning.

    def _decoder_log_probs(self, theta: FloatArray | None = None) -> FloatArray:
        """Return unconditioned log probabilities with shape [J, N, K].

        Use self._theta unless candidate parameters are supplied.
        Form H @ theta, reshape, and apply stable log-softmax over K.
        Supplying candidate theta must not change self._theta.
        """
        if theta is None:
            theta = self._theta
        scores = (self._H @ theta).reshape((self._n_latent_samples, self._n_objects, self._n_locations)) # J, N, K
        max_scores = np.max(scores, axis=-1, keepdims=True)  # [J, N, 1]
        shifted_scores = scores - max_scores               # [J, N, K]

        # Compute the log of the sum of exponentiated scores.
        log_normalizer = np.log(
            np.sum(np.exp(shifted_scores), axis=-1, keepdims=True)
        )  # [J, N, 1]

        # Normalize, keeping the result in log space.
        return shifted_scores - log_normalizer  # [J, N, K]


    def _observation_likelihoods(self, session: Session) -> FloatArray:
        """Call the adapter and validate its [N, K] likelihood matrix.

        Require finite, nonnegative values and at least one positive
        entry per object. Return a float64 copy. Do not interpret room
        IDs or visible cells here; the adapter handles their meaning.
        """
        return self._scene.observation_likelihoods(session)

    def _condition(self, likelihoods: FloatArray) -> _SceneDistribution:
        """Compute the E-step posterior on the fixed latent samples."""
        likelihoods = np.asarray(likelihoods, dtype=np.float64)
        expected_shape = (self._n_objects, self._n_locations)

        if likelihoods.shape != expected_shape:
            raise ValueError(
                f"Expected likelihoods with shape {expected_shape}, "
                f"got {likelihoods.shape}."
            )
        if not np.isfinite(likelihoods).all() or np.any(likelihoods < 0):
            raise ValueError("Likelihoods must be finite and nonnegative.")
        if not np.all(np.any(likelihoods > 0, axis=1)):
            raise ValueError("Each object needs at least one possible location.")

        # 1. Combine decoder probabilities with the observation likelihoods.
        log_likelihoods = np.full(expected_shape, -np.inf, dtype=np.float64)
        np.log(likelihoods, out=log_likelihoods, where=likelihoods > 0)

        log_weighted = (
            self._decoder_log_probs() + log_likelihoods[None, :, :]
        )  # [J, N, K]

        # 2. Normalize locations separately for each latent sample and object.
        shift = np.max(log_weighted, axis=2, keepdims=True)  # [J, N, 1]
        if not np.isfinite(shift).all():
            raise ValueError("Decoder and evidence must give finite normalizers.")

        location_probs = np.exp(log_weighted - shift)  # Initially scaled weights.
        normalizer = np.sum(location_probs, axis=2, keepdims=True)
        location_probs /= normalizer                  # [J, N, K]

        # Restore the shift to obtain log m[j, i] without forming tiny m values.
        log_m = (shift + np.log(normalizer)).squeeze(axis=2)  # [J, N]

        # 3. Weight each latent sample by its evidence across all objects.
        log_latent_weights = (
            np.log(self._prior_weights) + np.sum(log_m, axis=1)
        )  # [J]

        log_latent_weights -= np.max(log_latent_weights)
        latent_weights = np.exp(log_latent_weights)
        latent_weights /= np.sum(latent_weights)

        return _SceneDistribution(
            latent_weights=latent_weights,  # [J]
            location_probs=location_probs,  # [J, N, K]
        )

def _fit_map_em(self) -> None:
    """Fit the decoder with batch MAP EM on the fixed latent samples.

    Each iteration recomputes all historical posteriors, then improves the
    M-step objective using their fixed expected counts. An improving partial
    optimizer solve is accepted. Only self._theta is updated; the current
    visit's cached pre-training posterior is preserved.
    """
    if not self._likelihood_history or self._em_steps == 0:
        return

    theta_shape = self._theta.shape

    for _ in range(self._em_steps):
        # E-step: use the same current theta for every recorded visit.
        expected_counts = np.zeros(
            (
                self._n_latent_samples,
                self._n_objects,
                self._n_locations,
            ),
            dtype=np.float64,
        )

        for likelihoods in self._likelihood_history:
            posterior = self._condition(likelihoods)
            expected_counts += (
                posterior.latent_weights[:, None, None]
                * posterior.location_probs
            )

        count_totals = expected_counts.sum(
            axis=2, keepdims=True
        )  # [J, N, 1]

        # M-step: these counts stay fixed while candidate theta changes.
        def objective_and_gradient(
            flat_theta: FloatArray,
        ) -> tuple[float, FloatArray]:
            candidate_theta = flat_theta.reshape(theta_shape)

            log_probs = self._decoder_log_probs(candidate_theta)  # [J, N, K]
            probs = np.exp(log_probs)

            loss = (
                -np.sum(expected_counts * log_probs)
                + 0.5 * self._l2 * np.sum(candidate_theta**2)
            )

            score_gradient = count_totals * probs - expected_counts

            gradient = (
                self._H.T
                @ score_gradient.reshape(self._n_latent_samples, -1)
            )
            gradient += self._l2 * candidate_theta

            # SciPy expects a scalar loss and a one-dimensional gradient.
            return float(loss), gradient.ravel()

        initial_theta = self._theta.ravel().copy()
        initial_loss, _ = objective_and_gradient(initial_theta)

        if not np.isfinite(initial_loss):
            raise RuntimeError("The initial M-step loss is not finite.")

        result = minimize(
            objective_and_gradient,
            initial_theta,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": 200,
                "ftol": 1e-10,
                "gtol": 1e-6,
            },
        )

        if not np.isfinite(result.x).all():
            raise RuntimeError(
                f"M-step produced invalid parameters: {result.message}"
            )

        # Re-evaluate the returned point before accepting it.
        final_loss, final_gradient = objective_and_gradient(result.x)

        if (
            not np.isfinite(final_loss)
            or not np.isfinite(final_gradient).all()
        ):
            raise RuntimeError(
                f"M-step produced an invalid objective: {result.message}"
            )

        if final_loss > initial_loss:
            # Keep the current parameters if the candidate makes loss worse.
            break

        # A valid improving step is useful even if the iteration limit was hit.
        self._theta = result.x.reshape(theta_shape).copy()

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