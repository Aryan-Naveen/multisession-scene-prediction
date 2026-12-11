# Scenario validation

Validated using the repository's actual gridworld loader and trajectory sampler
at revision `aa4d00232441b7a34f39d15ab8ce0d389c10159d`.
These are checks of compatibility and the designed distributions, not model
performance results.

## Exact distribution checks

Every mood/object distribution was loaded through `GridworldSpec.cell_probabilities`.
Marginals and pairwise joint distributions were computed by summing over the
configured normalized mood weights.

| Check | Result |
| --- | --- |
| All nine configs load | Passed |
| All location PMFs finite, nonnegative, and normalized | Maximum normalization residual 4.44e-16 |
| Seven balanced configs have matched unary marginals | Maximum difference 5.55e-17 |
| Rare shared/independent pair has matched unary marginals | Maximum difference 1.67e-16 |
| Independent controls have independent pairs | Passed |
| Partial coupling has only keys/backpack dependence | Other-pair independence residual at most 4.34e-19 |
| Two-factor scene has only keys/backpack and bowl/mug pair dependence | Other-pair independence residual at most 6.94e-18 |
| Parity has independent pairs but a dependent keys/mug/book triple | Pairwise residual at most 6.94e-18; a selected triple differs from the product of marginals by approximately -0.0106953 |
| Noisy routines weaken correlations while keeping marginals fixed | Pairwise mutual information approximately 0.031584 nats, versus approximately 0.69313 nats for clean shared pairs |
| Persistent scene has the intended transition and stationary law | Transition matrix [[0.9, 0.1], [0.1, 0.9]]; stationary probabilities [0.5, 0.5] |

## Observation pipeline checks

One day was generated for every config using `load_replay_days`, world seed 0,
visit-plan seed 0, and default observation settings. This produced four visits
per config, 36 sessions in total, and 180 object/visit likelihood rows.

All checks passed:

- The first visit sees all grid cells.
- All configs produce identical visit times, trajectories, and visible-cell
  masks with the same visit-plan seed and sampler settings.
- `GridworldAdapter.observation_likelihoods` returns finite, nonnegative arrays
  of shape [5, 256], with at least one feasible location per object.
- Each true object position remains feasible under its visit's observations.
- Positive detections yield one-hot likelihood rows.
- Hidden objects have zero likelihood on searched cells.

The number of hidden object/visit rows varies across configs because their
object arrangements differ, even when the robot's visible cells are identical.
Generated runs are therefore not guaranteed to contain identical target rows
across different datasets. Comparisons between models on the same dataset
should use the exact same rows.

## Command-line smoke check

The existing `experiment` command completed a one-day run of the parity config
with `last-seen`, `histogram`, and `latent-map`, using their registered defaults.
It generated the dataset, reports, predictions, oracle reference, and HTML
viewer. This verifies the end-to-end path; four visits are not a performance
comparison.
