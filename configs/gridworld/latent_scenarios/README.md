# Latents driving scene arrangements

Nine self-contained gridworld JSON configs using the existing loader, trajectory
sampler, and model interface. Copy this directory into `configs/gridworld/`.
No changes to the simulator or model are required to load them.

Validated against repository revision
`aa4d00232441b7a34f39d15ab8ce0d389c10159d` on branch
`feat/latent_synthetic_dataset`.

## Start with these comparisons

1. **Shared vs independent:** `shared_routines_iid.json` and
   `independent_routines_iid.json`. Every object's long-run location distribution
   is identical, but only the shared scene contains cross-object information.
2. **Two independent routines:** `two_factors_iid.json`. Keys and backpack share
   one routine; mug and bowl share another. The book moves independently.
3. **Higher-order structure:** `parity_three_objects_iid.json`, compared with the
   same independent control. All one-object and two-object distributions match
   the control; the keys/mug/book joint distribution differs.

These are diagnostic datasets, not a claim that the current latent decoder will
win on every scenario. In particular, parity is a deliberately difficult test
of its representation and learning procedure.

## The nine scenarios

| Config | Arrangement process | Main question |
| --- | --- | --- |
| `shared_routines_iid.json` | Two equally likely routines. All five objects use their corresponding state-0 or state-1 location distribution together. | Can observations of other objects identify the current routine? |
| `independent_routines_iid.json` | Each object independently chooses between the same two location distributions with equal probability. | Does the model avoid inventing dependencies when other objects provide no extra information? |
| `partial_coupling_iid.json` | Only keys and backpack follow the shared routine. Bowl, mug, and book make independent 50/50 choices. | Can the model distinguish useful cues from unrelated movers? |
| `two_factors_iid.json` | Keys/backpack share one binary factor; mug/bowl share an independent binary factor. Book is independent. | Can the model learn multiple groups that change separately? |
| `parity_three_objects_iid.json` | Independent bits choose the keys and mug states; their XOR chooses the book state. Bowl/backpack are independent. | Can the model capture a dependency that is absent from every pairwise marginal? |
| `noisy_routines_iid.json` | Two equally likely routines. Each object independently follows its routine's preferred state with probability 0.75, otherwise it uses the other state. | Can the model combine imperfect or conflicting cues without becoming overconfident? |
| `rare_shared_routine_iid.json` | All objects change together, but the two routines occur with probabilities 0.9 and 0.1. | Can the model recognize an infrequent coordinated rearrangement? |
| `rare_independent_iid.json` | Each object independently chooses state 0 with probability 0.9 and state 1 with probability 0.1. | Is rare-routine performance explained by shared information or merely individual frequency? |
| `shared_routines_persistent.json` | Same arrangements and stationary frequencies as shared iid; only mood persistence changes to 0.8. | How does a temporal regime favor last-seen and expose the value of modeling transitions? |

The first six scenarios and the persistent scenario have exactly the same
one-object location distributions. The two rare scenarios form a separate
exactly matched pair. The equality concerns the generating distributions;
finite sampled datasets need not have identical empirical histograms.

`two_factors_iid.json` encodes two independent bits by enumerating all four
combinations as equally weighted categorical moods. This works with the
existing single-mood sampler. The model receives observations, not the true
mood IDs or the factor assignments.

## What state 0 and state 1 mean

Each object has two Gaussian anchor distributions. All files use the same
16 x 16 grid, four rooms, doors, furniture, five objects, and 0.5 m cell size.
Means and sigma in the JSON are in **grid-cell units**, not meters.

| Object | State 0 mean | State 1 mean |
| --- | --- | --- |
| keys | (3.5, 2.5) | (12.5, 2.5) |
| bowl | (11.5, 9.5) | (4.5, 9.5) |
| mug | (10.5, 4.5) | (5.5, 4.5) |
| book | (3.5, 12.5) | (12.5, 12.5) |
| backpack | (5.5, 13.5) | (10.5, 13.5) |

Every component uses sigma = 0.6 cells = 0.3 m. Each pair of means is reflected
across the center of the grid, giving the two discretized Gaussian components
equal normalization constants. This makes the stated mixture probabilities
exact even though the loader normalizes a mixture after truncation to the grid.

States are object-specific: state 0 does not mean "left" for every object.
Locations are sampled within the chosen component. The Gaussian tails overlap;
component states do not impose disjoint spatial supports or exact coordinates.
The minimum distance between an object's two anchors is 2.5 m, so the two
1 m evaluation neighborhoods centered at those anchors do not overlap.

The anchors are deliberately spread across rooms. In the parity case, keys
and mug are in the upper rooms while book is in the lower rooms. Whether a
particular trajectory supplies useful cues while leaving a target hidden must
still be checked in the generated sessions.

## The parity example

The following component-state combinations are equally likely:

| Keys | Mug | Book |
| --- | --- | --- |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Knowing only the keys' component state does not identify the book's state.
Knowing both keys and mug states determines it. Every pair is nevertheless
independent. This remains exact for pairwise location distributions after
Gaussian emission noise, although identifying a component from a sampled
coordinate is not perfectly certain.

Evaluate the actual available evidence: a negative observation can provide
information about a cue object even when that object was not positively seen.
Do not equate "one positively detected cue" with "information about one bit."

For checking the construction, if A_i and B_i are the two normalized component
PMFs, let s_i = (A_i + B_i)/2 and d_i = (A_i - B_i)/2. The keys/mug/book joint
PMF is s_1*s_2*s_3 + d_1*d_2*d_3. Marginalizing any one object removes the
second term because each d_i sums to zero. The independent control has only
the first term.

## Persistence is persistence of the routine

The existing generator keeps the previous mood with probability p and otherwise
redraws from the base mood distribution pi. Therefore:

    P(next mood = b | current mood = a) = p * 1[a == b] + (1 - p) * pi[b]

At p = 0.8 with two equal moods, the actual probability of repeating the same
mood is 0.9 and the expected run length is 10 visits. The stationary mood
distribution remains 50/50. **Object coordinates are resampled every visit,**
including visits where the mood repeats. This scenario tests temporal regime
information; it does not make objects stay at exactly the same coordinate.

The current latent-map model does not explicitly model this transition law.
Last-seen can therefore be more competitive here than in the iid scenario.

## Run an experiment

From the repository root:

```bash
uv run scene-bench experiment \
  --config configs/gridworld/latent_scenarios/shared_routines_iid.json \
  --days 7 \
  --world-seed 0 \
  --seed 0 \
  --models last-seen histogram latent-map \
  --hit-radius 1.0 \
  --out runs/shared-routines-iid-w0-s0
```

Open `runs/shared-routines-iid-w0-s0/viewer.html` for the existing interactive
viewer. The command also saves the dataset, per-model predictions, reports,
and existing oracle references. Replace the config and output paths to run
another scenario. The JSON controls the data, not latent-map hyperparameters.

Seven days is useful for an initial visual check. Use multiple world seeds and
visit-plan seeds for comparisons, and extend to 30 or more days when studying
rare routines or persistent regimes. Monitor actual rare-state and transition
counts rather than assuming a short run contains enough examples. Longer runs
also increase the cost of the current history-based EM training procedure.

For a matched comparison, keep observation settings and visit-plan seeds the
same. Identical geometry yields the same robot trajectories and visible cells.
Object arrangements and which objects are observed can still differ. Shared
random seeds do not imply identical placement noise across all configs.

## What to report

- Score hidden targets after observing the visit, alongside prior performance.
  Keep the initialization visit excluded as in the existing evaluation.
- Pair each model comparison on the exact same generated sessions and target
  rows. Compare across seeds, not just the best seed. Keep routine labels in
  evaluation metadata; do not give them to the learned model.
- For a clean correlation claim, give the independent baseline the same
  positive and negative visibility evidence as the latent model. In the
  inspected revision, the histogram's visibility filter compares incompatible
  coordinate keys and needs correction before it is an evidence-matched
  control. These configs do not modify that baseline.
- The shared/independent pair isolates whether cross-object information exists.
  Partial coupling tests irrelevant cues; the factorial scene tests independent
  groups; the parity scene tests information absent from pairwise marginals.
- For noisy routines, likelihood/calibration metrics are useful alongside hit
  rates: even a known mood leaves independent component-choice uncertainty.
- For the rare shared routine, show overall results plus common/rare results
  and sample counts, using the true mood only for evaluation stratification.
  The rare independent control has no single global rare mood. Select tuning
  settings on separate seeds from the reported results.
- If joint log likelihood is available, compare the model's joint probability
  to the product of its own marginal probabilities on the same hidden subset.
  This directly tests whether retaining the shared latent improves joint
  predictions. Normalize per hidden object and preserve impossible-event
  handling consistently across methods.
- Treat the existing oracle according to the information it receives. A
  true-mood oracle is privileged; it is not automatically an evidence-matched
  Bayes-optimal ceiling for every reported metric.

The metric suggestions above do not assume new metric code has already been
added. This pack contains no model-performance measurements.

## Contents and reproducibility

- Nine JSON scenario files: directly loadable, with no external dependencies.
- `scenario_overview.png`: component probabilities for each mood and object.
- `VALIDATION.md`: loader, distribution, and observation checks.
- `build_scenarios.py`: optional fixture-generation helper. It reads the
  geometry from the repository's existing `configs/gridworld/two_moods_simple.json`.
  Running it rewrites the nine fixtures, including any local edits to them.

