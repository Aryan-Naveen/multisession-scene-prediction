"""Rebuild the JSON fixtures using only the existing gridworld schema.

This is a fixture-generation helper. The simulator does not import it.
Run from any directory with: python path/to/build_scenarios.py
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "two_moods_simple.json"
BASE = json.loads(SOURCE.read_text())
OBJECTS = tuple(obj["id"] for obj in BASE["objects"])

# Grid-cell units; the physical cell size is 0.5 meters.
# Each state-1 center is the x reflection of its state-0 center.
# Reflection makes each pair's grid-normalization constants identical.
ANCHORS = {
    "keys": ((3.5, 2.5), (12.5, 2.5)),
    "bowl": ((11.5, 9.5), (4.5, 9.5)),
    "mug": ((10.5, 4.5), (5.5, 4.5)),
    "book": ((3.5, 12.5), (12.5, 12.5)),
    "backpack": ((5.5, 13.5), (10.5, 13.5)),
}
SIGMA = 0.6


def placement(object_id: str, state1_probability: float) -> dict:
    probabilities = (1.0 - state1_probability, state1_probability)
    return {
        "type": "gaussian_mixture",
        "components": [
            {"mean": list(center), "sigma": SIGMA, "weight": probability}
            for center, probability in zip(ANCHORS[object_id], probabilities)
            if probability > 0
        ],
    }


def mood(name: str, states: dict[str, float], weight: float = 1.0) -> dict:
    return {
        "id": name,
        "weight": weight,
        "placements": {oid: placement(oid, states[oid]) for oid in OBJECTS},
    }


def write(name: str, moods: list[dict], persistence: float = 0.0) -> None:
    config = {key: deepcopy(BASE[key]) for key in
              ("grid", "rooms", "doors", "fixed_objects", "objects")}
    config = {"name": name.replace("_", "-"), **config,
              "mood_persistence": persistence, "moods": moods}
    (HERE / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")


def main() -> None:
    shared = [mood(f"routine_{bit}", {oid: float(bit) for oid in OBJECTS})
              for bit in (0, 1)]
    write("shared_routines_iid", shared)
    write("independent_routines_iid", [mood("independent_choices", {oid: .5 for oid in OBJECTS})])

    partial = []
    for bit in (0, 1):
        states = {oid: .5 for oid in OBJECTS}
        states.update(keys=float(bit), backpack=float(bit))
        partial.append(mood(f"carry_routine_{bit}", states))
    write("partial_coupling_iid", partial)

    factorial = []
    for carry in (0, 1):
        for drink in (0, 1):
            states = {"keys": float(carry), "backpack": float(carry),
                      "mug": float(drink), "bowl": float(drink), "book": .5}
            factorial.append(mood(f"carry_{carry}_drink_{drink}", states))
    write("two_factors_iid", factorial)

    parity = []
    for cue1 in (0, 1):
        for cue2 in (0, 1):
            states = {"keys": float(cue1), "mug": float(cue2),
                      "book": float(cue1 ^ cue2), "bowl": .5, "backpack": .5}
            parity.append(mood(f"keys_{cue1}_mug_{cue2}_book_{cue1 ^ cue2}", states))
    write("parity_three_objects_iid", parity)

    noisy = [mood("routine_0", {oid: .25 for oid in OBJECTS}),
             mood("routine_1", {oid: .75 for oid in OBJECTS})]
    write("noisy_routines_iid", noisy)

    rare = [mood("usual_routine", {oid: 0.0 for oid in OBJECTS}, weight=9.0),
            mood("rare_routine", {oid: 1.0 for oid in OBJECTS}, weight=1.0)]
    write("rare_shared_routine_iid", rare)
    write("rare_independent_iid", [mood("independent_choices", {oid: .1 for oid in OBJECTS})])

    write("shared_routines_persistent", shared, persistence=.8)
    print(f"Wrote 9 configs to {HERE}")


if __name__ == "__main__":
    main()
