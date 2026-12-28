"""C05C perturbations, paired stress profiles, and an independent calibration replay."""

from dataclasses import dataclass

import numpy as np

from Implementation.Limited_Data_Evaluation.common import SEED
from Implementation.Measurement_Robustness.measurement_errors import LABEL_SCENARIOS, SCENARIOS, label_perturb, perturb


ANCHORS = {
    "capacity_noise": .10, "capacity_common_gain": .50, "origin_capacity_bias": .25,
    "capacity_linear_drift": .50, "capacity_quantization": 10, "thermal_noise": .50,
    "thermal_bias": .50, "thermal_quantization": 1, "throughput_gain": 10, "time_quantization": 6,
    "optional_missing": .25, "cold_thermal_outage": 1, "latest_reference_missing": .25,
}
# The order matters: capacity drift uses the original clock and rounding is applied last to Ah.
CAPACITY = (("capacity_noise", .10), ("origin_capacity_bias", .25), ("capacity_linear_drift", .50),
            ("capacity_quantization", 10), ("time_quantization", 6))
INSTRUMENT = CAPACITY + (("thermal_bias", .50), ("throughput_gain", 10), ("optional_missing", .25))
OUTAGE = INSTRUMENT + (("latest_reference_missing", .25),)
COMBINED = {"capacity_joint": CAPACITY, "instrument_joint": INSTRUMENT, "outage_joint": OUTAGE,
            "outage_joint_recalibrated": OUTAGE}


@dataclass(frozen=True)
class Profile:
    key: str
    category: str
    family: str
    level: float
    unit: str
    realization: int
    policy: bool


def catalog(draw):
    yield Profile("clean", "clean", "clean", 0, "none", 0, True)
    for family, (levels, unit, repeats) in SCENARIOS.items():
        for level in levels:
            yield Profile(f"{family}@{level:g}", "input", family, level, unit, draw % repeats,
                          level == ANCHORS[family])
    for family in COMBINED:
        yield Profile(family, "combined", family, 0, "recipe", draw % 2, True)


def changed(frame, profile, fold, draw, calibration=False):
    valid = np.ones(len(frame), dtype=bool)
    if profile.category == "clean":
        return frame, valid
    if profile.category == "input":
        index = tuple(SCENARIOS).index(profile.family)
        rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, index, profile.realization]))
        return perturb(frame, profile.family, profile.level, profile.realization, rng)
    edited = frame
    for family, level in COMBINED[profile.family]:
        index = tuple(SCENARIOS).index(family)
        salt = 812 if calibration else 1103
        rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, index, draw, salt]))
        edited, stage_valid = perturb(edited, family, level, profile.realization, rng)
        valid &= stage_valid
    return edited, valid


def label_cases(frame, fold, draw):
    for index, (family, (levels, unit, repeats)) in enumerate(LABEL_SCENARIOS.items()):
        realization = draw % repeats
        for level in levels:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, fold, index, realization]))
            yield family, level, unit, realization, label_perturb(frame, family, level, realization, rng)
