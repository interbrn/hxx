"""The numbered experiment catalog. Names are also independent run names."""

from dataclasses import dataclass, field
from itertools import combinations


@dataclass(frozen=True)
class Experiment:
    number: int
    name: str
    kind: str
    reference: str
    changes: dict = field(default_factory=dict)


def train(number, name, reference="P2P4_cross", **changes):
    return Experiment(number, name, "train", reference, changes)


def probe(number, name, **changes):
    return Experiment(number, name, "probe", "B_mul", changes)


def output(number, name, reference, **changes):
    return Experiment(number, name, "output", reference, changes)


P3_MUL = {"p3": "multiply"}
PEAK = {"stage": "p2", "mode": "max", "local": False}
EXP = [
    train(1, "P2P4_mul", interaction=P3_MUL),
    train(2, "P2P4_add", interaction={"p3": "add"}),
    train(3, "P2P5_mul", "P2P5_cross", interaction=P3_MUL),
    train(4, "A_P2_Igate", "A_P2cross", gate="p2"),
    probe(5, "B_mul_coarse_main", mode="coarse", paths=["main"]),
    probe(6, "B_mul_coarse_product", mode="coarse", paths=["product"]),
    probe(7, "B_mul_coarse_both", mode="coarse", paths=["main", "product"]),
    probe(8, "B_mul_coarse_target", mode="region", region="target"),
    probe(9, "B_mul_coarse_background", mode="region", region="background"),
    probe(10, "B_mul_coarse_moments", mode="moments"),
    probe(11, "B_mul_ir_shift", mode="shift"),
    train(12, "A_ratio1", "A", ratio=1),
    train(13, "K_P2cross_mul", "K_P2cross", interaction=P3_MUL),
    train(14, "P2P4_Igate4", gate="p4"),
    train(15, "P2P4_mix4", mix="fixed"),
    train(16, "P2P4_select4", mix="dynamic"),
    train(17, "P2P4_mul4", interaction={"p4": "multiply"}),
    train(18, "P2P4_mul2", interaction={"p2": "multiply"}),
    train(19, "P2P4_mul24", interaction={"p2": "multiply", "p4": "multiply"}),
    train(20, "B_mul_C", "B_mul", blur_main=True),
    train(21, "B_mul_peak", "B_mul", peak=PEAK),
    train(22, "P2P4_peak", peak=PEAK),
    train(23, "P2P4_mul_Igate4", interaction=P3_MUL, gate="p4"),
    train(24, "P2P4_mul_peak", interaction=P3_MUL, peak=PEAK),
    train(25, "P2P4_align4", align="plain"),
    train(26, "P2P4_align4_gate", align="gated"),
    train(27, "B_mul_box9", "B_mul", box=9.0),
    train(28, "P2P4_box9", box=9.0),
    train(29, "Small_fire_box", "B_mul", small_box=True),
    train(30, "P2P4_peak_IRP3", peak={"stage": "p3", "mode": "max", "local": False}),
    train(31, "P2P4_peak_P4only", peak={"stage": "p3", "mode": "max", "local": True}),
    train(32, "P2P4_avg", peak={**PEAK, "mode": "mean"}),
    train(33, "P2P4_peak_IRP1", peak={"stage": "p1", "mode": "max", "local": False}),
    train(34, "B_mulBlock0", "B", interaction={"p3": "block0"}),
    train(35, "B_mulBlock100", "B", interaction={"p3": "block100"}),
    train(36, "P2P4_mulBlock50", interaction={"p3": "block50"}),
    train(37, "P2P4_mulBlock100", interaction={"p3": "block100"}),
    train(38, "L_mulBlock50", "L", interaction={"p3": "block50"}),
    output(39, "L_peak_person_B_mul_fire", "L_peak", mode="route", donors=["B_mul"]),
    output(40, "L_peak_person_P2P4_fire", "L_peak", mode="route", donors=["P2P4_cross"]),
    output(41, "E_person_B_mul_fire", "E", mode="route", donors=["B_mul"]),
    output(42, "Small_fire_peakbox", "P2P4_cross", mode="box",
           donors=["B_mul", "A_P2cross", "B_peak"]),
    output(43, "Fire_P4_score", "B_mul", mode="score"),
    output(44, "Fire_hotROI", "P2P4_cross", mode="roi"),
]

FACTORS = (
    ("mul", {"interaction": P3_MUL}),
    ("peak", {"peak": PEAK}),
    ("Igate4", {"gate": "p4"}),
    ("box9", {"box": 9.0}),
)
REMAINING = [
    ("peak", "Igate4"), ("mul", "box9"), ("peak", "box9"), ("Igate4", "box9"),
    ("mul", "peak", "Igate4"), ("mul", "Igate4", "box9"), ("mul", "peak", "box9"),
    ("peak", "Igate4", "box9"), ("mul", "peak", "Igate4", "box9"),
]
for number, names in enumerate(REMAINING, start=45):
    changes = {key: value for tag, options in FACTORS if tag in names for key, value in options.items()}
    EXP.append(train(number, "P2P4_" + "_".join(names), **changes))

# Fair controls for the historical block-product variants, using one implementation and initialization.
EXTRA_CONTROLS = [
    train(0, "B_mulBlock50", "B", interaction={"p3": "block50"}),
    train(0, "P2P4_mulBlock0", interaction={"p3": "block0"}),
]
BY_NAME = {exp.name: exp for exp in EXP + EXTRA_CONTROLS}
BY_NUMBER = {str(exp.number): exp for exp in EXP}
FACTORIAL = {"P2P4_cross"} | {
    "P2P4_" + "_".join(tag for tag, _ in subset)
    for size in range(1, len(FACTORS) + 1) for subset in combinations(FACTORS, size)
}
assert len(EXP) == len(BY_NUMBER) == 53 and len(BY_NAME) == 55
assert FACTORIAL <= (BY_NAME.keys() | {"P2P4_cross"})
