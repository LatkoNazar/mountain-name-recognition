"""Nested selection preserving all 448 original slot assignments."""

import random
from homonym_data import NAMES, generate

DOSES = (0, 64, 128, 256, 448)
SEEDS = (42, 17, 73)


def variant(n):
    return {0: "voice", 448: "homonym"}.get(n, f"dose{n}")


def name_order():
    rng = random.Random(41651)
    order = []
    for block in range(4):
        for family in range(4):
            for j in range(2):
                many = family == block and j == 0
                eligible = [
                    x
                    for i, x in enumerate(NAMES)
                    if i % 4 == family and (" " in x) == many and x not in order
                ]
                order.append(rng.choice(eligible))
    return order + [x for x in NAMES if x not in order]


def selected(n):
    if n not in DOSES:
        raise ValueError(n)
    names = set(name_order()[: n // 8])
    return [i for i, r in enumerate(generate()) if r["name"] in names]


def subset(full, n):
    slots = list(full)
    if len(slots) != 448:
        raise ValueError("Expected frozen 448 substitutions")
    return {slots[i]: full[slots[i]] for i in selected(n)}
