"""Elementary Cellular Automata (ECA) rule utilities and canonical 88 minimal representatives."""

from __future__ import annotations

import numpy as np


def rule_lut(rule: int) -> np.ndarray:
    """Return length-8 uint8 lookup table indexed by (left << 2) | (center << 1) | right."""
    if not (0 <= rule <= 255):
        raise ValueError(f"ECA rule must be in [0, 255], got {rule}")
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)


def reflect_rule(rule: int) -> int:
    """Left-right spatial reflection symmetry L(R)."""
    out = 0
    for idx in range(8):
        left = (idx >> 2) & 1
        center = (idx >> 1) & 1
        right = idx & 1
        reflected_idx = (right << 2) | (center << 1) | left
        out |= ((rule >> reflected_idx) & 1) << idx
    return out


def complement_rule(rule: int) -> int:
    """0 <-> 1 state complementation symmetry C(R)."""
    out = 0
    for idx in range(8):
        comp_idx = idx ^ 0b111
        bit = (rule >> comp_idx) & 1
        out |= (1 - bit) << idx
    return out


def symmetry_orbit(rule: int) -> tuple[int, ...]:
    """Return sorted unique rules equivalent to `rule` under {I, L, C, LC}."""
    r_l = reflect_rule(rule)
    r_c = complement_rule(rule)
    r_lc = complement_rule(r_l)
    return tuple(sorted({rule, r_l, r_c, r_lc}))


def get_minimal_rules() -> list[int]:
    """Return the 88 Wolfram minimal representative ECA rules in ascending order."""
    reps = sorted({min(symmetry_orbit(r)) for r in range(256)})
    if len(reps) != 88:
        raise RuntimeError(f"Expected 88 minimal ECA representatives, got {len(reps)}")
    return reps


MINIMAL_RULES: list[int] = get_minimal_rules()

# Literature reference annotation (Li & Packard 1990 / Wolfram 1984 / standard minimal-rep mapping).
# Used ONLY for display/annotation in plots and tables — NEVER used inside simulation or gating logic.
WOLFRAM_CLASS_REF: dict[int, str] = {
    # Class I (uniform/homogeneous fixed point)
    0: "I", 8: "I", 32: "I", 40: "I", 128: "I", 136: "I", 160: "I", 168: "I",
    # Class II (periodic / stable localized structures)
    1: "II", 2: "II", 3: "II", 4: "II", 5: "II", 6: "II", 7: "II", 9: "II",
    10: "II", 11: "II", 12: "II", 13: "II", 14: "II", 15: "II", 19: "II", 23: "II",
    24: "II", 25: "II", 26: "II", 27: "II", 28: "II", 29: "II", 33: "II", 34: "II",
    35: "II", 36: "II", 37: "II", 38: "II", 42: "II", 43: "II", 44: "II", 46: "II",
    50: "II", 51: "II", 56: "II", 57: "II", 58: "II", 62: "II", 72: "II", 73: "II",
    74: "II", 76: "II", 77: "II", 78: "II", 94: "II", 104: "II", 108: "II", 130: "II",
    132: "II", 134: "II", 138: "II", 140: "II", 142: "II", 152: "II", 154: "II", 156: "II",
    162: "II", 164: "II", 170: "II", 172: "II", 178: "II", 184: "II", 200: "II", 204: "II",
    232: "II",
    # Class III (chaotic / aperiodic)
    18: "III", 22: "III", 30: "III", 45: "III", 60: "III", 90: "III", 105: "III",
    122: "III", 126: "III", 146: "III", 150: "III",
    # Class IV (complex / localized propagating structures)
    41: "IV", 54: "IV", 106: "IV", 110: "IV",
}


def wolfram_class_label(rule: int) -> str:
    """Return literature Wolfram class annotation for a minimal representative rule."""
    return WOLFRAM_CLASS_REF.get(min(symmetry_orbit(rule)), "?")


def build_directed_pairs(rules: list[int] | None = None) -> list[tuple[int, int]]:
    """Return all directed pairs (base, foreign) with base != foreign."""
    rs = MINIMAL_RULES if rules is None else rules
    return [(a, b) for a in rs for b in rs if a != b]
