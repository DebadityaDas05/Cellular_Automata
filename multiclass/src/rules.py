"""ECA rule utilities and read-only loader for the binary study's robust rule tiers."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

MULTICLASS_ROOT = Path(__file__).resolve().parent.parent


def rule_lut(rule: int) -> np.ndarray:
    """Return length-8 uint8 lookup table indexed by (left << 2) | (center << 1) | right."""
    if not (0 <= rule <= 255):
        raise ValueError(f"ECA rule must be in [0, 255], got {rule}")
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)


def build_lut_table() -> np.ndarray:
    """Return (256, 8) uint8 lookup table for fast multi-rule indexing."""
    table = np.empty((256, 8), dtype=np.uint8)
    for r in range(256):
        for i in range(8):
            table[r, i] = (r >> i) & 1
    return table


LUT_TABLE: np.ndarray = build_lut_table()

# Literature reference annotation (used strictly for stratification/display, never filtering).
WOLFRAM_CLASS_REF: dict[int, str] = {
    0: "I", 8: "I", 32: "I", 40: "I", 128: "I", 136: "I", 160: "I", 168: "I",
    1: "II", 2: "II", 3: "II", 4: "II", 5: "II", 6: "II", 7: "II", 9: "II",
    10: "II", 11: "II", 12: "II", 13: "II", 14: "II", 15: "II", 19: "II", 23: "II",
    24: "II", 25: "II", 26: "II", 27: "II", 28: "II", 29: "II", 33: "II", 34: "II",
    35: "II", 36: "II", 37: "II", 38: "II", 42: "II", 43: "II", 44: "II", 46: "II",
    50: "II", 51: "II", 56: "II", 57: "II", 58: "II", 62: "II", 72: "II", 73: "II",
    74: "II", 76: "II", 77: "II", 78: "II", 94: "II", 104: "II", 108: "II", 130: "II",
    132: "II", 134: "II", 138: "II", 140: "II", 142: "II", 152: "II", 154: "II", 156: "II",
    162: "II", 164: "II", 170: "II", 172: "II", 178: "II", 184: "II", 200: "II", 204: "II",
    232: "II",
    18: "III", 22: "III", 30: "III", 45: "III", 60: "III", 90: "III", 105: "III",
    122: "III", 126: "III", 146: "III", 150: "III",
    41: "IV", 54: "IV", 106: "IV", 110: "IV",
}


def wolfram_class(rule: int) -> str:
    return WOLFRAM_CLASS_REF.get(int(rule), "?")


def load_robust_rules(cfg: dict) -> pd.DataFrame:
    """Load the 39 Mode-2 sync-robust rules with nested tier labels (read-only)."""
    async_csv = (MULTICLASS_ROOT / cfg["paths"]["async_robust_csv"]).resolve()
    df = pd.read_csv(async_csv)
    status_map = {
        "robust_sync_and_async_convergent": "convergent_25",
        "robust_sync_and_async_contained_active": "active_11",
        "broke_under_async": "async_broken_3",
    }
    out = df[["rule", "wolfram_ref", "final_robustness_status"]].copy()
    out["rule"] = out["rule"].astype(int)
    out["tier"] = out["final_robustness_status"].map(status_map)
    if out["tier"].isna().any():
        raise ValueError("Unmapped robustness status in async_robust_rules.csv")
    out = out.sort_values("rule").reset_index(drop=True)
    if len(out) != 39:
        raise ValueError(f"Expected 39 Mode-2 robust rules, got {len(out)}")
    return out


def class_combo_label(*rules: int) -> str:
    """Sorted Wolfram class multiset label, e.g. 'I+II+II'."""
    return "+".join(sorted(wolfram_class(r) for r in rules))


def tier_combo_label(tier_map: dict[int, str], *rules: int) -> str:
    """Coarse tier composition label using short codes C (25), A (11), B (3)."""
    short = {"convergent_25": "C", "active_11": "A", "async_broken_3": "B"}
    return "+".join(sorted(short[tier_map[int(r)]] for r in rules))
