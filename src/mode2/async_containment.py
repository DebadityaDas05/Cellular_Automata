"""Coupled-noise (Common Random Numbers) async defect-containment robustness test for Mode 2 (m = 1).

Tests all 39 Mode-2 robust base rules A against ALL 87 other minimal rules B != A (3,393 directed pairs)
at constant N = 1024 under alpha-asynchronous updates (alpha in {0.2, 0.5, 0.8}, equalized eff. sweeps H = 250).

CRITICAL METHODOLOGICAL POINT:
Both Pure Async(A) and Mixed Async(A+B) start from the identical initial row AND share the EXACT SAME
random update coin-flip mask `upd` at every cell and clock step (Common Random Numbers). Therefore, any
nonzero difference |Async(A+B) - Async(A)| is caused strictly by the persistent foreign column B, NOT by
independent stochastic noise!

Also records `base_only_unstable` (excluding the persistent foreign cell index 511), eliminating the
false non-convergence artifact where a single blinking foreign B cell (e.g., odd rule on Rule 0's all-0
lattice) causes global fixed-point checks to return False even when all 1,023 base cells are frozen.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..mode1.pipeline import make_init_rows
from ..shared.metrics import diff_span_stats
from ..shared.rules import MINIMAL_RULES, rule_lut, wolfram_class_label
from .mode2 import MODE2_DIR, foreign_column_mask, step_mode2_batch
from ..shared.simulator import center_slice, step_sync_batch


OUT_DIR = MODE2_DIR / "async_mix"

CFG: dict[str, Any] = {
    "seed_root": 20261222,
    "lattice_size": 1024,          # Constant N = 1024
    "obs_window": 256,
    "eff_sweeps": 250,             # Matches sync T = 250 expected updates/cell
    "alphas": [0.2, 0.5, 0.8],
    "num_seeds": 12,
    "init_density": 0.5,
    "speed_tol": 0.05,
    "width_margin": 12,
    "pass_threshold": 0.90,
}


def run_coupled_async_m1(
    base_rule: int,
    foreign_rule: int,
    init_rows: np.ndarray,
    alpha: float,
    max_steps: int,
    rng: np.random.Generator,
    obs_sl: slice,
    fmask: np.ndarray,
    col_idx: int,
) -> dict[str, np.ndarray]:
    """
    Run Pure Async(A) and Mixed Async(A+B, m=1) with identical update masks (Common Random Numbers).
    """
    lut_a = rule_lut(base_rule)
    lut_b = rule_lut(foreign_rule)
    s_count, n_cells = init_rows.shape
    base_only_mask = ~fmask

    pure = init_rows.astype(np.uint8, copy=True)
    mixed = init_rows.astype(np.uint8, copy=True)

    ever_flipped = np.zeros(s_count, dtype=bool)
    max_width = np.zeros(s_count, dtype=np.int32)
    wrapped = np.zeros(s_count, dtype=bool)
    rand_f32 = rng.random

    # Cache next deterministic rule outputs to halve step calls
    nxt_p = step_sync_batch(pure, lut_a)
    nxt_m = step_mode2_batch(mixed, lut_a, lut_b, fmask)

    for _ in range(1, max_steps + 1):
        upd = rand_f32(pure.shape, dtype=np.float32) < alpha
        pure = np.where(upd, nxt_p, pure)
        mixed = np.where(upd, nxt_m, mixed)

        nxt_p = step_sync_batch(pure, lut_a)
        nxt_m = step_mode2_batch(mixed, lut_a, lut_b, fmask)

        diff = mixed != pure
        wt, ct = diff_span_stats(diff)
        ever_flipped |= ct > 0
        max_width = np.maximum(max_width, wt)
        wrapped |= diff[:, 0] | diff[:, -1]

    diff_f = mixed != pure
    final_width, final_count = diff_span_stats(diff_f)
    d_obs = diff_f[:, obs_sl]
    col_in_obs = col_idx - obs_sl.start
    ham_win = d_obs.sum(axis=1, dtype=np.float64) / float(d_obs.shape[1])
    ham_base_win = (d_obs.sum(axis=1, dtype=np.float64) - d_obs[:, col_in_obs].astype(np.float64)) / float(d_obs.shape[1] - 1)
    ham_base_all = diff_f[:, base_only_mask].mean(axis=1, dtype=np.float64)

    # Stability of base cells ONLY (excluding the persistent foreign column itself!)
    unst_m = nxt_m != mixed
    base_unst_frac = unst_m[:, base_only_mask].mean(axis=1, dtype=np.float64)
    base_frozen = ~unst_m[:, base_only_mask].any(axis=1)
    global_frozen = ~unst_m.any(axis=1)

    return {
        "ever_flipped": ever_flipped,
        "final_width": final_width,
        "max_width": max_width,
        "final_count": final_count,
        "wrapped": wrapped,
        "ham_win": ham_win,
        "ham_base_win": ham_base_win,
        "ham_base_all": ham_base_all,
        "base_unst_frac": base_unst_frac,
        "base_frozen": base_frozen,
        "global_frozen": global_frozen,
    }


def _worker(args: tuple[int, list[int], dict[str, Any]]) -> list[dict[str, Any]]:
    base_rule, foreign_rules, cfg = args
    seed_root = int(cfg["seed_root"])
    n_cells = int(cfg["lattice_size"])
    w_obs = int(cfg["obs_window"])
    eff_sweeps = int(cfg["eff_sweeps"])
    alphas = [float(a) for a in cfg["alphas"]]
    s_count = int(cfg["num_seeds"])
    density = float(cfg["init_density"])
    speed_tol = float(cfg["speed_tol"])
    width_margin = int(cfg["width_margin"])

    obs_sl = center_slice(n_cells, w_obs)
    fmask = foreign_column_mask(n_cells, None)
    col_idx = int(np.nonzero(fmask)[0][0])
    denom_speed = float(max(1, 2 * (eff_sweeps - 1)))

    init_rows = make_init_rows(seed_root, 50, base_rule, s_count, n_cells, density)

    rows: list[dict[str, Any]] = []
    for foreign_rule in foreign_rules:
        if foreign_rule == base_rule:
            continue
        for alpha in alphas:
            max_steps = int(round(eff_sweeps / alpha))
            rng = np.random.default_rng(np.random.SeedSequence([seed_root, 500, base_rule, foreign_rule, int(round(alpha * 100))]))
            res = run_coupled_async_m1(base_rule, foreign_rule, init_rows, alpha, max_steps, rng, obs_sl, fmask, col_idx)

            nt = res["ever_flipped"]
            n_nt = int(nt.sum())
            fw = res["final_width"]
            mw = res["max_width"]
            speed = np.maximum(0.0, (fw - 1.0) / denom_speed)
            healed = fw == 0
            contained = (fw <= (1 + width_margin)) | (speed <= speed_tol)

            rows.append(
                {
                    "base_rule": base_rule,
                    "foreign_rule": foreign_rule,
                    "base_class_ref": wolfram_class_label(base_rule),
                    "foreign_class_ref": wolfram_class_label(foreign_rule),
                    "async_mode": f"alpha_{alpha:.1f}",
                    "alpha": alpha,
                    "n_seeds": s_count,
                    "n_nontrivial": n_nt,
                    "wrapped_count": int(res["wrapped"].sum()),
                    "contained_rate_all": float(contained.mean()),
                    "heal_rate_all": float(healed.mean()),
                    "contained_rate_cond": float(contained[nt].mean()) if n_nt > 0 else np.nan,
                    "heal_rate_cond": float(healed[nt].mean()) if n_nt > 0 else np.nan,
                    "mean_spread_speed_cond": float(speed[nt].mean()) if n_nt > 0 else np.nan,
                    "mean_final_width_cond": float(fw[nt].mean()) if n_nt > 0 else np.nan,
                    "mean_max_width_cond": float(mw[nt].mean()) if n_nt > 0 else np.nan,
                    "mean_ham_base_win_cond": float(res["ham_base_win"][nt].mean()) if n_nt > 0 else np.nan,
                    "mean_ham_base_all_cond": float(res["ham_base_all"][nt].mean()) if n_nt > 0 else np.nan,
                    "base_only_frozen_frac": float(res["base_frozen"].mean()),
                    "global_frozen_frac": float(res["global_frozen"].mean()),
                    "base_only_unstable_mean": float(res["base_unst_frac"].mean()),
                }
            )
    return rows


def build_combined_gate(df_cont: pd.DataFrame, cfg: dict[str, Any], out_dir: Path = OUT_DIR) -> pd.DataFrame:
    pass_thr = float(cfg["pass_threshold"])
    g2 = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")
    g2_map = g2.set_index("rule").to_dict("index")

    recs: list[dict[str, Any]] = []
    for r, grp in df_cont.groupby("base_rule"):
        nt = int(grp["n_nontrivial"].sum())
        cont_c = float((grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        heal_c = float((grp["heal_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        spd_c = float((grp["mean_spread_speed_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        hb_c = float((grp["mean_ham_base_all_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        wrap_tot = int(grp["wrapped_count"].sum())
        base_froz = float(grp["base_only_frozen_frac"].mean())
        glob_froz = float(grp["global_frozen_frac"].mean())
        base_unst = float(grp["base_only_unstable_mean"].mean())

        m1_cont = float(g2_map[int(r)]["mode1_contained_cond"])
        m2_cont = float(g2_map[int(r)]["mode2_contained_cond"])
        pass_async_cont = bool(nt > 0 and cont_c >= pass_thr)
        pass_async_base_conv = bool(base_froz >= pass_thr)

        # Final combined label across ALL robustness dimensions
        if pass_async_cont and pass_async_base_conv:
            status = "robust_sync_and_async_convergent"
        elif pass_async_cont:
            status = "robust_sync_and_async_contained_active"
        elif pass_async_base_conv:
            status = "async_damage_spreads_but_freezes"
        else:
            status = "broke_under_async"

        # Per-alpha containment breakdown
        per_a = {}
        for al in [0.2, 0.5, 0.8]:
            ga = grp[grp["async_mode"] == f"alpha_{al:.1f}"]
            nta = int(ga["n_nontrivial"].sum())
            per_a[f"cont_a{int(al*10)}"] = float((ga["contained_rate_cond"].fillna(0) * ga["n_nontrivial"]).sum() / nta) if nta > 0 else np.nan
            per_a[f"base_froz_a{int(al*10)}"] = float(ga["base_only_frozen_frac"].mean())

        recs.append(
            {
                "rule": int(r),
                "wolfram_ref": wolfram_class_label(int(r)),
                "mode1_sync_contained": m1_cont,
                "mode2_sync_contained": m2_cont,
                "async_m1_contained_cond": cont_c,
                "async_m1_heal_cond": heal_c,
                "async_m1_spread_speed_cond": spd_c,
                "async_m1_ham_base_all_cond": hb_c,
                "async_base_only_frozen_frac": base_froz,
                "async_global_frozen_frac": glob_froz,
                "async_base_only_unstable_mean": base_unst,
                "wrapped_trials": wrap_tot,
                "n_nontrivial_trials": nt,
                **per_a,
                "pass_async_contained": pass_async_cont,
                "pass_async_base_convergent": pass_async_base_conv,
                "final_robustness_status": status,
            }
        )

    df_gate = pd.DataFrame(recs).sort_values(
        ["pass_async_contained", "pass_async_base_convergent", "async_m1_contained_cond", "async_base_only_frozen_frac", "rule"],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    df_gate.to_csv(out_dir / "async_robust_rules.csv", index=False)
    df_gate.to_parquet(out_dir / "async_robust_rules.parquet", index=False)
    print(f"[AsyncGate] status counts:\n{df_gate['final_robustness_status'].value_counts().to_string()}")
    return df_gate


def verify_unit() -> None:
    rng = np.random.default_rng(7)
    init = (rng.random((6, 1024)) < 0.5).astype(np.uint8)
    obs = center_slice(1024, 256)
    fm = foreign_column_mask(1024, None)
    col = int(np.nonzero(fm)[0][0])

    # 1. Self-pair (A == B) must give exact zero difference everywhere!
    res_self = run_coupled_async_m1(108, 108, init, 0.5, 200, np.random.default_rng(1), obs, fm, col)
    assert not res_self["ever_flipped"].any(), "CRN failed: A==B produced nonzero diff!"

    # 2. Rule 0 + odd Rule 1 (blinking foreign column): base cells MUST freeze & stay 100% contained!
    res0 = run_coupled_async_m1(0, 1, init, 0.5, 200, np.random.default_rng(2), obs, fm, col)
    assert (res0["final_width"] <= 1).all(), f"Rule 0+1 width should be <=1, got {res0['final_width']}"
    assert res0["base_frozen"].all(), "Rule 0+1 base cells should ALL be frozen!"
    print("Coupled-noise async containment unit checks PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Coupled-noise async m=1 containment robustness test (39x87, N=1024)")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    if args.verify:
        verify_unit()
        return

    verify_unit()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    g2 = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")
    robust_rules = sorted(g2.loc[g2["robust_mode2"], "rule"].astype(int).tolist())
    n_workers = args.workers or max(1, min(len(robust_rules), (os.cpu_count() or 4) - 2))

    print(
        f"[AsyncCont] {len(robust_rules)} robust bases x {len(MINIMAL_RULES)-1} foreign rules x "
        f"{len(CFG['alphas'])} alphas | N={CFG['lattice_size']}, H={CFG['eff_sweeps']} eff., S={CFG['num_seeds']}, workers={n_workers}"
    )
    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    tasks = [(a, MINIMAL_RULES, CFG) for a in robust_rules]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, rows in enumerate(pool.map(_worker, tasks), 1):
            all_rows.extend(rows)
            if i % 8 == 0 or i == len(tasks):
                print(f"  [AsyncCont] {i}/{len(tasks)} bases complete ({time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(all_rows).sort_values(["base_rule", "foreign_rule", "alpha"]).reset_index(drop=True)
    df.to_parquet(OUT_DIR / "async_m1_containment_summary.parquet", index=False)
    build_combined_gate(df, CFG, out_dir=OUT_DIR)

    manifest = {
        "experiment_name": "ECA_Coupled_Noise_Async_M1_Containment_N1024",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "robust_base_count": len(robust_rules),
        "directed_pair_count": len(robust_rules) * (len(MINIMAL_RULES) - 1),
        "summary_rows": len(df),
        "config": CFG,
    }
    with open(OUT_DIR / "async_containment_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[AsyncCont] COMPLETE in {manifest['total_runtime_seconds']}s | rows={len(df)}")


if __name__ == "__main__":
    main()
