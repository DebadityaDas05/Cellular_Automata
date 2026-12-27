"""Mode 2 Asynchronous Binary Mixing experiment:
Tests all 39 Mode-2 robust base rules A against ALL 87 other minimal representative rules B != A
(3,393 directed pairs) on a constant N = 1024 periodic ring using the exact same Mode 2 persistent
column layouts (m = 1 centered + d in {64, 32, 16, 8, 4, 2}) under alpha-asynchronous updates.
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

from ..shared.metrics import restricted_mean_time, spatial_block_metrics_batch
from .mode2 import MODE2_DIR, foreign_column_mask, step_mode2_batch
from ..mode1.pipeline import make_init_rows
from ..shared.rules import MINIMAL_RULES, rule_lut, wolfram_class_label


ASYNC_MIX_DIR = MODE2_DIR / "async_mix"

ASYNC_MIX_CFG: dict[str, Any] = {
    "seed_root": 20261222,
    "lattice_size": 1024,          # STRICTLY CONSTANT N = 1024 across all experiments
    "spacings": [None, 64, 32, 16, 8, 4, 2],  # None = m=1 centered single column
    "alphas": [0.2, 0.5, 0.8],     # alpha-asynchronous update probabilities
    "eff_sweep_horizon": 500,      # equalized expected updates/cell (adjusted after benchmark if needed)
    "num_seeds": 8,                # independent random initial rows per (A, B, layout, alpha)
    "init_density": 0.5,
    "metric_time_window": 40,
    "block_size": 4,
    "emergence_zlib_margin": 0.05,
}


def evolve_mode2_async_alpha(
    base_rule: int,
    foreign_rule: int,
    init_rows: np.ndarray,
    fmask: np.ndarray,
    alpha: float,
    max_steps: int,
    rng: np.random.Generator,
    metric_time_window: int,
) -> dict[str, np.ndarray]:
    """
    Vectorized alpha-asynchronous Mode 2 simulation with exact fixed-point stopping.
    At every clock step:
      - Each cell independently attempts an update with probability `alpha`.
      - Foreign columns (fmask == True) apply rule B; all other cells apply rule A.
    Fixed point is reached iff zero cells across the ring would change under their assigned rule.
    """
    lut_a = rule_lut(base_rule)
    lut_b = rule_lut(foreign_rule)
    s_count, n_cells = init_rows.shape
    state = init_rows.astype(np.uint8, copy=True)

    converged = np.zeros(s_count, dtype=bool)
    conv_step = np.full(s_count, max_steps, dtype=np.int32)
    final_activity = np.zeros(s_count, dtype=np.float32)

    tail_buf = np.empty((s_count, metric_time_window, n_cells), dtype=np.uint8)
    act_buf = np.zeros((s_count, metric_time_window), dtype=np.float32)

    nxt0 = step_mode2_batch(state, lut_a, lut_b, fmask)
    unst0 = nxt0 != state
    already_fp = ~unst0.any(axis=1)
    if already_fp.any():
        converged[already_fp] = True
        conv_step[already_fp] = 0
        tail_buf[already_fp] = state[already_fp, None, :]

    active = np.nonzero(~converged)[0]
    t_tail_start = max_steps - metric_time_window + 1
    rand_f32 = rng.random

    # Maintain `nxt_cache` for active rows so step_mode2_batch is called only ONCE per step!
    nxt_cache = nxt0[active]

    for t in range(1, max_steps + 1):
        if active.size == 0:
            break

        sub = state[active]
        upd = rand_f32(sub.shape, dtype=np.float32) < alpha
        new_sub = np.where(upd, nxt_cache, sub)

        # Single step_mode2_batch call serves BOTH fixed-point check AND next step's cache!
        nxt_new = step_mode2_batch(new_sub, lut_a, lut_b, fmask)
        unst = nxt_new != new_sub

        state[active] = new_sub
        if t >= t_tail_start:
            slot = t - t_tail_start
            tail_buf[active, slot, :] = new_sub
            act_buf[active, slot] = unst.mean(axis=1, dtype=np.float32)

        fp_loc = ~unst.any(axis=1)
        if fp_loc.any():
            fp_glob = active[fp_loc]
            converged[fp_glob] = True
            conv_step[fp_glob] = t
            final_activity[fp_glob] = 0.0
            tail_buf[fp_glob] = new_sub[fp_loc, None, :]
            act_buf[fp_glob] = 0.0
            keep = ~fp_loc
            active = active[keep]
            nxt_cache = nxt_new[keep]
        else:
            nxt_cache = nxt_new

    if active.size > 0:
        final_activity[active] = act_buf[active].mean(axis=1)

    return {
        "converged": converged,
        "conv_steps": conv_step.astype(np.float64),
        "conv_eff_sweeps": conv_step.astype(np.float64) * alpha,
        "final_activity": final_activity,
        "tail_states": tail_buf,
        "final_states": state,
    }


def _async_mix_worker(args: tuple[int, list[int], dict[str, Any], dict[str, dict[str, float]]]) -> list[dict[str, Any]]:
    base_rule, foreign_rules, cfg, single_async_ref = args
    seed_root = int(cfg["seed_root"])
    n_cells = int(cfg["lattice_size"])
    spacings = cfg["spacings"]
    alphas = [float(a) for a in cfg["alphas"]]
    horizon_eff = int(cfg["eff_sweep_horizon"])
    s_count = int(cfg["num_seeds"])
    density = float(cfg["init_density"])
    w_t = int(cfg["metric_time_window"])
    block_size = int(cfg["block_size"])

    init_rows = make_init_rows(seed_root, 40, base_rule, s_count, n_cells, density)
    fmasks = {d: foreign_column_mask(n_cells, d) for d in spacings}

    rows: list[dict[str, Any]] = []
    for foreign_rule in foreign_rules:
        if foreign_rule == base_rule:
            continue
        for d in spacings:
            fmask = fmasks[d]
            layout_label = "m1" if d is None else f"d{d}"
            for alpha in alphas:
                max_steps = int(round(horizon_eff / alpha))
                mode_name = f"alpha_{alpha:.1f}"
                ss = np.random.SeedSequence([seed_root, 400, base_rule, foreign_rule, 0 if d is None else d, int(round(alpha * 100))])
                rng = np.random.default_rng(ss)
                res = evolve_mode2_async_alpha(base_rule, foreign_rule, init_rows, fmask, alpha, max_steps, rng, w_t)

                m = spatial_block_metrics_batch(res["tail_states"], block_size=block_size)
                conv = res["converged"]
                t_eff = res["conv_eff_sweeps"]
                act = res["final_activity"]
                conv_t = t_eff[conv]
                rmst = restricted_mean_time(t_eff, conv, horizon=float(horizon_eff))

                ref_a = single_async_ref.get(f"{base_rule}_{mode_name}", {})
                rows.append(
                    {
                        "base_rule": base_rule,
                        "foreign_rule": foreign_rule,
                        "base_class_ref": wolfram_class_label(base_rule),
                        "foreign_class_ref": wolfram_class_label(foreign_rule),
                        "layout": layout_label,
                        "spacing_d": -1 if d is None else int(d),
                        "foreign_fraction": (1.0 / n_cells) if d is None else (1.0 / float(d)),
                        "async_mode": mode_name,
                        "alpha": alpha,
                        "n_seeds": s_count,
                        "horizon_eff_sweeps": float(horizon_eff),
                        "conv_fraction": float(conv.mean()),
                        "n_converged": int(conv.sum()),
                        "median_conv_eff_all": float(np.median(t_eff)),
                        "median_conv_eff_converged_only": float(np.median(conv_t)) if conv_t.size > 0 else np.nan,
                        "rmst_eff_sweeps": rmst,
                        "final_activity_mean": float(act.mean()),
                        "mix_rho_mean": float(m["rho"].mean()),
                        "mix_h1_mean": float(m["h1"].mean()),
                        "mix_hL_norm_mean": float(m["hL_norm"].mean()),
                        "mix_entropy_rate_mean": float(m["entropy_rate"].mean()),
                        "mix_zlib_ratio_mean": float(m["zlib_ratio"].mean()),
                        "base_pure_conv_ref": ref_a.get("conv_fraction", np.nan),
                        "base_pure_rmst_ref": ref_a.get("rmst_eff_sweeps", np.nan),
                        "base_pure_act_ref": ref_a.get("final_activity_mean", np.nan),
                        "delta_conv_vs_base": float(conv.mean()) - ref_a.get("conv_fraction", np.nan),
                        "delta_rmst_vs_base": rmst - ref_a.get("rmst_eff_sweeps", np.nan),
                    }
                )
    return rows


def load_robust_mode2_rules() -> list[int]:
    df = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")
    return sorted(df.loc[df["robust_mode2"], "rule"].astype(int).tolist())


def load_single_async_ref() -> dict[str, dict[str, float]]:
    p = MODE2_DIR / "async_mode2_summary.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p)
    out: dict[str, dict[str, float]] = {}
    for _, row in df.iterrows():
        out[f"{int(row['rule'])}_{row['async_mode']}"] = {
            "conv_fraction": float(row["conv_fraction"]),
            "rmst_eff_sweeps": float(row["rmst_eff_sweeps"]),
            "final_activity_mean": float(row["final_activity_mean"]),
        }
    return out


def benchmark() -> None:
    import copy
    cfg = copy.deepcopy(ASYNC_MIX_CFG)
    cfg["spacings"] = [None, 64, 32, 16, 8, 4, 2]
    cfg["alphas"] = [0.2, 0.5, 0.8]
    ref = load_single_async_ref()
    t0 = time.perf_counter()
    # Test 1 fast-converging base (232) and 1 non-converging base (51) against 5 foreign rules
    for br in [232, 51]:
        tb = time.perf_counter()
        _async_mix_worker((br, [0, 30, 108, 110, 184], cfg, ref))
        dt = time.perf_counter() - tb
        print(f"Bench base={br} (5 foreign x 7 layouts x 3 alphas, S={cfg['num_seeds']}, H={cfg['eff_sweep_horizon']}): {dt:.2f}s  -> est 87 foreign ~ {dt*(87/5):.1f}s/core")
    print(f"Total bench: {time.perf_counter() - t0:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mode 2 Async Mixing (39 robust base x 87 foreign, N=1024)")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--horizon", type=int, default=500)
    parser.add_argument("--seeds", type=int, default=8)
    args = parser.parse_args()

    if args.bench:
        benchmark()
        return

    import copy
    cfg = copy.deepcopy(ASYNC_MIX_CFG)
    cfg["eff_sweep_horizon"] = args.horizon
    cfg["num_seeds"] = args.seeds

    robust_rules = load_robust_mode2_rules()
    ref = load_single_async_ref()
    n_workers = args.workers or max(1, min(len(robust_rules), (os.cpu_count() or 4) - 2))
    ASYNC_MIX_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"[AsyncMix] {len(robust_rules)} robust bases x {len(MINIMAL_RULES)-1} foreign rules x "
        f"{len(cfg['spacings'])} layouts x {len(cfg['alphas'])} alphas | N={cfg['lattice_size']}, "
        f"H={cfg['eff_sweep_horizon']} eff., S={cfg['num_seeds']}, workers={n_workers}"
    )
    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    tasks = [(a, MINIMAL_RULES, cfg, ref) for a in robust_rules]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, rows in enumerate(pool.map(_async_mix_worker, tasks), 1):
            all_rows.extend(rows)
            if i % 5 == 0 or i == len(tasks):
                print(f"  [AsyncMix] {i}/{len(tasks)} robust bases complete ({time.perf_counter() - t0:.1f}s)")

    df = pd.DataFrame(all_rows).sort_values(["base_rule", "foreign_rule", "spacing_d", "alpha"]).reset_index(drop=True)
    df.to_parquet(ASYNC_MIX_DIR / "async_mode2_mix_summary.parquet", index=False)

    manifest = {
        "experiment_name": "ECA_Mode2_Async_Binary_Mixing_N1024",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t0, 2),
        "robust_base_count": len(robust_rules),
        "robust_base_rules": robust_rules,
        "directed_pair_count": len(robust_rules) * (len(MINIMAL_RULES) - 1),
        "summary_rows": len(df),
        "config": cfg,
    }
    with open(ASYNC_MIX_DIR / "async_mix_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[AsyncMix] COMPLETE in {manifest['total_runtime_seconds']}s | rows={len(df)}")


if __name__ == "__main__":
    main()
