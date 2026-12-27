"""Stage 2: Exhaustive Ternary Sequential Cascade M1=(A+B) -> M2=(A+B)+C.

Evaluates all 39 * 38 * 37 = 54,834 ordered cascades from the binary study's Mode-2
sync-robust rules (tagged convergent_25 / active_11 / async_broken_3) across 3 layouts:
  1. m1_adj    : M1 has B@511; branch at t=250 injecting C@512 (W_obs=256)
  2. d8_local  : M1 has B@0::8; branch at t=250 injecting single C@516 (W_obs=256)
  3. d8_nested : M1 has B@0::8; branch at t=250 injecting periodic C@4::8 (W_obs=1024)

Initial rows are seeded per base rule A (paired blocking) so that ordering comparisons
(A->B->C vs A->C->B) share the exact same initial configurations.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from multiclass.src.rules import (
    MULTICLASS_ROOT,
    load_robust_rules,
    wolfram_class,
    class_combo_label,
    tier_combo_label,
)
from multiclass.src.engine import (
    build_rule_map_m1,
    build_rule_map_periodic,
    interior_obs_slice,
    evolve_sync_with_tail,
    evolve_sync_branch_single_injection_batch,
)
from multiclass.src.metrics import macro_metrics_batch, circular_span_width


def _base_initial_rows(seed_root: int, rule_a: int, num_seeds: int, n_cells: int, init_density: float) -> np.ndarray:
    ss = np.random.SeedSequence([seed_root, 200, int(rule_a)])
    rng = np.random.default_rng(ss)
    return (rng.random((num_seeds, n_cells)) < init_density).astype(np.uint8)


def _classify_ternary_nested(dz: float, dh4: float, ham_non_c: float, nt: int, cfg_th: dict) -> str:
    if nt == 0:
        return "null_injection"
    if dz > cfg_th["emergence_zlib_margin"]:
        return "emergent_complex"
    if dz < -cfg_th["quench_zlib_margin"]:
        return "order_induced"
    if abs(dz) <= cfg_th["emergence_zlib_margin"] and abs(dh4) <= cfg_th["delta_h_tol"] and ham_non_c <= 0.08:
        return "robust_unchanged"
    return "intermediate_shift"


def _classify_ternary_local(cont_cond: float, heal_cond: float, dz: float, nt: int, cfg_th: dict) -> str:
    if nt == 0:
        return "null_injection"
    if dz > cfg_th["emergence_zlib_margin"]:
        return "emergent_complex"
    if dz < -cfg_th["quench_zlib_margin"]:
        return "order_induced"
    if cont_cond >= cfg_th["pass_threshold"]:
        return "healed" if heal_cond >= cfg_th["pass_threshold"] else "contained"
    return "invaded"


def _process_ab_pair(args: tuple) -> list[dict]:
    (
        rule_a,
        rule_b,
        c_rules,
        layouts,
        cfg,
        tier_map,
    ) = args

    lat = cfg["lattice"]
    th = cfg["thresholds"]
    s2 = cfg["stage2_ternary"]

    n_cells = int(lat["size_stage2"])
    t_burn = int(lat["t_burn"])
    t_eval = int(lat["t_eval"])
    t_total = t_burn + t_eval
    w_obs = int(lat["obs_window"])
    w_tail = int(lat["metric_time_window"])
    block_size = int(lat["block_size"])
    num_seeds = int(s2["num_seeds"])
    init_density = float(lat["init_density"])
    seed_root = int(cfg["seed_root"])

    center = n_cells // 2
    b_col_m1 = center - 1
    c_col_m1_adj = center
    c_col_d8_local = center + (int(s2["d1_period"]) // 2)
    # EXACT infinite-lattice interior slice for EVERY layout (never touches boundary!)
    obs_slice = interior_obs_slice(n_cells, w_obs, t_total, check_infinite=True)
    obs_start, obs_stop = obs_slice.start, obs_slice.stop

    init_rows = _base_initial_rows(seed_root, rule_a, num_seeds, n_cells, init_density)
    cone_width = 1 + 2 * t_eval  # exact causal cone for k=1 injection
    denom_speed = 2.0 * max(1, t_eval - 1)
    max_width_cont = 1 + int(th["width_margin"])
    speed_tol = float(th["speed_tol"])
    dh_tol = float(th["delta_h_tol"])
    dr_tol = float(th["delta_rho_tol"])

    # Pre-cache burn-in per unique M1 layout
    m1_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}

    rows: list[dict] = []
    for layout in layouts:
        if layout == "m1_adj":
            m1_key = "m1"
            rm1 = build_rule_map_m1(n_cells, rule_a, rule_b, b_col=b_col_m1)
            inj_cols = np.array([c_col_m1_adj], dtype=np.intp)
            center_col = c_col_m1_adj
            is_local = True
        elif layout == "d8_local":
            m1_key = "d8"
            rm1 = build_rule_map_periodic(n_cells, rule_a, rule_b, period=int(s2["d1_period"]), offset=0)
            inj_cols = np.array([c_col_d8_local], dtype=np.intp)
            center_col = c_col_d8_local
            is_local = True
        elif layout == "d8_nested":
            m1_key = "d8"
            rm1 = build_rule_map_periodic(n_cells, rule_a, rule_b, period=int(s2["d1_period"]), offset=0)
            inj_cols = np.arange(int(s2["c_offset_d8_nested"]), n_cells, int(s2["d1_period"]), dtype=np.intp)
            center_col = center
            is_local = False
        else:
            raise ValueError(f"Unknown layout: {layout}")

        # Verify protection: never overwrite B
        assert int(rule_b) not in set(rm1[inj_cols].tolist()), f"Overwrite guard failed for {layout} ({rule_a},{rule_b})"

        if m1_key not in m1_cache:
            burn_state, _ = evolve_sync_with_tail(init_rows, rm1, steps=t_burn, tail_window=1)
            ctrl_final, ctrl_tail_full = evolve_sync_with_tail(burn_state, rm1, steps=t_eval, tail_window=w_tail)
            m1_cache[m1_key] = (burn_state, rm1, ctrl_final, ctrl_tail_full, {})

        burn_state, rm1, ctrl_final, ctrl_tail_full, ctrl_metrics_cache = m1_cache[m1_key]
        obs_key = "interior"
        if obs_key not in ctrl_metrics_cache:
            ct = ctrl_tail_full[:, :, obs_slice]
            ctrl_metrics_cache[obs_key] = macro_metrics_batch(ct, block_size=block_size)
        cm = ctrl_metrics_cache[obs_key]

        non_c_mask = np.ones(n_cells, dtype=bool)
        non_c_mask[inj_cols] = False
        non_c_obs_mask = non_c_mask[obs_slice]

        test_finals, test_tails, nontrivial, _ = evolve_sync_branch_single_injection_batch(
            burn_state,
            rm1,
            ctrl_final,
            ctrl_tail_full,
            inj_cols,
            c_rules,
            steps=t_eval,
            tail_window=w_tail,
            obs_slice=obs_slice,
        )

        # Interior observation window ONLY (zero boundary contact for all t = 0..T_total)
        cf_obs = ctrl_final[:, obs_slice]
        cf_non_c_obs = cf_obs[:, non_c_obs_mask]

        m1_rho_m = float(cm["rho"].mean())
        m1_h4_m = float(cm["h4"].mean())
        m1_dh_m = float(cm["dh"].mean())
        m1_act_m = float(cm["activity"].mean())
        m1_zlib_m = float(cm["zlib"].mean())

        ca_lbl = wolfram_class(rule_a)
        cb_lbl = wolfram_class(rule_b)
        ta = tier_map[rule_a]
        tb = tier_map[rule_b]

        for k, rule_c in enumerate(c_rules):
            tm = macro_metrics_batch(test_tails[k], block_size=block_size)
            diff_full = (test_finals[k] != ctrl_final).astype(np.uint8)
            tf_obs = test_finals[k][:, obs_slice]
            diff_obs = (tf_obs != cf_obs).astype(np.uint8)
            ham_non_c = (tf_obs[:, non_c_obs_mask] != cf_non_c_obs).mean(axis=1)
            ham_win = diff_obs.mean(axis=1)

            if is_local:
                widths, counts = circular_span_width(diff_full, center=center_col)
                wrapped = widths >= (n_cells - 2)
                speeds = np.maximum(0.0, (widths.astype(np.float64) - 1.0) / denom_speed)
                ham_cone = counts.astype(np.float64) / float(cone_width)
                contained = (widths <= max_width_cont) | (speeds <= speed_tol)
                healed = widths == 0
            else:
                widths = np.zeros(num_seeds, dtype=np.int32)
                wrapped = np.zeros(num_seeds, dtype=bool)
                speeds = np.zeros(num_seeds, dtype=np.float64)
                ham_cone = diff_obs.mean(axis=1).astype(np.float64)
                contained = ham_non_c <= 0.08
                healed = diff_obs.sum(axis=1) == 0

            abs_dh4 = np.abs(tm["h4"] - cm["h4"])
            abs_drho = np.abs(tm["rho"] - cm["rho"])
            macro_ok = (abs_dh4 <= dh_tol) & (abs_drho <= dr_tol)

            nt_mask = nontrivial[k]
            n_nt = int(nt_mask.sum())

            m2_rho_m = float(tm["rho"].mean())
            m2_h4_m = float(tm["h4"].mean())
            m2_dh_m = float(tm["dh"].mean())
            m2_act_m = float(tm["activity"].mean())
            m2_zlib_m = float(tm["zlib"].mean())
            dz = m2_zlib_m - m1_zlib_m

            if n_nt > 0:
                cont_cond = float(contained[nt_mask].mean())
                heal_cond = float(healed[nt_mask].mean())
                macro_cond = float(macro_ok[nt_mask].mean())
                spd_cond = float(speeds[nt_mask].mean())
                w_cond = float(widths[nt_mask].mean())
                hw_cond = float(ham_win[nt_mask].mean())
                hc_cond = float(ham_cone[nt_mask].mean())
                hnc_cond = float(ham_non_c[nt_mask].mean())
                adh4_cond = float(abs_dh4[nt_mask].mean())
                adr_cond = float(abs_drho[nt_mask].mean())
            else:
                cont_cond = heal_cond = macro_cond = float("nan")
                spd_cond = w_cond = hw_cond = hc_cond = hnc_cond = float("nan")
                adh4_cond = adr_cond = float("nan")

            if is_local:
                regime = _classify_ternary_local(cont_cond if n_nt else 1.0, heal_cond if n_nt else 1.0, dz, n_nt, th)
            else:
                regime = _classify_ternary_nested(dz, m2_h4_m - m1_h4_m, hnc_cond if n_nt else 0.0, n_nt, th)

            rows.append(
                {
                    "layout": layout,
                    "rule_a": int(rule_a),
                    "rule_b": int(rule_b),
                    "rule_c": int(rule_c),
                    "class_a": ca_lbl,
                    "class_b": cb_lbl,
                    "class_c": wolfram_class(rule_c),
                    "class_combo": class_combo_label(rule_a, rule_b, rule_c),
                    "tier_a": ta,
                    "tier_b": tb,
                    "tier_c": tier_map[rule_c],
                    "tier_combo": tier_combo_label(tier_map, rule_a, rule_b, rule_c),
                    "n_seeds": num_seeds,
                    "n_nontrivial": n_nt,
                    "n_wrapped": int(wrapped[nt_mask].sum()) if n_nt else 0,
                    "m1_rho": m1_rho_m,
                    "m1_h4": m1_h4_m,
                    "m1_dh": m1_dh_m,
                    "m1_activity": m1_act_m,
                    "m1_zlib": m1_zlib_m,
                    "m2_rho": m2_rho_m,
                    "m2_h4": m2_h4_m,
                    "m2_dh": m2_dh_m,
                    "m2_activity": m2_act_m,
                    "m2_zlib": m2_zlib_m,
                    "delta_zlib": dz,
                    "delta_h4": m2_h4_m - m1_h4_m,
                    "delta_rho": m2_rho_m - m1_rho_m,
                    "delta_activity": m2_act_m - m1_act_m,
                    "contained_cond": cont_cond,
                    "exact_heal_cond": heal_cond,
                    "macro_preserve_cond": macro_cond,
                    "spread_speed_cond": spd_cond,
                    "width_final_cond": w_cond,
                    "ham_win_cond": hw_cond,
                    "ham_cone_cond": hc_cond,
                    "ham_non_c_cond": hnc_cond,
                    "abs_dh4_cond": adh4_cond,
                    "abs_drho_cond": adr_cond,
                    "regime": regime,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--layouts", nargs="+", default=["m1_adj", "d8_local", "d8_nested"])
    parser.add_argument("--limit-ab", type=int, default=0, help="Optional smoke-test limit on (A,B) pairs")
    parser.add_argument("--seeds", type=int, default=0, help="Override config num_seeds")
    args = parser.parse_args()

    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    if args.seeds > 0:
        cfg["stage2_ternary"]["num_seeds"] = args.seeds

    robust_df = load_robust_rules(cfg)
    rules = robust_df["rule"].tolist()
    tier_map = dict(zip(robust_df["rule"], robust_df["tier"]))

    ab_tasks = []
    for a in rules:
        for b in rules:
            if a == b:
                continue
            c_rules = [c for c in rules if c != a and c != b]
            ab_tasks.append((a, b, c_rules, args.layouts, cfg, tier_map))

    if args.limit_ab > 0:
        ab_tasks = ab_tasks[: args.limit_ab]

    out_dir = MULTICLASS_ROOT / "results" / "stage2_ternary"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    all_rows: list[dict] = []
    total = len(ab_tasks)
    print(f"Stage 2 Ternary Cascade: {total} (A,B) pairs × 37 C rules × {len(args.layouts)} layouts | "
          f"seeds={cfg['stage2_ternary']['num_seeds']} | workers={args.workers}")

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_ab_pair, task) for task in ab_tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 150 == 0 or done == total:
                elapsed = time.perf_counter() - t0
                rate = done / max(elapsed, 1e-6)
                eta = (total - done) / max(rate, 1e-6)
                print(f"  [{done:4d}/{total}] {len(all_rows):,} rows | {elapsed:.1f}s elapsed | ETA {eta:.1f}s")

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["layout", "rule_a", "rule_b", "rule_c"]).reset_index(drop=True)

    tag = "_smoke" if args.limit_ab > 0 else ""
    out_path = out_dir / f"ternary_cascade_summary{tag}.parquet"
    df.to_parquet(out_path, index=False)

    # Also write compact per-layout CSV summaries for quick inspection
    summary_stats = {}
    for layout, grp in df.groupby("layout"):
        reg_counts = grp["regime"].value_counts().to_dict()
        summary_stats[layout] = {
            "rows": int(len(grp)),
            "regime_counts": reg_counts,
            "mean_m1_zlib": float(grp["m1_zlib"].mean()),
            "mean_m2_zlib": float(grp["m2_zlib"].mean()),
            "mean_delta_zlib": float(grp["delta_zlib"].mean()),
            "mean_contained_cond": float(grp["contained_cond"].dropna().mean()),
            "wrapped_trials": int(grp["n_wrapped"].sum()),
        }

    n2 = int(cfg["lattice"]["size_stage2"])
    w2 = int(cfg["lattice"]["obs_window"])
    t_tot2 = int(cfg["lattice"]["t_burn"]) + int(cfg["lattice"]["t_eval"])
    sl2 = interior_obs_slice(n2, w2, t_tot2, check_infinite=True)
    manifest = {
        "experiment": "Stage2_Ternary_Sequential_Cascade_InfiniteLattice",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_robust_rules": len(rules),
        "n_ab_pairs": total,
        "layouts": args.layouts,
        "total_rows": int(len(df)),
        "num_seeds": int(cfg["stage2_ternary"]["num_seeds"]),
        "lattice_size": n2,
        "obs_window": w2,
        "obs_slice": [sl2.start, sl2.stop],
        "boundary_margin_each_side": sl2.start,
        "t_burn": int(cfg["lattice"]["t_burn"]),
        "t_eval": int(cfg["lattice"]["t_eval"]),
        "t_total": t_tot2,
        "infinite_lattice_exact": bool(sl2.start >= t_tot2 and (n2 - sl2.stop) >= t_tot2),
        "summary_by_layout": summary_stats,
    }
    (out_dir / f"stage2_manifest{tag}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) in {manifest['runtime_seconds']}s")
    print(json.dumps(summary_stats, indent=2))


if __name__ == "__main__":
    main()
