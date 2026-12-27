"""Stage 3: Gated Quaternary Sequential Cascade M2=(A+B+C) -> M3=(A+B+C)+D.

Selects an auditable, stratified cohort of Stage-2 ternary cascades:
  - robust_cohort    : balanced sample of Stage-2 contained/unchanged M2 triples across class & tier combos
  - emergent_cohort  : top delta_zlib > 0 triples where adding C ignited complexity (d8_nested + m1_adj)
  - quenched_cohort  : most negative delta_zlib < 0 triples where adding C collapsed complexity
  - chiral_cohort    : largest |M(A,B,C) - M(A,C,B)| order-sensitive triples from m1_adj

For each selected (A, B, C), evolves:
  t =   0..250 : M1 (R1)
  t = 250..500 : M2 (R2) -> clone state x(500)
  t = 500..750 : Control M2 (R2) vs Test M3 (R3 = R2 + D, never overwriting B or C)
across all 36 remaining robust D rules, for both:
  - m1_adj_d    : B@511, C@512, D@513 (W_obs=256)
  - d8_nested_d : B@0::8, C@4::8, D@2::8 (W_obs=1024; 12.5% B, 12.5% C, 12.5% D, 62.5% A)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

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
    inject_column,
    inject_periodic,
    evolve_sync_with_tail,
    evolve_sync_branch_single_injection_batch,
)
from multiclass.src.metrics import macro_metrics_batch, circular_span_width


def _base_initial_rows(seed_root: int, rule_a: int, num_seeds: int, n_cells: int, init_density: float) -> np.ndarray:
    ss = np.random.SeedSequence([seed_root, 300, int(rule_a)])
    rng = np.random.default_rng(ss)
    return (rng.random((num_seeds, n_cells)) < init_density).astype(np.uint8)


def select_stage2_cohort(s2_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Build deterministic, non-overlapping cohort tags for Stage 3."""
    s3 = cfg["stage3_quaternary"]
    rng = np.random.default_rng(int(cfg["seed_root"]) + 333)

    m1 = s2_df[s2_df["layout"] == "m1_adj"].copy()
    d8 = s2_df[s2_df["layout"] == "d8_nested"].copy()

    # 1. Ordering sensitivity on m1_adj: compare (A,B,C) vs (A,C,B)
    m1_swap = m1[["rule_a", "rule_b", "rule_c", "m2_zlib", "contained_cond", "m2_h4"]].rename(
        columns={
            "rule_b": "rule_c",
            "rule_c": "rule_b",
            "m2_zlib": "m2_zlib_swapped",
            "contained_cond": "contained_swapped",
            "m2_h4": "m2_h4_swapped",
        }
    )
    m1_ord = m1.merge(m1_swap, on=["rule_a", "rule_b", "rule_c"], how="inner")
    m1_ord["order_gap_zlib"] = (m1_ord["m2_zlib"] - m1_ord["m2_zlib_swapped"]).abs()
    m1_ord["order_gap_cont"] = (m1_ord["contained_cond"].fillna(1.0) - m1_ord["contained_swapped"].fillna(1.0)).abs()
    m1_ord["order_score"] = np.maximum(m1_ord["order_gap_zlib"], m1_ord["order_gap_cont"])

    selected: dict[tuple[int, int, int], str] = {}

    def _add(df_sub: pd.DataFrame, tag: str, limit: int) -> None:
        n_added = 0
        for r in df_sub.itertuples(index=False):
            key = (int(r.rule_a), int(r.rule_b), int(r.rule_c))
            if key not in selected:
                selected[key] = tag
                n_added += 1
                if n_added >= limit:
                    break

    # Top emergent (largest delta_zlib > 0 in d8_nested)
    _add(d8.sort_values("delta_zlib", ascending=False), "top_emergent", int(s3["cohort_top_emergent"]))
    # Top quenched (most negative delta_zlib < 0 in d8_nested)
    _add(d8.sort_values("delta_zlib", ascending=True), "top_quenched", int(s3["cohort_top_quenched"]))
    # Top order-sensitive (largest chirality gap on m1_adj)
    _add(m1_ord.sort_values("order_score", ascending=False), "top_order_sensitive", int(s3["cohort_top_order_sensitive"]))

    # Stratified robust survivors (both m1_adj contained/healed/null AND d8_nested robust_unchanged/contained)
    m1_ok = m1[m1["regime"].isin(["healed", "contained", "null_injection"])][["rule_a", "rule_b", "rule_c"]]
    d8_ok = d8[d8["regime"].isin(["robust_unchanged", "null_injection"])][
        ["rule_a", "rule_b", "rule_c", "class_combo", "tier_combo"]
    ]
    both_ok = d8_ok.merge(m1_ok, on=["rule_a", "rule_b", "rule_c"], how="inner")
    target_rob = int(s3["cohort_robust_sample"])
    if len(both_ok) > 0:
        groups = list(both_ok.groupby(["class_combo", "tier_combo"]))
        per_grp = max(1, target_rob // max(1, len(groups)))
        picks = []
        for _, g in groups:
            idx = rng.permutation(len(g))[:per_grp]
            picks.append(g.iloc[idx])
        picked_df = pd.concat(picks, ignore_index=True)
        # Top up randomly if under target
        if len(picked_df) < target_rob:
            rem_idx = rng.permutation(len(both_ok))
            picked_df = pd.concat([picked_df, both_ok.iloc[rem_idx]], ignore_index=True).drop_duplicates(
                subset=["rule_a", "rule_b", "rule_c"]
            )
        _add(picked_df, "robust_survivor", target_rob)

    rows = [
        {"rule_a": a, "rule_b": b, "rule_c": c, "cohort_tag": tag}
        for (a, b, c), tag in selected.items()
    ]
    return pd.DataFrame(rows).sort_values(["cohort_tag", "rule_a", "rule_b", "rule_c"]).reset_index(drop=True)


def _process_abc_triple(args: tuple) -> list[dict]:
    rule_a, rule_b, rule_c, cohort_tag, d_rules, layouts, cfg, tier_map = args

    lat = cfg["lattice"]
    th = cfg["thresholds"]
    s2 = cfg["stage2_ternary"]
    s3 = cfg["stage3_quaternary"]

    n_cells = int(lat["size_stage3"])
    t_burn = int(lat["t_burn"])
    t_eval = int(lat["t_eval"])
    t_total = 2 * t_burn + t_eval
    w_obs = int(lat["obs_window"])
    w_tail = int(lat["metric_time_window"])
    block_size = int(lat["block_size"])
    num_seeds = int(s3["num_seeds"])
    init_density = float(lat["init_density"])
    seed_root = int(cfg["seed_root"])

    center = n_cells // 2
    b_col = center - 1
    c_col = center
    d_col = center + 1
    obs_slice = interior_obs_slice(n_cells, w_obs, t_total, check_infinite=True)
    init_rows = _base_initial_rows(seed_root, rule_a, num_seeds, n_cells, init_density)

    cone_width = 1 + 2 * t_eval
    denom_speed = 2.0 * max(1, t_eval - 1)
    max_width_cont = 1 + int(th["width_margin"])
    speed_tol = float(th["speed_tol"])
    dh_tol = float(th["delta_h_tol"])
    dr_tol = float(th["delta_rho_tol"])

    out: list[dict] = []
    for layout in layouts:
        if layout == "m1_adj_d":
            rm1 = build_rule_map_m1(n_cells, rule_a, rule_b, b_col=b_col)
            rm2 = inject_column(rm1, rule_c, col=c_col, forbid_overwrite=(rule_b,))
            inj_cols = np.array([d_col], dtype=np.intp)
            center_col = d_col
            is_local = True
        elif layout == "d8_nested_d":
            rm1 = build_rule_map_periodic(n_cells, rule_a, rule_b, period=int(s2["d1_period"]), offset=0)
            rm2 = inject_periodic(
                rm1, rule_c, period=int(s2["d1_period"]), offset=int(s2["c_offset_d8_nested"]), forbid_overwrite=(rule_b,)
            )
            inj_cols = np.arange(int(s3["d_offset_d8_nested"]), n_cells, int(s2["d1_period"]), dtype=np.intp)
            center_col = center
            is_local = False
        else:
            raise ValueError(f"Unknown Stage 3 layout: {layout}")

        # Strict no-overwrite guard for B and C
        target_vals = set(rm2[inj_cols].tolist())
        assert rule_b not in target_vals and rule_c not in target_vals

        # Stage 1: M1 (0..250) -> Stage 2: M2 (250..500) -> branch at t=500
        s1_end, _ = evolve_sync_with_tail(init_rows, rm1, steps=t_burn, tail_window=1)
        s2_end, _ = evolve_sync_with_tail(s1_end, rm2, steps=t_burn, tail_window=1)
        ctrl_final, ctrl_tail_full = evolve_sync_with_tail(s2_end, rm2, steps=t_eval, tail_window=w_tail)
        ctrl_tail = ctrl_tail_full[:, :, obs_slice]
        cm = macro_metrics_batch(ctrl_tail, block_size=block_size)

        non_d_mask = np.ones(n_cells, dtype=bool)
        non_d_mask[inj_cols] = False
        non_d_obs_mask = non_d_mask[obs_slice]
        cf_obs = ctrl_final[:, obs_slice]
        cf_non_d_obs = cf_obs[:, non_d_obs_mask]

        test_finals, test_tails, nontrivial, _ = evolve_sync_branch_single_injection_batch(
            s2_end, rm2, ctrl_final, ctrl_tail_full, inj_cols, d_rules,
            steps=t_eval, tail_window=w_tail, obs_slice=obs_slice,
        )

        m2_rho_m = float(cm["rho"].mean())
        m2_h4_m = float(cm["h4"].mean())
        m2_dh_m = float(cm["dh"].mean())
        m2_act_m = float(cm["activity"].mean())
        m2_zlib_m = float(cm["zlib"].mean())

        for k, rule_d in enumerate(d_rules):
            tm = macro_metrics_batch(test_tails[k], block_size=block_size)
            diff_full = (test_finals[k] != ctrl_final).astype(np.uint8)
            tf_obs = test_finals[k][:, obs_slice]
            diff_obs = (tf_obs != cf_obs).astype(np.uint8)
            ham_non_d = (tf_obs[:, non_d_obs_mask] != cf_non_d_obs).mean(axis=1)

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
                contained = ham_non_d <= 0.08
                healed = diff_obs.sum(axis=1) == 0

            nt_mask = nontrivial[k]
            n_nt = int(nt_mask.sum())
            m3_rho_m = float(tm["rho"].mean())
            m3_h4_m = float(tm["h4"].mean())
            m3_dh_m = float(tm["dh"].mean())
            m3_act_m = float(tm["activity"].mean())
            m3_zlib_m = float(tm["zlib"].mean())
            dz = m3_zlib_m - m2_zlib_m

            if n_nt > 0:
                cont_cond = float(contained[nt_mask].mean())
                heal_cond = float(healed[nt_mask].mean())
                spd_cond = float(speeds[nt_mask].mean())
                hc_cond = float(ham_cone[nt_mask].mean())
                hnd_cond = float(ham_non_d[nt_mask].mean())
            else:
                cont_cond = heal_cond = spd_cond = hc_cond = hnd_cond = float("nan")

            if n_nt == 0:
                regime = "null_injection"
            elif dz > th["emergence_zlib_margin"]:
                regime = "emergent_complex"
            elif dz < -th["quench_zlib_margin"]:
                regime = "order_induced"
            elif is_local:
                regime = ("healed" if heal_cond >= th["pass_threshold"] else "contained") if cont_cond >= th["pass_threshold"] else "invaded"
            else:
                if abs(dz) <= th["emergence_zlib_margin"] and abs(m3_h4_m - m2_h4_m) <= dh_tol and hnd_cond <= 0.08:
                    regime = "robust_unchanged"
                else:
                    regime = "intermediate_shift"

            out.append(
                {
                    "layout": layout,
                    "cohort_tag": cohort_tag,
                    "rule_a": int(rule_a),
                    "rule_b": int(rule_b),
                    "rule_c": int(rule_c),
                    "rule_d": int(rule_d),
                    "class_combo": class_combo_label(rule_a, rule_b, rule_c, rule_d),
                    "tier_combo": tier_combo_label(tier_map, rule_a, rule_b, rule_c, rule_d),
                    "n_seeds": num_seeds,
                    "n_nontrivial": n_nt,
                    "n_wrapped": int(wrapped[nt_mask].sum()) if n_nt else 0,
                    "m2_rho": m2_rho_m,
                    "m2_h4": m2_h4_m,
                    "m2_dh": m2_dh_m,
                    "m2_activity": m2_act_m,
                    "m2_zlib": m2_zlib_m,
                    "m3_rho": m3_rho_m,
                    "m3_h4": m3_h4_m,
                    "m3_dh": m3_dh_m,
                    "m3_activity": m3_act_m,
                    "m3_zlib": m3_zlib_m,
                    "delta_zlib": dz,
                    "delta_h4": m3_h4_m - m2_h4_m,
                    "delta_rho": m3_rho_m - m2_rho_m,
                    "delta_activity": m3_act_m - m2_act_m,
                    "contained_cond": cont_cond,
                    "exact_heal_cond": heal_cond,
                    "spread_speed_cond": spd_cond,
                    "ham_cone_cond": hc_cond,
                    "ham_non_d_cond": hnd_cond,
                    "regime": regime,
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    parser.add_argument("--layouts", nargs="+", default=["m1_adj_d", "d8_nested_d"])
    args = parser.parse_args()

    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    robust_df = load_robust_rules(cfg)
    rules = robust_df["rule"].tolist()
    tier_map = dict(zip(robust_df["rule"], robust_df["tier"]))

    s2_path = MULTICLASS_ROOT / "results" / "stage2_ternary" / "ternary_cascade_summary.parquet"
    if not s2_path.exists():
        raise FileNotFoundError(f"Run Stage 2 first: missing {s2_path}")
    s2_df = pd.read_parquet(s2_path)

    cohort_df = select_stage2_cohort(s2_df, cfg)
    out_dir = MULTICLASS_ROOT / "results" / "stage3_quaternary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort_df.to_csv(out_dir / "stage2_cohort_selected.csv", index=False)

    tasks = []
    for r in cohort_df.itertuples(index=False):
        a, b, c = int(r.rule_a), int(r.rule_b), int(r.rule_c)
        d_rules = [d for d in rules if d != a and d != b and d != c]
        tasks.append((a, b, c, r.cohort_tag, d_rules, args.layouts, cfg, tier_map))

    t0 = time.perf_counter()
    print(f"Stage 3 Quaternary Cascade: {len(tasks)} M2 triples × 36 D rules × {len(args.layouts)} layouts | "
          f"cohort counts={cohort_df['cohort_tag'].value_counts().to_dict()}")

    all_rows: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_abc_triple, task) for task in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 50 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"  [{done:3d}/{len(tasks)}] {len(all_rows):,} rows | {elapsed:.1f}s")

    df = pd.DataFrame(all_rows).sort_values(["layout", "cohort_tag", "rule_a", "rule_b", "rule_c", "rule_d"]).reset_index(drop=True)
    out_path = out_dir / "quaternary_cascade_summary.parquet"
    df.to_parquet(out_path, index=False)

    summary = {}
    for (layout, tag), grp in df.groupby(["layout", "cohort_tag"]):
        summary[f"{layout}__{tag}"] = {
            "rows": int(len(grp)),
            "mean_m2_zlib": float(grp["m2_zlib"].mean()),
            "mean_m3_zlib": float(grp["m3_zlib"].mean()),
            "mean_delta_zlib": float(grp["delta_zlib"].mean()),
            "mean_contained_cond": float(grp["contained_cond"].dropna().mean()),
            "regime_counts": grp["regime"].value_counts().to_dict(),
        }

    n3 = int(cfg["lattice"]["size_stage3"])
    w3 = int(cfg["lattice"]["obs_window"])
    t_tot3 = 2 * int(cfg["lattice"]["t_burn"]) + int(cfg["lattice"]["t_eval"])
    sl3 = interior_obs_slice(n3, w3, t_tot3, check_infinite=True)
    manifest = {
        "experiment": "Stage3_Quaternary_Sequential_Cascade_InfiniteLattice",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_cohort_m2": int(len(cohort_df)),
        "cohort_counts": cohort_df["cohort_tag"].value_counts().to_dict(),
        "layouts": args.layouts,
        "total_rows": int(len(df)),
        "num_seeds": int(cfg["stage3_quaternary"]["num_seeds"]),
        "lattice_size": n3,
        "obs_window": w3,
        "obs_slice": [sl3.start, sl3.stop],
        "boundary_margin_each_side": sl3.start,
        "t_total": t_tot3,
        "infinite_lattice_exact": bool(sl3.start >= t_tot3 and (n3 - sl3.stop) >= t_tot3),
        "summary_by_layout_cohort": summary,
    }
    (out_dir / "stage3_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) in {manifest['runtime_seconds']}s")


if __name__ == "__main__":
    main()
