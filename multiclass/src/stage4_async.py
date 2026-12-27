"""Stage 4: Equalized-horizon alpha-asynchronous CRN cascades for M2 (ternary) & M3 (quaternary).

For each selected cascade:
  - Burns in the prior mixture (M1 or M2) for `h_burn` effective sweeps
  - Clones state into (Control, Test) and evolves `h_eval` effective sweeps under
    identical random update realizations (COMMON RANDOM NUMBERS)
  - Tracks right-censored KM/RMST convergence, residual activity, global freezing,
    non-injected freezing (excludes C or D), A-only freezing, and CRN spatial containment.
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

from multiclass.src.rules import MULTICLASS_ROOT, load_robust_rules, class_combo_label, tier_combo_label
from multiclass.src.engine import (
    build_rule_map_m1,
    build_rule_map_periodic,
    interior_obs_slice,
    inject_column,
    inject_periodic,
    evolve_async_alpha_crn_branch,
)
from multiclass.src.metrics import circular_span_width, restricted_mean_time


def _select_async_ternary_cohort(s2_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(cfg["seed_root"]) + 444)
    target = int(cfg["stage4_async"]["cohort_ternary_size"])

    m1 = s2_df[s2_df["layout"] == "m1_adj"]
    d8 = s2_df[s2_df["layout"] == "d8_nested"]

    picks: dict[tuple[int, int, int], str] = {}

    def _add(df_sub: pd.DataFrame, tag: str, lim: int) -> None:
        c = 0
        for r in df_sub.itertuples(index=False):
            key = (int(r.rule_a), int(r.rule_b), int(r.rule_c))
            if key not in picks:
                picks[key] = tag
                c += 1
                if c >= lim:
                    break

    # Top emergent & quenched in d8_nested
    _add(d8.sort_values("delta_zlib", ascending=False), "emergent", 40)
    _add(d8.sort_values("delta_zlib", ascending=True), "quenched", 40)
    # Specifically sample async_broken_3 bases (23, 33, 178) & active_11 & convergent_25
    for tier_name, lim in [("async_broken_3", 40), ("active_11", 50), ("convergent_25", 70)]:
        sub = m1[(m1["tier_a"] == tier_name) & (m1["regime"].isin(["contained", "healed", "invaded"]))]
        if len(sub) > 0:
            perm = sub.iloc[rng.permutation(len(sub))]
            _add(perm, f"tier_{tier_name}", lim)

    if len(picks) < target:
        perm = d8.iloc[rng.permutation(len(d8))]
        _add(perm, "random_fill", target - len(picks))

    return pd.DataFrame(
        [{"rule_a": a, "rule_b": b, "rule_c": c, "async_cohort": t} for (a, b, c), t in picks.items()]
    )


def _select_async_quaternary_cohort(s3_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(int(cfg["seed_root"]) + 555)
    target = int(cfg["stage4_async"]["cohort_quaternary_size"])
    d8 = s3_df[s3_df["layout"] == "d8_nested_d"]
    m1 = s3_df[s3_df["layout"] == "m1_adj_d"]

    picks: dict[tuple[int, int, int, int], str] = {}

    def _add(df_sub: pd.DataFrame, tag: str, lim: int) -> None:
        c = 0
        for r in df_sub.itertuples(index=False):
            key = (int(r.rule_a), int(r.rule_b), int(r.rule_c), int(r.rule_d))
            if key not in picks:
                picks[key] = tag
                c += 1
                if c >= lim:
                    break

    _add(d8.sort_values("delta_zlib", ascending=False), "emergent_q", 20)
    _add(d8.sort_values("delta_zlib", ascending=True), "quenched_q", 20)
    m1_rob = m1[m1["regime"].isin(["contained", "healed"])]
    if len(m1_rob) > 0:
        _add(m1_rob.iloc[rng.permutation(len(m1_rob))], "robust_q", 25)
    m1_inv = m1[m1["regime"] == "invaded"]
    if len(m1_inv) > 0:
        _add(m1_inv.iloc[rng.permutation(len(m1_inv))], "invaded_q", max(0, target - len(picks)))

    return pd.DataFrame(
        [{"rule_a": a, "rule_b": b, "rule_c": c, "rule_d": d, "async_cohort": t} for (a, b, c, d), t in picks.items()]
    )


def _run_async_item(args: tuple) -> list[dict]:
    stage, rules_tuple, cohort_tag, layout, alphas, cfg, tier_map = args
    lat = cfg["lattice"]
    th = cfg["thresholds"]
    s2 = cfg["stage2_ternary"]
    s3 = cfg["stage3_quaternary"]
    sa = cfg["stage4_async"]

    n_cells = int(lat["size_stage4"])
    w_obs = int(lat["obs_window"])
    h_burn = float(sa["h_burn"])
    h_eval = float(sa["h_eval"])
    num_seeds = int(sa["num_seeds"])
    metric_win = int(sa["metric_time_window"])
    init_density = float(lat["init_density"])
    seed_root = int(cfg["seed_root"])
    speed_tol = float(th["speed_tol"])
    max_width_cont = 1 + int(th["width_margin"])

    center = n_cells // 2
    b_col = center - 1
    c_col = center
    d_col = center + 1
    # Effective-sweep interior margin check (896 >= 500 on N=2048, W_obs=256)
    obs_slice = interior_obs_slice(n_cells, w_obs, int(h_burn + h_eval), check_infinite=True)

    if stage == "ternary":
        a, b, c = rules_tuple
        if layout == "m1_adj":
            rm_ctrl = build_rule_map_m1(n_cells, a, b, b_col=b_col)
            rm_test = inject_column(rm_ctrl, c, col=c_col, forbid_overwrite=(b,))
            center_col = c_col
            is_local = True
        else:
            rm_ctrl = build_rule_map_periodic(n_cells, a, b, period=int(s2["d1_period"]), offset=0)
            rm_test = inject_periodic(rm_ctrl, c, period=int(s2["d1_period"]), offset=int(s2["c_offset_d8_nested"]), forbid_overwrite=(b,))
            center_col = center
            is_local = False
        new_rule = c
        combo_cls = class_combo_label(a, b, c)
        combo_tier = tier_combo_label(tier_map, a, b, c)
    else:
        a, b, c, d = rules_tuple
        if layout == "m1_adj_d":
            rm1 = build_rule_map_m1(n_cells, a, b, b_col=b_col)
            rm_ctrl = inject_column(rm1, c, col=c_col, forbid_overwrite=(b,))
            rm_test = inject_column(rm_ctrl, d, col=d_col, forbid_overwrite=(b, c))
            center_col = d_col
            is_local = True
        else:
            rm1 = build_rule_map_periodic(n_cells, a, b, period=int(s2["d1_period"]), offset=0)
            rm_ctrl = inject_periodic(rm1, c, period=int(s2["d1_period"]), offset=int(s2["c_offset_d8_nested"]), forbid_overwrite=(b,))
            rm_test = inject_periodic(rm_ctrl, d, period=int(s2["d1_period"]), offset=int(s3["d_offset_d8_nested"]), forbid_overwrite=(b, c))
            center_col = center
            is_local = False
        new_rule = d
        combo_cls = class_combo_label(a, b, c, d)
        combo_tier = tier_combo_label(tier_map, a, b, c, d)

    non_inj_mask = rm_ctrl == rm_test
    non_inj_obs_mask = non_inj_mask[obs_slice]
    a_only_obs_mask = (rm_test == a)[obs_slice]
    cone_width = 1 + 2 * h_eval
    denom_speed = 2.0 * max(1.0, h_eval - 1.0)

    out = []
    for alpha in alphas:
        ss = np.random.SeedSequence([seed_root, 400 if stage == "ternary" else 500, *rules_tuple, int(round(alpha * 100))])
        rng = np.random.default_rng(ss)
        init_rows = (rng.random((num_seeds, n_cells)) < init_density).astype(np.uint8)

        res = evolve_async_alpha_crn_branch(
            init_rows, rm_ctrl, rm_test, alpha=float(alpha), h_burn=h_burn, h_eval=h_eval, rng=rng, metric_window=metric_win
        )

        diff = (res["test_final"] != res["ctrl_final"]).astype(np.uint8)
        diff_obs = diff[:, obs_slice]
        ham_non_inj = diff_obs[:, non_inj_obs_mask].mean(axis=1)
        nt = res["nontrivial"]
        n_nt = int(nt.sum())

        if is_local:
            widths, counts = circular_span_width(diff, center=center_col)
            wrapped = widths >= (n_cells - 2)
            speeds = np.maximum(0.0, (widths.astype(np.float64) - 1.0) / denom_speed)
            ham_cone = counts.astype(np.float64) / cone_width
            contained = (widths <= max_width_cont) | (speeds <= speed_tol)
            healed = widths == 0
        else:
            widths = np.zeros(num_seeds, dtype=np.int32)
            wrapped = np.zeros(num_seeds, dtype=bool)
            speeds = np.zeros(num_seeds, dtype=np.float64)
            ham_cone = diff_obs.mean(axis=1).astype(np.float64)
            contained = ham_non_inj <= 0.08
            healed = diff_obs.sum(axis=1) == 0

        tu = res["test_unstable"]
        cu = res["ctrl_unstable"]
        tu_obs = tu[:, obs_slice]
        cu_obs = cu[:, obs_slice]
        ctrl_global_froz = float((~cu_obs.any(axis=1)).mean())
        test_global_froz = float((~tu_obs.any(axis=1)).mean())
        non_inj_froz = float((~tu_obs[:, non_inj_obs_mask].any(axis=1)).mean())
        a_only_froz = float((~tu_obs[:, a_only_obs_mask].any(axis=1)).mean())

        t_eval_eff = float(res["t_eval_eff"][0])
        ctrl_rmst = restricted_mean_time(res["ctrl_conv_eff"], res["ctrl_conv"], t_eval_eff)
        test_rmst = restricted_mean_time(res["test_conv_eff"], res["test_conv"], t_eval_eff)

        out.append(
            {
                "stage": stage,
                "layout": layout,
                "async_cohort": cohort_tag,
                "rule_a": int(rules_tuple[0]),
                "rule_b": int(rules_tuple[1]),
                "rule_c": int(rules_tuple[2]),
                "rule_d": int(rules_tuple[3]) if stage == "quaternary" else -1,
                "new_rule": int(new_rule),
                "class_combo": combo_cls,
                "tier_combo": combo_tier,
                "alpha": float(alpha),
                "n_seeds": num_seeds,
                "n_nontrivial": n_nt,
                "n_wrapped": int(wrapped[nt].sum()) if n_nt else 0,
                "ctrl_conv_frac": float(res["ctrl_conv"].mean()),
                "test_conv_frac": float(res["test_conv"].mean()),
                "delta_conv_frac": float(res["test_conv"].mean() - res["ctrl_conv"].mean()),
                "ctrl_rmst_eff": ctrl_rmst,
                "test_rmst_eff": test_rmst,
                "ctrl_act_tail": float(res["ctrl_act_tail"].mean()),
                "test_act_tail": float(res["test_act_tail"].mean()),
                "ctrl_global_frozen": ctrl_global_froz,
                "test_global_frozen": test_global_froz,
                "non_inj_frozen": non_inj_froz,
                "a_only_frozen": a_only_froz,
                "contained_cond": float(contained[nt].mean()) if n_nt else float("nan"),
                "heal_cond": float(healed[nt].mean()) if n_nt else float("nan"),
                "spread_speed_cond": float(speeds[nt].mean()) if n_nt else float("nan"),
                "ham_cone_cond": float(ham_cone[nt].mean()) if n_nt else float("nan"),
                "ham_non_inj_cond": float(ham_non_inj[nt].mean()) if n_nt else float("nan"),
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 2))
    args = parser.parse_args()

    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    robust_df = load_robust_rules(cfg)
    tier_map = dict(zip(robust_df["rule"], robust_df["tier"]))
    alphas = [float(a) for a in cfg["stage4_async"]["alphas"]]

    s2_df = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage2_ternary" / "ternary_cascade_summary.parquet")
    s3_df = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage3_quaternary" / "quaternary_cascade_summary.parquet")

    c_tern = _select_async_ternary_cohort(s2_df, cfg)
    c_quat = _select_async_quaternary_cohort(s3_df, cfg)

    tasks = []
    for r in c_tern.itertuples(index=False):
        rt = (int(r.rule_a), int(r.rule_b), int(r.rule_c))
        for layout in ["m1_adj", "d8_nested"]:
            tasks.append(("ternary", rt, r.async_cohort, layout, alphas, cfg, tier_map))
    for r in c_quat.itertuples(index=False):
        rt = (int(r.rule_a), int(r.rule_b), int(r.rule_c), int(r.rule_d))
        for layout in ["m1_adj_d", "d8_nested_d"]:
            tasks.append(("quaternary", rt, r.async_cohort, layout, alphas, cfg, tier_map))

    out_dir = MULTICLASS_ROOT / "results" / "async"
    out_dir.mkdir(parents=True, exist_ok=True)
    c_tern.to_csv(out_dir / "async_ternary_cohort.csv", index=False)
    c_quat.to_csv(out_dir / "async_quaternary_cohort.csv", index=False)

    t0 = time.perf_counter()
    print(f"Stage 4 Async CRN Cascades: {len(c_tern)} ternary × 2 + {len(c_quat)} quaternary × 2 = {len(tasks)} items × {len(alphas)} alphas")

    all_rows: list[dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_run_async_item, t) for t in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 100 == 0 or done == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"  [{done:3d}/{len(tasks)}] {len(all_rows):,} rows | {elapsed:.1f}s")

    df = pd.DataFrame(all_rows).sort_values(["stage", "layout", "alpha", "rule_a", "rule_b", "rule_c", "rule_d"]).reset_index(drop=True)
    out_path = out_dir / "async_cascade_summary.parquet"
    df.to_parquet(out_path, index=False)

    summary = {}
    for (stage, layout, alpha), grp in df.groupby(["stage", "layout", "alpha"]):
        summary[f"{stage}__{layout}__a{alpha}"] = {
            "rows": int(len(grp)),
            "ctrl_conv_frac": float(grp["ctrl_conv_frac"].mean()),
            "test_conv_frac": float(grp["test_conv_frac"].mean()),
            "delta_conv_frac": float(grp["delta_conv_frac"].mean()),
            "non_inj_frozen": float(grp["non_inj_frozen"].mean()),
            "a_only_frozen": float(grp["a_only_frozen"].mean()),
            "contained_cond": float(grp["contained_cond"].dropna().mean()),
            "wrapped_trials": int(grp["n_wrapped"].sum()),
        }

    n4 = int(cfg["lattice"]["size_stage4"])
    w4 = int(cfg["lattice"]["obs_window"])
    sl4 = interior_obs_slice(n4, w4, int(cfg["stage4_async"]["h_burn"] + cfg["stage4_async"]["h_eval"]), check_infinite=True)
    manifest = {
        "experiment": "Stage4_Async_CRN_Cascades_InfiniteLattice",
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "n_ternary_cohort": int(len(c_tern)),
        "n_quaternary_cohort": int(len(c_quat)),
        "lattice_size": n4,
        "obs_window": w4,
        "obs_slice": [sl4.start, sl4.stop],
        "boundary_margin_each_side": sl4.start,
        "alphas": alphas,
        "h_burn": float(cfg["stage4_async"]["h_burn"]),
        "h_eval": float(cfg["stage4_async"]["h_eval"]),
        "num_seeds": int(cfg["stage4_async"]["num_seeds"]),
        "summary": summary,
    }
    (out_dir / "stage4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({out_path.stat().st_size / (1024 * 1024):.2f} MB) in {manifest['runtime_seconds']}s")


if __name__ == "__main__":
    main()
