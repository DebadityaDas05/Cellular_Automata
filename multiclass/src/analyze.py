"""Comprehensive analysis of the multi-class sequential mixing study.

Cross-references read-only Mode 2 binary tables from Approach 2 to compute:
  1. Cascade survival funnel (M0 -> M1 -> M2 -> M3) by tier & Wolfram class mix
  2. Synergistic robustness collapse & buffering/rescue (m1_adj vs Mode 2 single-col)
  3. Ordering/chirality impact (A->B->C vs A->C->B on m1_adj; symmetry sanity on d8_nested)
  4. True ternary emergence & quenching (C_M2 beyond parents AND beyond binary M1)
  5. Quaternary Stage-3 transitions (+D) and Async CRN cascade findings
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import yaml

from multiclass.src.rules import MULTICLASS_ROOT, load_robust_rules


def main() -> None:
    cfg = yaml.safe_load((MULTICLASS_ROOT / "config.yaml").read_text(encoding="utf-8"))
    out_dir = MULTICLASS_ROOT / "results" / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load Stage 2, 3, 4 results
    s2 = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage2_ternary" / "ternary_cascade_summary.parquet")
    s3 = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage3_quaternary" / "quaternary_cascade_summary.parquet")
    s4 = pd.read_parquet(MULTICLASS_ROOT / "results" / "async" / "async_cascade_summary.parquet")

    # Read-only Mode 2 binary references
    m2_sc = pd.read_parquet((MULTICLASS_ROOT / cfg["paths"]["mode2_single_col_parquet"]).resolve())
    m2_un = pd.read_parquet((MULTICLASS_ROOT / cfg["paths"]["mode2_uniform_parquet"]).resolve())
    robust_df = load_robust_rules(cfg)

    report: dict = {}

    # 1. Stage 2 summary by layout & Wolfram class combo
    s2_layout_summary = {}
    for layout, grp in s2.groupby("layout"):
        nt = grp[grp["n_nontrivial"] > 0]
        s2_layout_summary[layout] = {
            "total_rows": int(len(grp)),
            "nontrivial_rows": int(len(nt)),
            "regime_counts": grp["regime"].value_counts().to_dict(),
            "mean_m1_zlib": float(grp["m1_zlib"].mean()),
            "mean_m2_zlib": float(grp["m2_zlib"].mean()),
            "mean_delta_zlib_nt": float(nt["delta_zlib"].mean()),
            "mean_contained_cond": float(nt["contained_cond"].mean()),
            "pct_cont_ge_90": float((nt["contained_cond"] >= 0.90).mean()),
            "wrapped_trials": int(grp["n_wrapped"].sum()),
        }
    report["stage2_by_layout"] = s2_layout_summary

    # Class-combo table for d8_nested and m1_adj
    cls_rows = []
    for (layout, cc), grp in s2.groupby(["layout", "class_combo"]):
        nt = grp[grp["n_nontrivial"] > 0]
        cls_rows.append({
            "layout": layout,
            "class_combo": cc,
            "n_triples": int(len(grp)),
            "n_nontrivial": int(len(nt)),
            "m1_zlib": float(grp["m1_zlib"].mean()),
            "m2_zlib": float(grp["m2_zlib"].mean()),
            "delta_zlib_nt": float(nt["delta_zlib"].mean()) if len(nt) else np.nan,
            "contained_cond_nt": float(nt["contained_cond"].mean()) if len(nt) else np.nan,
            "emergent_pct": float((grp["regime"] == "emergent_complex").mean() * 100),
            "quenched_pct": float((grp["regime"] == "order_induced").mean() * 100),
            "invaded_pct": float((grp["regime"] == "invaded").mean() * 100),
        })
    pd.DataFrame(cls_rows).to_csv(out_dir / "stage2_by_class_combo.csv", index=False)

    # Tier-combo table for d8_nested and m1_adj
    tier_rows = []
    for (layout, tc), grp in s2.groupby(["layout", "tier_combo"]):
        nt = grp[grp["n_nontrivial"] > 0]
        tier_rows.append({
            "layout": layout,
            "tier_combo": tc,
            "n_triples": int(len(grp)),
            "n_nontrivial": int(len(nt)),
            "m1_zlib": float(grp["m1_zlib"].mean()),
            "m2_zlib": float(grp["m2_zlib"].mean()),
            "delta_zlib_nt": float(nt["delta_zlib"].mean()) if len(nt) else np.nan,
            "contained_cond_nt": float(nt["contained_cond"].mean()) if len(nt) else np.nan,
            "emergent_pct": float((grp["regime"] == "emergent_complex").mean() * 100),
            "quenched_pct": float((grp["regime"] == "order_induced").mean() * 100),
            "invaded_pct": float((grp["regime"] == "invaded").mean() * 100),
        })
    pd.DataFrame(tier_rows).to_csv(out_dir / "stage2_by_tier_combo.csv", index=False)

    # 2. Synergistic robustness collapse & buffering/rescue on m1_adj vs Mode 2 single-col
    m1_ref = m2_sc[["base_rule", "foreign_rule", "contained_rate_cond"]].rename(
        columns={"contained_rate_cond": "bin_cont"}
    )

    s2_m1 = s2[s2["layout"] == "m1_adj"].copy()
    s2_m1 = s2_m1.merge(
        m1_ref.rename(columns={"base_rule": "rule_a", "foreign_rule": "rule_b", "bin_cont": "bin_ab_cont"}),
        on=["rule_a", "rule_b"], how="left"
    ).merge(
        m1_ref.rename(columns={"base_rule": "rule_a", "foreign_rule": "rule_c", "bin_cont": "bin_ac_cont"}),
        on=["rule_a", "rule_c"], how="left"
    )
    nt_m1 = s2_m1[s2_m1["n_nontrivial"] > 0].copy()
    nt_m1["synergistic_collapse"] = (
        (nt_m1["bin_ab_cont"] >= 0.90) & (nt_m1["bin_ac_cont"] >= 0.90) & (nt_m1["contained_cond"] < 0.90)
    )
    nt_m1["buffered_rescue"] = (
        (nt_m1["bin_ab_cont"] < 0.90) & (nt_m1["contained_cond"] >= 0.90)
    )
    syn_df = nt_m1[nt_m1["synergistic_collapse"]].sort_values("contained_cond")
    buf_df = nt_m1[nt_m1["buffered_rescue"]].sort_values("contained_cond", ascending=False)
    syn_df.head(100).to_csv(out_dir / "synergistic_collapses_m1_adj.csv", index=False)
    buf_df.head(100).to_csv(out_dir / "buffered_rescues_m1_adj.csv", index=False)
    report["synergy_m1_adj"] = {
        "n_nontrivial_evaluated": int(len(nt_m1)),
        "synergistic_collapse_count": int(syn_df.shape[0]),
        "synergistic_collapse_pct": float(nt_m1["synergistic_collapse"].mean() * 100),
        "buffered_rescue_count": int(buf_df.shape[0]),
        "top_synergistic_bases": syn_df["rule_a"].value_counts().head(10).to_dict(),
    }

    # 3. Ordering / chirality impact: compare (A, B, C) vs (A, C, B) for unique unordered {B, C}
    order_stats = {}
    for layout in ["m1_adj", "d8_nested"]:
        sub = s2[s2["layout"] == layout].copy()
        left = sub[sub["rule_b"] < sub["rule_c"]][
            ["rule_a", "rule_b", "rule_c", "class_combo", "tier_combo", "m2_zlib", "m2_h4", "m2_rho", "contained_cond", "n_nontrivial", "delta_zlib"]
        ]
        right = sub[sub["rule_b"] > sub["rule_c"]][
            ["rule_a", "rule_b", "rule_c", "m2_zlib", "m2_h4", "m2_rho", "contained_cond", "n_nontrivial", "delta_zlib"]
        ].rename(columns={
            "rule_b": "rule_c", "rule_c": "rule_b",
            "m2_zlib": "m2_zlib_sw", "m2_h4": "m2_h4_sw", "m2_rho": "m2_rho_sw",
            "contained_cond": "cont_sw", "n_nontrivial": "nt_sw", "delta_zlib": "dz_sw",
        })
        m = left.merge(right, on=["rule_a", "rule_b", "rule_c"], how="inner")
        m["abs_dzlib_ord"] = (m["m2_zlib"] - m["m2_zlib_sw"]).abs()
        m["abs_dh4_ord"] = (m["m2_h4"] - m["m2_h4_sw"]).abs()
        m["abs_drho_ord"] = (m["m2_rho"] - m["m2_rho_sw"]).abs()
        m["abs_dcont_ord"] = (m["contained_cond"].fillna(1.0) - m["cont_sw"].fillna(1.0)).abs()
        m["any_nt"] = (m["n_nontrivial"] > 0) | (m["nt_sw"] > 0)
        m_nt = m[m["any_nt"]]
        order_stats[layout] = {
            "pairs_compared": int(len(m)),
            "pairs_with_nt": int(len(m_nt)),
            "mean_abs_dzlib": float(m_nt["abs_dzlib_ord"].mean()),
            "max_abs_dzlib": float(m_nt["abs_dzlib_ord"].max()),
            "pct_dzlib_gt_005": float((m_nt["abs_dzlib_ord"] > 0.05).mean() * 100),
            "pct_dzlib_gt_010": float((m_nt["abs_dzlib_ord"] > 0.10).mean() * 100),
            "mean_abs_dcont": float(m_nt["abs_dcont_ord"].mean()),
            "pct_dcont_gt_020": float((m_nt["abs_dcont_ord"] > 0.20).mean() * 100),
        }
        m.sort_values(["abs_dzlib_ord", "abs_dcont_ord"], ascending=False).head(100).to_csv(
            out_dir / f"ordering_impact_{layout}.csv", index=False
        )
    report["ordering_impact"] = order_stats

    # 4. Top emergent & quenched M2 triples (strictly within matched W_obs=256 interior window!)
    d8 = s2[s2["layout"] == "d8_nested"].copy()
    d8.sort_values("delta_zlib", ascending=False).head(50).to_csv(out_dir / "top_emergent_d8_nested.csv", index=False)
    d8.sort_values("delta_zlib", ascending=True).head(50).to_csv(out_dir / "top_quenched_d8_nested.csv", index=False)
    s2_m1.sort_values("delta_zlib", ascending=False).head(50).to_csv(out_dir / "top_emergent_m1_adj.csv", index=False)
    report["d8_nested_interior_w256"] = {
        "note": "Measured strictly inside centered interior W_obs=256 of N=1280 (margin 512 >= T_total=500). Not mixed with W_obs=1024 Mode 2 uniform zlib.",
        "emergent_count": int((d8["regime"] == "emergent_complex").sum()),
        "quenched_count": int((d8["regime"] == "order_induced").sum()),
        "max_m2_zlib": float(d8["m2_zlib"].max()),
        "max_delta_zlib": float(d8["delta_zlib"].max()),
        "min_delta_zlib": float(d8["delta_zlib"].min()),
    }

    # 5. Stage 3 Quaternary summary
    s3_summary = {}
    for (layout, tag), grp in s3.groupby(["layout", "cohort_tag"]):
        nt = grp[grp["n_nontrivial"] > 0]
        s3_summary[f"{layout}__{tag}"] = {
            "rows": int(len(grp)),
            "nontrivial_rows": int(len(nt)),
            "mean_m2_zlib": float(grp["m2_zlib"].mean()),
            "mean_m3_zlib": float(grp["m3_zlib"].mean()),
            "mean_delta_zlib_nt": float(nt["delta_zlib"].mean()) if len(nt) else np.nan,
            "mean_contained_cond": float(nt["contained_cond"].mean()) if len(nt) else np.nan,
            "regime_counts": grp["regime"].value_counts().to_dict(),
        }
    report["stage3_summary"] = s3_summary
    s3.sort_values("delta_zlib", ascending=False).head(30).to_csv(out_dir / "top_emergent_stage3_quaternary.csv", index=False)
    s3.sort_values("delta_zlib", ascending=True).head(30).to_csv(out_dir / "top_quenched_stage3_quaternary.csv", index=False)

    # 6. Stage 4 Async CRN summary
    s4_summary = {}
    for (stage, layout, alpha), grp in s4.groupby(["stage", "layout", "alpha"]):
        nt = grp[grp["n_nontrivial"] > 0]
        s4_summary[f"{stage}__{layout}__a{alpha}"] = {
            "rows": int(len(grp)),
            "ctrl_conv": float(grp["ctrl_conv_frac"].mean()),
            "test_conv": float(grp["test_conv_frac"].mean()),
            "delta_conv": float(grp["delta_conv_frac"].mean()),
            "global_frozen": float(grp["test_global_frozen"].mean()),
            "non_inj_frozen": float(grp["non_inj_frozen"].mean()),
            "a_only_frozen": float(grp["a_only_frozen"].mean()),
            "contained_cond_nt": float(nt["contained_cond"].mean()) if len(nt) else np.nan,
            "wrapped_trials": int(grp["n_wrapped"].sum()),
        }
    report["stage4_async_summary"] = s4_summary

    # Per-cohort async table
    s4.groupby(["stage", "layout", "async_cohort", "alpha"], as_index=False).agg(
        rows=("rule_a", "count"),
        ctrl_conv=("ctrl_conv_frac", "mean"),
        test_conv=("test_conv_frac", "mean"),
        delta_conv=("delta_conv_frac", "mean"),
        non_inj_frozen=("non_inj_frozen", "mean"),
        a_only_frozen=("a_only_frozen", "mean"),
        contained_cond=("contained_cond", "mean"),
        spread_speed=("spread_speed_cond", "mean"),
    ).to_csv(out_dir / "stage4_async_by_cohort.csv", index=False)

    (out_dir / "analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
