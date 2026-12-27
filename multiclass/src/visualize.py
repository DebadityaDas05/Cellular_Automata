"""Publication-grade figures for the multi-class sequential mixing study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from multiclass.src.rules import MULTICLASS_ROOT, load_robust_rules
from multiclass.src.engine import (
    build_rule_map_m1,
    build_rule_map_periodic,
    inject_column,
    inject_periodic,
    evolve_sync_trajectory,
)


plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 180,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def fig1_stage2_regimes_and_tiers(s2: pd.DataFrame, fig_dir) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Regime shares per layout
    layouts = ["m1_adj", "d8_local", "d8_nested"]
    reg_order = ["null_injection", "healed", "contained", "robust_unchanged", "intermediate_shift", "order_induced", "emergent_complex", "invaded"]
    reg_colors = {
        "null_injection": "#cbd5e1",
        "healed": "#10b981",
        "contained": "#34d399",
        "robust_unchanged": "#059669",
        "intermediate_shift": "#60a5fa",
        "order_induced": "#6366f1",
        "emergent_complex": "#ef4444",
        "invaded": "#f59e0b",
    }
    bottom = np.zeros(len(layouts))
    x = np.arange(len(layouts))
    for reg in reg_order:
        vals = np.array([(s2[s2["layout"] == l]["regime"] == reg).mean() * 100 for l in layouts])
        if vals.sum() > 0:
            axes[0].bar(x, vals, bottom=bottom, label=reg.replace("_", " "), color=reg_colors[reg], width=0.62)
            bottom += vals
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["m1_adj\n(B@639, C@640)", "d8_local\n(B@0::8, C@644)", "d8_nested\n(B@0::8, C@4::8)"])
    axes[0].set_ylabel("Share of 54,834 ordered cascades (%)")
    axes[0].set_title("A. Stage 2 regime breakdown by layout")
    axes[0].legend(fontsize=7.2, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False)

    # Panel B: ΔC_zlib by Wolfram class combo on d8_nested (nontrivial)
    d8_nt = s2[(s2["layout"] == "d8_nested") & (s2["n_nontrivial"] > 0)]
    cls_order = ["I+I+I", "I+I+II", "I+II+II", "II+II+II"]
    cls_present = [c for c in cls_order if c in d8_nt["class_combo"].unique()]
    em_pct = [(d8_nt[d8_nt["class_combo"] == c]["regime"] == "emergent_complex").mean() * 100 for c in cls_present]
    qu_pct = [(d8_nt[d8_nt["class_combo"] == c]["regime"] == "order_induced").mean() * 100 for c in cls_present]
    xc = np.arange(len(cls_present))
    axes[1].bar(xc - 0.18, em_pct, width=0.35, color="#ef4444", label="Emergent (ΔC_zlib > +0.05)")
    axes[1].bar(xc + 0.18, qu_pct, width=0.35, color="#6366f1", label="Quenched (ΔC_zlib < −0.05)")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(cls_present)
    axes[1].set_ylabel("% of non-trivial cascades")
    axes[1].set_title("B. Class-mix shifts (d8_nested, non-trivial)")
    axes[1].set_ylim(0, 4.9)
    axes[1].legend(fontsize=8, loc="upper right", frameon=False)

    # Panel C: Mean containment (m1_adj) & emergence (d8_nested) by base tier
    tiers = ["convergent_25", "active_11", "async_broken_3"]
    xt = np.arange(len(tiers))
    m1_nt = s2[(s2["layout"] == "m1_adj") & (s2["n_nontrivial"] > 0)]
    cont_vals = [m1_nt[m1_nt["tier_a"] == t]["contained_cond"].mean() * 100 for t in tiers]
    em_tier = [(d8_nt[d8_nt["tier_a"] == t]["regime"] == "emergent_complex").mean() * 100 for t in tiers]
    axes[2].bar(xt - 0.18, cont_vals, width=0.35, color="#0ea5e9", label="m1_adj containment (%)")
    axes[2].bar(xt + 0.18, em_tier, width=0.35, color="#ef4444", label="d8_nested emergent (%)")
    axes[2].set_xticks(xt)
    axes[2].set_xticklabels(["Convergent\n(25)", "Active II\n(11)", "Async-broken\n(3)"])
    axes[2].set_ylabel("Percentage (%)")
    axes[2].set_title("C. Base-rule tier vs cascade stability")
    axes[2].legend(fontsize=8, loc="best", frameon=False)

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(fig_dir / "stage2_regimes_and_tiers.png", bbox_inches="tight")
    plt.close(fig)


def fig2_ordering_impact(s2: pd.DataFrame, fig_dir) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    for ax, layout, title in [
        (axes[0], "m1_adj", "A. Chiral ordering: m1_adj (A→B→C vs A→C→B)"),
        (axes[1], "d8_nested", "B. Path-order hysteresis: d8_nested (A→B→C vs A→C→B)"),
    ]:
        sub = s2[s2["layout"] == layout]
        left = sub[sub["rule_b"] < sub["rule_c"]][["rule_a", "rule_b", "rule_c", "m2_zlib", "contained_cond", "n_nontrivial"]]
        right = sub[sub["rule_b"] > sub["rule_c"]][["rule_a", "rule_b", "rule_c", "m2_zlib", "contained_cond", "n_nontrivial"]].rename(
            columns={"rule_b": "rule_c", "rule_c": "rule_b", "m2_zlib": "z_sw", "contained_cond": "c_sw", "n_nontrivial": "nt_sw"}
        )
        m = left.merge(right, on=["rule_a", "rule_b", "rule_c"], how="inner")
        m = m[(m["n_nontrivial"] > 0) | (m["nt_sw"] > 0)]
        diff = (m["m2_zlib"] - m["z_sw"]).abs()
        hb = ax.scatter(m["m2_zlib"], m["z_sw"], c=diff, cmap="magma_r", s=8, alpha=0.55, vmin=0, vmax=0.4)
        ax.plot([0, 1.05], [0, 1.05], "--", color="#64748b", lw=1.0)
        ax.set_xlabel("C_zlib for A → B → C")
        ax.set_ylabel("C_zlib for A → C → B")
        pct = (diff > 0.05).mean() * 100
        ax.set_title(f"{title}\n|ΔC_zlib| > 0.05: {pct:.2f}% | max = {diff.max():.3f}")
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.02, 1.04)
        fig.colorbar(hb, ax=ax, shrink=0.82, label="|ΔC_zlib|")

    fig.tight_layout()
    fig.savefig(fig_dir / "ordering_impact_ternary.png", bbox_inches="tight")
    plt.close(fig)


def fig3_contact_sheet(s2: pd.DataFrame, out_analysis, fig_dir) -> None:
    """Side-by-side spacetime diagrams: M1 control | M2 (A+B+C) | pointwise diff Δ."""
    cases = []
    em_path = out_analysis / "top_emergent_d8_nested.csv"
    qu_path = out_analysis / "top_quenched_d8_nested.csv"
    sy_path = out_analysis / "synergistic_collapses_m1_adj.csv"
    ch_path = out_analysis / "ordering_impact_m1_adj.csv"

    if em_path.exists():
        r = pd.read_csv(em_path).iloc[0]
        cases.append(("Top emergent (d8_nested)", "d8_nested", int(r.rule_a), int(r.rule_b), int(r.rule_c),
                      f"C_zlib: {r.m1_zlib:.3f} → {r.m2_zlib:.3f}"))
    if qu_path.exists():
        r = pd.read_csv(qu_path).iloc[0]
        cases.append(("Top quenched (d8_nested)", "d8_nested", int(r.rule_a), int(r.rule_b), int(r.rule_c),
                      f"C_zlib: {r.m1_zlib:.3f} → {r.m2_zlib:.3f}"))
    if sy_path.exists() and len(pd.read_csv(sy_path)) > 0:
        r = pd.read_csv(sy_path).iloc[0]
        cases.append(("Synergistic collapse (m1_adj)", "m1_adj", int(r.rule_a), int(r.rule_b), int(r.rule_c),
                      f"cont: {r.contained_cond:.2f} (bin AB={r.bin_ab_cont:.2f}, AC={r.bin_ac_cont:.2f})"))
    if ch_path.exists():
        r = pd.read_csv(ch_path).iloc[0]
        cases.append(("Chiral order shift (m1_adj)", "m1_adj", int(r.rule_a), int(r.rule_b), int(r.rule_c),
                      f"ABC={r.m2_zlib:.3f} vs ACB={r.m2_zlib_sw:.3f}"))

    if not cases:
        return

    n_rows = len(cases)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.2, 2.9 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    n_cells = 1280
    t_burn, t_eval = 250, 250
    center = n_cells // 2
    x0, x1 = center - 128, center + 128  # [512:768], margin = 512 >= 500 on BOTH sides
    for i, (label, layout, a, b, c, note) in enumerate(cases):
        rng = np.random.default_rng(np.random.SeedSequence([20261227, 200, a]))
        init = (rng.random(n_cells) < 0.5).astype(np.uint8)
        if layout == "m1_adj":
            rm1 = build_rule_map_m1(n_cells, a, b, b_col=center - 1)
            rm2 = inject_column(rm1, c, col=center, forbid_overwrite=(b,))
        else:
            rm1 = build_rule_map_periodic(n_cells, a, b, period=8, offset=0)
            rm2 = inject_periodic(rm1, c, period=8, offset=4, forbid_overwrite=(b,))

        burn = evolve_sync_trajectory(init, rm1, t_burn)[-1]
        ctrl = evolve_sync_trajectory(burn, rm1, t_eval)[:, x0:x1]
        test = evolve_sync_trajectory(burn, rm2, t_eval)[:, x0:x1]
        diff = (ctrl != test).astype(np.uint8)

        axes[i, 0].imshow(ctrl, cmap="binary", aspect="auto", interpolation="nearest")
        axes[i, 0].set_title(f"{label}\nM1 Control: A={a}, B={b}", fontsize=9)
        axes[i, 1].imshow(test, cmap="binary", aspect="auto", interpolation="nearest")
        axes[i, 1].set_title(f"M2 Injected: +C={c}\n{note}", fontsize=9)
        axes[i, 2].imshow(diff, cmap="inferno", aspect="auto", interpolation="nearest", vmin=0, vmax=1)
        axes[i, 2].set_title("Pointwise diff |M2 − M1|", fontsize=9)
        axes[i, 0].set_ylabel("t − 250")
        for j in range(3):
            axes[i, j].set_xticks([0, 128, 255])
            axes[i, j].set_xticklabels([x0, x0 + 128, x1 - 1])

    fig.tight_layout()
    fig.savefig(fig_dir / "ternary_contact_sheet.png", bbox_inches="tight")
    plt.close(fig)


def fig4_stage3_and_async(s3: pd.DataFrame, s4: pd.DataFrame, fig_dir) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

    # Panel A: Stage 3 ΔC_zlib by cohort (d8_nested_d)
    d8 = s3[(s3["layout"] == "d8_nested_d") & (s3["n_nontrivial"] > 0)]
    cohorts = ["robust_survivor", "top_emergent", "top_quenched", "top_order_sensitive"]
    c_pres = [c for c in cohorts if c in d8["cohort_tag"].unique()]
    em = [(d8[d8["cohort_tag"] == c]["regime"] == "emergent_complex").mean() * 100 for c in c_pres]
    qu = [(d8[d8["cohort_tag"] == c]["regime"] == "order_induced").mean() * 100 for c in c_pres]
    x = np.arange(len(c_pres))
    axes[0].bar(x - 0.18, em, width=0.35, color="#ef4444", label="Emergent (+D)")
    axes[0].bar(x + 0.18, qu, width=0.35, color="#6366f1", label="Quenched (+D)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([c.replace("_", "\n") for c in c_pres], fontsize=8)
    axes[0].set_ylabel("% of non-trivial M3 cascades")
    axes[0].set_title("A. Stage 3 (+D) regime shifts\n(d8_nested_d)")
    axes[0].legend(fontsize=8, frameon=False)

    # Panel B: Async CRN containment by alpha (m1_adj & m1_adj_d)
    alphas = sorted(s4["alpha"].unique())
    for stage, layout, col, lbl in [
        ("ternary", "m1_adj", "#0ea5e9", "M2 ternary (m1_adj)"),
        ("quaternary", "m1_adj_d", "#f97316", "M3 quaternary (m1_adj_d)"),
    ]:
        sub = s4[(s4["stage"] == stage) & (s4["layout"] == layout) & (s4["n_nontrivial"] > 0)]
        vals = [sub[sub["alpha"] == a]["contained_cond"].mean() * 100 for a in alphas]
        axes[1].plot(alphas, vals, "-o", color=col, lw=2.0, label=lbl)
    axes[1].set_xlabel("Synchrony rate α")
    axes[1].set_ylabel("Mean CRN containment (%)")
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(alphas)
    axes[1].set_title("B. Async CRN spatial containment\n(equalized H_eval = 250)")
    axes[1].legend(fontsize=8, frameon=False)

    # Panel C: Global vs Non-injected vs A-only frozen fraction (ternary d8_nested, α=0.5)
    sub = s4[(s4["stage"] == "ternary") & (s4["layout"] == "d8_nested") & (s4["alpha"] == 0.5)]
    co_order = ["tier_convergent_25", "tier_active_11", "tier_async_broken_3", "emergent", "quenched"]
    co_pres = [c for c in co_order if c in sub["async_cohort"].unique()]
    g_f = [sub[sub["async_cohort"] == c]["test_global_frozen"].mean() * 100 for c in co_pres]
    ni_f = [sub[sub["async_cohort"] == c]["non_inj_frozen"].mean() * 100 for c in co_pres]
    a_f = [sub[sub["async_cohort"] == c]["a_only_frozen"].mean() * 100 for c in co_pres]
    xc = np.arange(len(co_pres))
    w = 0.25
    axes[2].bar(xc - w, g_f, width=w, color="#64748b", label="Global frozen")
    axes[2].bar(xc, ni_f, width=w, color="#0ea5e9", label="Non-C frozen")
    axes[2].bar(xc + w, a_f, width=w, color="#10b981", label="A-only frozen")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([c.replace("tier_", "").replace("_", "\n") for c in co_pres], fontsize=7.5)
    axes[2].set_ylabel("Frozen fraction (%)")
    axes[2].set_title("C. Async freezing separation\n(ternary d8_nested, α = 0.5)")
    axes[2].legend(fontsize=7.5, frameon=False)

    fig.tight_layout()
    fig.savefig(fig_dir / "stage3_quaternary_and_async.png", bbox_inches="tight")
    plt.close(fig)


def fig5_stage2_zlib_scatter(s2: pd.DataFrame, fig_dir) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    for ax, layout, title in [
        (axes[0], "m1_adj", "A. m1_adj (interior W=256 in N=1280)"),
        (axes[1], "d8_nested", "B. d8_nested (interior W=256 in N=1280)"),
    ]:
        sub = s2[(s2["layout"] == layout) & (s2["n_nontrivial"] > 0)]
        sc = ax.scatter(sub["m1_zlib"], sub["m2_zlib"], c=sub["delta_zlib"], cmap="coolwarm", s=4, alpha=0.35, vmin=-0.5, vmax=0.5)
        ax.plot([0, 1.05], [0, 1.05], "--", color="#334155", lw=1.0)
        ax.set_xlabel("M1 Control C_zlib (A + B)")
        ax.set_ylabel("M2 Injected C_zlib (A + B + C)")
        ax.set_title(title)
        ax.set_xlim(-0.02, 1.04)
        ax.set_ylim(-0.02, 1.04)
        fig.colorbar(sc, ax=ax, shrink=0.82, label="ΔC_zlib (M2 − M1)")

    fig.tight_layout()
    fig.savefig(fig_dir / "stage2_m1_vs_m2_zlib.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = MULTICLASS_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_analysis = MULTICLASS_ROOT / "results" / "analysis"

    s2 = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage2_ternary" / "ternary_cascade_summary.parquet")
    s3 = pd.read_parquet(MULTICLASS_ROOT / "results" / "stage3_quaternary" / "quaternary_cascade_summary.parquet")
    s4 = pd.read_parquet(MULTICLASS_ROOT / "results" / "async" / "async_cascade_summary.parquet")

    fig1_stage2_regimes_and_tiers(s2, fig_dir)
    fig2_ordering_impact(s2, fig_dir)
    fig3_contact_sheet(s2, out_analysis, fig_dir)
    fig4_stage3_and_async(s3, s4, fig_dir)
    fig5_stage2_zlib_scatter(s2, fig_dir)
    print(f"Saved 5 figures to {fig_dir}")


if __name__ == "__main__":
    main()
