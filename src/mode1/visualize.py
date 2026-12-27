"""Publication-ready visualizations and on-demand deterministic spacetime re-renderer."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..shared.metrics import kaplan_meier_curve
from .pipeline import RESULTS_DIR, load_config, make_init_rows
from ..shared.rules import MINIMAL_RULES, wolfram_class_label
from ..shared.simulator import center_slice, evolve_sync_mode1_full


CLASS_COLORS = {"I": "#2b83ba", "II": "#1b9e77", "III": "#d95f02", "IV": "#7570b3", "?": "#666666"}


def _fig_dir(out_dir: Path) -> Path:
    fd = out_dir / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    return fd


def plot_sync_baseline_overview(out_dir: Path = RESULTS_DIR) -> Path:
    df = pd.read_parquet(out_dir / "baselines_sync.parquet").sort_values("hL_norm_mean").reset_index(drop=True)
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), sharex=True, constrained_layout=True)

    colors = [CLASS_COLORS.get(c, "#666666") for c in df["wolfram_ref"]]
    x = np.arange(len(df))

    axes[0].bar(x, df["hL_norm_mean"], yerr=df["hL_norm_std"], color=colors, edgecolor="none", capsize=1.5, alpha=0.9)
    axes[0].set_ylabel("Spatial Block Entropy\n$H_4 / 4$ (bits)")
    axes[0].set_title("88 Minimal Representative ECAs — Synchronous Pure Baselines (sorted by $H_4/4$)")
    axes[0].set_ylim(0, 1.08)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].plot(x, df["entropy_rate_mean"], "o-", ms=3.5, lw=1.0, label="Entropy rate $\\Delta h = H_4 - H_3$", color="#1f77b4")
    axes[1].plot(x, df["zlib_ratio_mean"], "s-", ms=3.0, lw=1.0, label="zlib ratio", color="#d62728", alpha=0.85)
    axes[1].plot(x, df["activity_mean"], "^-", ms=3.0, lw=1.0, label="Activity (flip rate)", color="#2ca02c", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["rule"].astype(str), rotation=90, fontsize=6.5)
    axes[1].set_xlabel("Minimal Representative ECA Rule Number")
    axes[1].set_ylabel("Metric Value")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(loc="upper left", frameon=True, fontsize=8.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[k], label=f"Class {k} (ref)") for k in ["I", "II", "III", "IV"]]
    axes[0].legend(handles=handles, loc="upper left", ncol=4, frameon=True, fontsize=8.5)

    out_path = _fig_dir(out_dir) / "sync_baseline_overview.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_robustness_matrices(out_dir: Path = RESULTS_DIR, k_val: int = 5) -> Path:
    df = pd.read_parquet(out_dir / "sync_mode1_summary.parquet")
    df_gate = pd.read_csv(out_dir / "robust_rules.csv")
    order = df_gate.sort_values(["contained_rate_cond", "heal_rate_cond", "rule"], ascending=[False, False, True])["rule"].tolist()
    sub = df[df["k"] == k_val]

    mat_cont = sub.pivot(index="base_rule", columns="foreign_rule", values="contained_rate_cond").reindex(index=order, columns=order)
    mat_speed = sub.pivot(index="base_rule", columns="foreign_rule", values="mean_spread_speed_cond").reindex(index=order, columns=order)
    mat_dh = sub.pivot(index="base_rule", columns="foreign_rule", values="mean_abs_dhL_cond").reindex(index=order, columns=order)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)
    panels = [
        (mat_cont, f"Containment Rate (cond., k={k_val})", "viridis", 0.0, 1.0),
        (mat_speed, f"Damage Spread Speed (cond., k={k_val})", "magma", 0.0, 1.0),
        (mat_dh, f"$|\\Delta (H_4/4)|$ Macro Shift (cond., k={k_val})", "inferno", 0.0, 0.5),
    ]
    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat.to_numpy(), aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Foreign Rule (sorted by robustness)")
        ax.set_ylabel("Base Rule (sorted by robustness)")
        ticks = np.arange(0, len(order), 11)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(order[i]) for i in ticks], fontsize=6.5, rotation=90)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(order[i]) for i in ticks], fontsize=6.5)
        fig.colorbar(im, ax=ax, shrink=0.78)

    fig.suptitle(f"Directed 88 × 87 Mode 1 Robustness Matrices (k = {k_val}, conditional on non-trivial Row-1 perturbation)", fontsize=12)
    out_path = _fig_dir(out_dir) / f"sync_robustness_matrices_k{k_val}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_robustness_vs_k(out_dir: Path = RESULTS_DIR) -> Path:
    df = pd.read_parquet(out_dir / "sync_mode1_summary.parquet")
    # Weighted conditional rates per (base_rule, k)
    grouped = []
    for (rule, cls, k_val), grp in df.groupby(["base_rule", "base_class_ref", "k"]):
        nt = grp["n_nontrivial"].sum()
        if nt == 0:
            continue
        grouped.append(
            {
                "rule": rule,
                "class_ref": cls,
                "k": k_val,
                "contained": (grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt,
                "healed": (grp["heal_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt,
                "macro": (grp["macro_preserve_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt,
                "speed": (grp["mean_spread_speed_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt,
            }
        )
    gdf = pd.DataFrame(grouped)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), sharex=True, constrained_layout=True)
    metrics = [
        ("contained", "Containment Rate (cond.)", axes[0]),
        ("healed", "Exact Self-Heal Rate (cond.)", axes[1]),
        ("macro", "Macro-Pattern Preserve Rate (cond.)", axes[2]),
    ]
    for col, ylabel, ax in metrics:
        for cls in ["I", "II", "III", "IV"]:
            sub = gdf[gdf["class_ref"] == cls]
            if sub.empty:
                continue
            stats = sub.groupby("k")[col].agg(["mean", "std"]).reset_index()
            ax.plot(stats["k"], stats["mean"], "o-", lw=2.0, color=CLASS_COLORS[cls], label=f"Class {cls} (n={sub['rule'].nunique()})")
            ax.fill_between(
                stats["k"],
                np.clip(stats["mean"] - stats["std"].fillna(0), 0, 1),
                np.clip(stats["mean"] + stats["std"].fillna(0), 0, 1),
                color=CLASS_COLORS[cls],
                alpha=0.14,
            )
        ax.set_xlabel("Foreign Block Width $k$ (cells)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.suptitle("Mode 1 Robustness Decay vs. Foreign Block Width $k$ (Mean ± SD across rules in each literature class)", fontsize=11.5)
    out_path = _fig_dir(out_dir) / "robustness_vs_k.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_contact_sheet(cfg: dict, out_dir: Path = RESULTS_DIR, k_val: int = 5, seed_idx: int = 0) -> Path:
    """Compact montage of real spacetime difference diagrams (pure | mixed | diff) for representative regimes."""
    df_gate = pd.read_csv(out_dir / "robust_rules.csv")
    df_pairs = pd.read_parquet(out_dir / "sync_mode1_summary.parquet")
    sub = df_pairs[(df_pairs["k"] == k_val) & (df_pairs["n_nontrivial"] > 0)].copy()

    examples: list[tuple[str, int, int]] = []
    # 1. Exact healer
    healers = df_gate[df_gate["robust_exact_heal"] & (df_gate["rho_mean"] > 0.01)]
    if healers.empty:
        healers = df_gate[df_gate["robust_exact_heal"]]
    if not healers.empty:
        a = int(healers.iloc[0]["rule"])
        cands = sub[(sub["base_rule"] == a) & (sub["heal_rate_cond"] > 0.9)]
        if not cands.empty:
            examples.append(("Exact heal", a, int(cands.iloc[0]["foreign_rule"])))

    # 2. Contained but NOT healed (localized defect)
    loc = sub[(sub["contained_rate_cond"] >= 0.95) & (sub["heal_rate_cond"] <= 0.1)]
    if not loc.empty:
        r = loc.iloc[0]
        examples.append(("Localized defect", int(r["base_rule"]), int(r["foreign_rule"])))

    # 3. Class III macro-invariant false positive (spreads fast, Δh4 ~ 0)
    fp = sub[(sub["mean_spread_speed_cond"] >= 0.7) & (sub["macro_preserve_rate_cond"] >= 0.9) & (sub["base_class_ref"] == "III")]
    if not fp.empty:
        r = fp.iloc[0]
        examples.append(("Macro-inv. chaos", int(r["base_rule"]), int(r["foreign_rule"])))

    # 4. Severe invasion / pattern destruction (low macro preserve, high speed)
    inv = sub[(sub["mean_spread_speed_cond"] >= 0.5) & (sub["mean_abs_dhL_cond"] >= 0.25)].sort_values("mean_abs_dhL_cond", ascending=False)
    if not inv.empty:
        r = inv.iloc[0]
        examples.append(("Pattern altered", int(r["base_rule"]), int(r["foreign_rule"])))

    # 5. Class IV example (110 or 54)
    c4 = sub[sub["base_rule"].isin([110, 54])].sort_values("mean_final_hamming_win_cond", ascending=False)
    if not c4.empty:
        r = c4.iloc[0]
        examples.append(("Class IV base", int(r["base_rule"]), int(r["foreign_rule"])))

    if not examples:
        examples = [("Sample", 232, 30), ("Sample", 108, 90), ("Sample", 30, 0), ("Sample", 110, 184)]

    steps = int(cfg["sync"]["steps"])
    n_cells = int(cfg["sync"]["lattice_size"])
    view_w = min(300, n_cells)
    view_sl = center_slice(n_cells, view_w)
    s_count = int(cfg["sync"]["num_seeds"])

    fig, axes = plt.subplots(len(examples), 3, figsize=(10.5, 2.35 * len(examples)), constrained_layout=True)
    if len(examples) == 1:
        axes = axes[None, :]

    for row_i, (label, a, b) in enumerate(examples):
        init_rows = make_init_rows(int(cfg["seed_root"]), 1, a, s_count, n_cells, float(cfg["sync"]["init_density"]))
        chosen_s = min(seed_idx, s_count - 1)
        pure, mixed = evolve_sync_mode1_full(a, b, init_rows[chosen_s], k_val, steps)
        # Ensure we show a real non-trivial Row-1 perturbation when one exists
        if not (pure[1] != mixed[1]).any():
            for cand_s in range(s_count):
                pu_c, mx_c = evolve_sync_mode1_full(a, b, init_rows[cand_s], k_val, steps)
                if (pu_c[1] != mx_c[1]).any():
                    chosen_s, pure, mixed = cand_s, pu_c, mx_c
                    break
        diff = (pure != mixed).astype(np.uint8)
        flips1 = int((pure[1] != mixed[1]).sum())

        titles = [f"{label}: Pure A={a}", f"Injected A={a}, B={b} (k={k_val}, s={chosen_s}, f₁={flips1})", f"Diff |A+B − A| (t=0..{steps})"]
        imgs = [pure[:, view_sl], mixed[:, view_sl], diff[:, view_sl]]
        cmaps = ["binary", "binary", "Reds"]
        for col_i in range(3):
            ax = axes[row_i, col_i]
            ax.imshow(imgs[col_i], aspect="auto", cmap=cmaps[col_i], vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(titles[col_i], fontsize=8.5)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Mode 1 Contact Sheet (k={k_val}, central {view_w} cells of N={n_cells} infinite-exact lattice)", fontsize=11)
    out_path = _fig_dir(out_dir) / f"contact_sheet_mode1_k{k_val}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_async_results(out_dir: Path = RESULTS_DIR) -> list[Path]:
    summary_path = out_dir / "async_robust_summary.parquet"
    trials_path = out_dir / "async_robust_trials.parquet"
    if not summary_path.exists() or not trials_path.exists():
        return []
    df_sum = pd.read_parquet(summary_path)
    df_tr = pd.read_parquet(trials_path)
    if df_sum.empty or df_tr.empty:
        return []

    paths: list[Path] = []

    # 1. Heatmap: convergence fraction & median effective convergence time
    mode_order = sorted([m for m in df_sum["async_mode"].unique() if m != "random_seq"]) + (
        ["random_seq"] if "random_seq" in df_sum["async_mode"].unique() else []
    )
    piv_conv = df_sum.pivot(index="rule", columns="async_mode", values="conv_fraction")[mode_order]
    piv_rmst = df_sum.pivot(index="rule", columns="async_mode", values="rmst_eff_sweeps")[mode_order]
    piv_act = df_sum.pivot(index="rule", columns="async_mode", values="final_activity_mean")[mode_order]

    # Sort rules by mean convergence fraction descending
    rule_order = piv_conv.mean(axis=1).sort_values(ascending=False).index.tolist()
    piv_conv = piv_conv.reindex(rule_order)
    piv_rmst = piv_rmst.reindex(rule_order)
    piv_act = piv_act.reindex(rule_order)

    fig_h = max(5.0, 0.24 * len(rule_order) + 2.2)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, fig_h), sharey=True, constrained_layout=True)

    for ax, (piv, title, cmap, vmin, vmax) in zip(
        axes,
        [
            (piv_conv, "Fixed-Point Conv. Fraction $f_{\\mathrm{conv}}$", "YlGn", 0.0, 1.0),
            (piv_rmst, "Restricted Mean $T_c$ (eff. sweeps)", "viridis_r", 0.0, float(df_sum["horizon_eff_sweeps"].max())),
            (piv_act, "Asymptotic Active Fraction $a_\\infty$", "OrRd", 0.0, float(max(0.05, df_sum["final_activity_mean"].max()))),
        ],
    ):
        im = ax.imshow(piv.to_numpy(), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(np.arange(len(mode_order)))
        ax.set_xticklabels(mode_order, rotation=35, ha="right", fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.7)

    ylabels = [f"{r} ({wolfram_class_label(int(r))})" for r in rule_order]
    axes[0].set_yticks(np.arange(len(rule_order)))
    axes[0].set_yticklabels(ylabels, fontsize=7.5)
    axes[0].set_ylabel("Robust Base Rule (literature class)")
    fig.suptitle(f"Async Convergence Summary for {len(rule_order)} Mode-1 Robust Base Rules", fontsize=11.5)
    p1 = _fig_dir(out_dir) / "async_summary_heatmap.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths.append(p1)

    # 2. Kaplan-Meier survival curves for random_seq and alpha_0.5
    km_modes = [m for m in ["alpha_0.5", "random_seq"] if m in mode_order]
    if km_modes:
        fig, axes = plt.subplots(1, len(km_modes), figsize=(6.5 * len(km_modes), 5.0), squeeze=False, constrained_layout=True)
        for ax, mname in zip(axes[0], km_modes):
            sub_m = df_tr[df_tr["async_mode"] == mname]
            # Show up to 12 most informative rules (mix of fast, medium, slow/non-converging)
            rmst_series = df_sum[df_sum["async_mode"] == mname].set_index("rule")["rmst_eff_sweeps"].sort_values()
            if len(rmst_series) > 12:
                pick_idx = np.linspace(0, len(rmst_series) - 1, 12, dtype=int)
                pick_rules = rmst_series.index[pick_idx].tolist()
            else:
                pick_rules = rmst_series.index.tolist()
            cmap = plt.get_cmap("tab20")
            for i, r in enumerate(pick_rules):
                sr = sub_m[sub_m["rule"] == r]
                t_km, s_km = kaplan_meier_curve(sr["conv_eff_sweeps"].to_numpy(), sr["converged"].to_numpy())
                ax.step(t_km, s_km, where="post", lw=1.6, color=cmap(i % 20), label=f"Rule {r} ({wolfram_class_label(int(r))})")
            ax.set_xscale("symlog", linthresh=1.0)
            ax.set_xlim(left=0.0)
            ax.set_xlabel("Effective Sweeps (log scale)")
            ax.set_ylabel("Survival $P(T_c > t)$ (not yet converged)")
            ax.set_title(f"Kaplan–Meier Curves — {mname}")
            ax.set_ylim(-0.03, 1.04)
            ax.grid(alpha=0.25, which="both")
            ax.legend(fontsize=7.2, loc="best", ncol=2, frameon=True)
        p2 = _fig_dir(out_dir) / "async_convergence_km.png"
        fig.savefig(p2, dpi=180)
        plt.close(fig)
        paths.append(p2)

    return paths


def render_single_pair(cfg: dict, base_rule: int, foreign_rule: int, k_val: int, seed_idx: int, out_path: Path) -> Path:
    steps = int(cfg["sync"]["steps"])
    n_cells = int(cfg["sync"]["lattice_size"])
    s_count = int(cfg["sync"]["num_seeds"])
    view_w = min(350, n_cells)
    view_sl = center_slice(n_cells, view_w)
    init_rows = make_init_rows(int(cfg["seed_root"]), 1, base_rule, max(s_count, seed_idx + 1), n_cells, float(cfg["sync"]["init_density"]))
    pure, mixed = evolve_sync_mode1_full(base_rule, foreign_rule, init_rows[seed_idx], k_val, steps)
    diff = (pure != mixed).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), constrained_layout=True)
    for ax, img, title, cmap in zip(
        axes,
        [pure[:, view_sl], mixed[:, view_sl], diff[:, view_sl]],
        [f"Pure Base A={base_rule}", f"Mode 1 A={base_rule}, B={foreign_rule}, k={k_val}", f"Diff |A+B − A| (final sum={int(diff[-1].sum())})"],
        ["binary", "binary", "Reds"],
    ):
        ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(f"Central {view_w} cells (of N={n_cells})")
        ax.set_ylabel("Time step t")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures or re-render any Mode 1 pair on demand")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--pair", type=int, nargs=2, metavar=("BASE", "FOREIGN"), default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.pair is not None:
        a, b = args.pair
        p = render_single_pair(cfg, a, b, args.k, args.seed, _fig_dir(args.out_dir) / f"pair_{a}_{b}_k{args.k}_s{args.seed}.png")
        print(f"Saved {p}")
        return

    generated = [
        plot_sync_baseline_overview(args.out_dir),
        plot_robustness_matrices(args.out_dir, k_val=args.k),
        plot_robustness_vs_k(args.out_dir),
        plot_contact_sheet(cfg, args.out_dir, k_val=args.k, seed_idx=args.seed),
    ]
    generated.extend(plot_async_results(args.out_dir))
    for p in generated:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
