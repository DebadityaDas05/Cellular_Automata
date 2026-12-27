"""Publication-ready summary figures for Mode 2 (persistent single column + uniform periodic mixing)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mode2 import MODE2_DIR, evolve_mode2_full
from ..mode1.pipeline import make_init_rows
from ..shared.rules import wolfram_class_label
from ..shared.simulator import center_slice


CLASS_COLORS = {"I": "#2b83ba", "II": "#1b9e77", "III": "#d95f02", "IV": "#7570b3", "?": "#666666"}


def _fig_dir() -> Path:
    fd = MODE2_DIR / "figures"
    fd.mkdir(parents=True, exist_ok=True)
    return fd


def plot_mode1_vs_mode2() -> Path:
    df = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")
    fig, ax = plt.subplots(figsize=(7.2, 6.2), constrained_layout=True)
    for cls in ["I", "II", "III", "IV"]:
        sub = df[df["wolfram_ref"] == cls]
        ax.scatter(
            sub["mode1_contained_cond"],
            sub["mode2_contained_cond"],
            s=52,
            alpha=0.88,
            color=CLASS_COLORS[cls],
            edgecolors="white",
            linewidths=0.5,
            label=f"Class {cls} (n={len(sub)})",
        )
    ax.plot([0, 1], [0, 1], "--", color="#666", lw=1.0, alpha=0.6)
    ax.axhline(0.9, color="#d62728", ls=":", lw=1.1, alpha=0.75)
    ax.axvline(0.9, color="#d62728", ls=":", lw=1.1, alpha=0.75)
    # Annotate rules that broke dramatically under persistent forcing
    broke = df[(df["mode1_contained_cond"] >= 0.9) & (df["mode2_contained_cond"] < 0.9)].sort_values("mode2_contained_cond")
    for _, row in broke.head(10).iterrows():
        ax.annotate(str(int(row["rule"])), (row["mode1_contained_cond"], row["mode2_contained_cond"]), xytext=(-14, -10), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Mode 1 Containment Rate (one-shot spark, k ∈ {1,3,5})")
    ax.set_ylabel("Mode 2 Containment Rate (persistent single column m=1)")
    ax.set_title("Mode 1 vs. Mode 2 Robustness — Which Rules Break Under Persistent Forcing?")
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.04, 1.04)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=True)
    out = _fig_dir() / "mode1_vs_mode2_scatter.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_uniform_regime_evolution() -> Path:
    df = pd.read_parquet(MODE2_DIR / "mode2_uniform_summary.parquet")
    regimes = ["base_dominant", "intermediate", "emergent_complex", "order_induced", "foreign_takeover"]
    colors = ["#2ca02c", "#f59e0b", "#9333ea", "#0ea5e9", "#ef4444"]
    spacings = sorted(df["spacing_d"].unique(), reverse=True)
    pct_table = []
    for d in spacings:
        sub = df[df["spacing_d"] == d]
        counts = sub["regime_tag"].value_counts(normalize=True) * 100.0
        pct_table.append([float(counts.get(rg, 0.0)) for rg in regimes])
    arr = np.array(pct_table)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    x = np.arange(len(spacings))
    bottom = np.zeros(len(spacings))
    for i, (rg, col) in enumerate(zip(regimes, colors)):
        ax.bar(x, arr[:, i], bottom=bottom, color=col, width=0.68, label=rg.replace("_", " "))
        bottom += arr[:, i]
    ax.set_xticks(x)
    ax.set_xticklabels([f"d={d}\n({100/d:.1f}% B)" for d in spacings])
    ax.set_ylabel("Share of 7,656 Directed Pairs (%)")
    ax.set_xlabel("Uniform Foreign Column Spacing d (on N = 1024)")
    ax.set_title("Regime Distribution Across Uniform Persistent Column Density (All 7,656 Pairs)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=5, frameon=True, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.2)
    out = _fig_dir() / "uniform_regime_breakdown.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_mode2_matrix() -> Path:
    df = pd.read_parquet(MODE2_DIR / "mode2_single_col_summary.parquet")
    dg = pd.read_parquet(MODE2_DIR / "robust_rules_mode2.parquet")
    order = dg.sort_values(["mode2_contained_cond", "mode2_heal_cond", "rule"], ascending=[False, False, True])["rule"].tolist()
    df_u2 = pd.read_parquet(MODE2_DIR / "mode2_uniform_summary.parquet")
    d2 = df_u2[df_u2["spacing_d"] == 2]

    m_cont = df.pivot(index="base_rule", columns="foreign_rule", values="contained_rate_cond").reindex(index=order, columns=order)
    m_z2 = d2.pivot(index="base_rule", columns="foreign_rule", values="mix_zlib_ratio_mean").reindex(index=order, columns=order)
    m_em = d2.pivot(index="base_rule", columns="foreign_rule", values="delta_zlib_vs_A").reindex(index=order, columns=order)

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), constrained_layout=True)
    panels = [
        (m_cont, "Mode 2 m=1 Containment (cond.)", "viridis", 0.0, 1.0),
        (m_z2, "d=2 (50/50 Alternating) zlib Ratio", "plasma", 0.0, 1.0),
        (m_em, "d=2 Δzlib vs Pure Base A", "coolwarm", -0.8, 0.8),
    ]
    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat.to_numpy(), aspect="equal", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Foreign Rule B")
        ax.set_ylabel("Base Rule A")
        ticks = np.arange(0, len(order), 11)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(order[i]) for i in ticks], fontsize=6.5, rotation=90)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(order[i]) for i in ticks], fontsize=6.5)
        fig.colorbar(im, ax=ax, shrink=0.78)
    fig.suptitle("Mode 2 Directed 88 × 87 Matrices: Persistent Impurity (m=1) & 50/50 Alternating Mix (d=2)", fontsize=12)
    out = _fig_dir() / "mode2_matrices.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_top_emergent_contact_sheet() -> Path:
    df_u = pd.read_parquet(MODE2_DIR / "mode2_uniform_summary.parquet")
    # Pick 5 strongest emergent complexity pairs where BOTH A and B are Class I/II (true emergence!)
    sub = df_u[
        (df_u["base_class_ref"].isin(["I", "II"]))
        & (df_u["foreign_class_ref"].isin(["I", "II"]))
        & (df_u["super_additive_zlib"])
        & (df_u["base_rule"] < df_u["foreign_rule"])
    ].copy()
    sub["gain"] = sub["mix_zlib_ratio_mean"] - np.maximum(sub["base_zlib_ratio_mean"], sub["foreign_zlib_ratio_mean"])
    top = sub.sort_values("gain", ascending=False).drop_duplicates(subset=["base_rule", "foreign_rule"]).head(5)

    if top.empty:
        return _fig_dir() / "mode2_emergent_none.png"

    fig, axes = plt.subplots(len(top), 3, figsize=(10.8, 2.35 * len(top)), constrained_layout=True)
    if len(top) == 1:
        axes = axes[None, :]

    for ri, row in enumerate(top.itertuples(index=False)):
        a, b, d = int(row.base_rule), int(row.foreign_rule), int(row.spacing_d)
        init_row = make_init_rows(20261222, 2, a, 1, 1024, 0.5)[0]
        pure_a, mixed, _ = evolve_mode2_full(a, b, init_row, 200, spacing=d)
        pure_b, _, _ = evolve_mode2_full(b, a, init_row, 200, spacing=None)
        sl = slice(0, 220)
        axes[ri, 0].imshow(pure_a[:, sl], aspect="auto", cmap="binary", interpolation="nearest")
        axes[ri, 0].set_title(f"Pure A={a} ({wolfram_class_label(a)}), z={row.base_zlib_ratio_mean:.2f}", fontsize=8.5)
        axes[ri, 1].imshow(pure_b[:, sl], aspect="auto", cmap="binary", interpolation="nearest")
        axes[ri, 1].set_title(f"Pure B={b} ({wolfram_class_label(b)}), z={row.foreign_zlib_ratio_mean:.2f}", fontsize=8.5)
        axes[ri, 2].imshow(mixed[:, sl], aspect="auto", cmap="binary", interpolation="nearest")
        axes[ri, 2].set_title(f"Mixed d={d}, z={row.mix_zlib_ratio_mean:.2f} (+{row.gain:.2f}!)", fontsize=8.5, color="#6b21a8")
        for c in range(3):
            axes[ri, c].set_xticks([])
            axes[ri, c].set_yticks([])

    fig.suptitle("Top Emergent Complexity Pairs (Class I/II + Class I/II → Higher zlib Than Either Parent!)", fontsize=11)
    out = _fig_dir() / "mode2_top_emergent.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        plot_mode1_vs_mode2(),
        plot_uniform_regime_evolution(),
        plot_mode2_matrix(),
        plot_top_emergent_contact_sheet(),
    ]
    for p in paths:
        print(f"Saved {p}")


if __name__ == "__main__":
    main()
