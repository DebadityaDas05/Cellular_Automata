"""Summary figures for the 39x87 Mode 2 Asynchronous Binary Mixing study (constant N=1024)."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .mode2 import MODE2_DIR


def main() -> None:
    df = pd.read_parquet(MODE2_DIR / "async_mix" / "async_mode2_mix_summary.parquet")
    out_dir = MODE2_DIR / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    layout_order = ["m1", "d64", "d32", "d16", "d8", "d4", "d2"]
    layout_labels = ["m=1\n(0.1%)", "d=64\n(1.6%)", "d=32\n(3.1%)", "d=16\n(6.3%)", "d=8\n(12.5%)", "d=4\n(25%)", "d=2\n(50%)"]
    alphas = ["alpha_0.2", "alpha_0.5", "alpha_0.8"]
    colors = ["#2563eb", "#16a34a", "#dc2626"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    # Panel 1: Mean fixed-point convergence fraction across layouts & alpha
    for a_name, col in zip(alphas, colors):
        sub = df[df["async_mode"] == a_name]
        stats = sub.groupby("layout")["conv_fraction"].mean().reindex(layout_order)
        axes[0].plot(np.arange(len(layout_order)), stats.to_numpy(), "o-", lw=2.1, color=col, label=a_name)
    axes[0].set_xticks(np.arange(len(layout_order)))
    axes[0].set_xticklabels(layout_labels, fontsize=8.5)
    axes[0].set_ylabel("Mean Convergence Fraction $f_{\\mathrm{conv}}$")
    axes[0].set_title("Convergence vs. Foreign Density (3,393 pairs)")
    axes[0].set_ylim(-0.02, 0.72)
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=True, fontsize=8.5)

    # Panel 2: Mean asymptotic active fraction vs layout
    for a_name, col in zip(alphas, colors):
        sub = df[df["async_mode"] == a_name]
        stats = sub.groupby("layout")["final_activity_mean"].mean().reindex(layout_order)
        axes[1].plot(np.arange(len(layout_order)), stats.to_numpy(), "o-", lw=2.1, color=col, label=a_name)
    axes[1].set_xticks(np.arange(len(layout_order)))
    axes[1].set_xticklabels(layout_labels, fontsize=8.5)
    axes[1].set_ylabel("Mean Asymptotic Active Fraction $a_\\infty$")
    axes[1].set_title("Residual Activity vs. Foreign Density")
    axes[1].grid(alpha=0.25)

    # Panel 3: Heatmap of convergence fraction (39 robust base rules x 7 layouts, alpha_0.5)
    sub5 = df[df["async_mode"] == "alpha_0.5"]
    piv = sub5.pivot_table(index="base_rule", columns="layout", values="conv_fraction", aggfunc="mean")[layout_order]
    order_r = piv.mean(axis=1).sort_values(ascending=False).index.tolist()
    piv = piv.reindex(order_r)
    im = axes[2].imshow(piv.to_numpy(), aspect="auto", cmap="YlGn", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[2].set_xticks(np.arange(len(layout_order)))
    axes[2].set_xticklabels(["m1", "d64", "d32", "d16", "d8", "d4", "d2"], fontsize=8)
    axes[2].set_yticks(np.arange(len(order_r)))
    axes[2].set_yticklabels([str(r) for r in order_r], fontsize=6.5)
    axes[2].set_title("Mean $f_{\\mathrm{conv}}$ Across 87 Foreign Rules ($\\alpha=0.5$)")
    axes[2].set_ylabel("Mode-2 Robust Base Rule A")
    fig.colorbar(im, ax=axes[2], shrink=0.8)

    fig.suptitle("Mode 2 Asynchronous Binary Mixing — 39 Robust Bases × 87 Foreign Rules (Constant N = 1024, H = 500 eff. sweeps)", fontsize=11.5)
    out_path = out_dir / "async_mix_summary.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
