"""Mode 2 (persistent spatial injection) & uniform multi-column periodic rule mixing pipeline.

Part 1: Single persistent foreign column (m = 1, centered on N = 1024, T = 250 — exact infinite-lattice cone).
Part 2: Uniformly spaced persistent foreign columns (d in {64, 32, 16, 8, 4, 2} on N = 512, T = 250).
Part 3: Side-by-side Mode 1 vs Mode 2 robustness comparison + equalized-horizon async tests for Mode 2 survivors.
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

from ..shared.metrics import diff_span_stats, restricted_mean_time, spatial_block_metrics_batch
from ..mode1.pipeline import make_init_rows
from ..shared.rules import MINIMAL_RULES, rule_lut, wolfram_class_label
from ..shared.simulator import (
    center_slice,
    evolve_async_alpha,
    evolve_async_sequential,
    evolve_sync_pure_window,
    step_sync_batch,
)


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
MODE1_DIR = ROOT_DIR / "results" / "mode1"
MODE2_DIR = ROOT_DIR / "results" / "mode2"

# Mode 2 configuration (single source of truth, logged into mode2_manifest.json)
MODE2_CFG: dict[str, Any] = {
    "seed_root": 20261222,
    "single_col": {
        "lattice_size": 1024,       # 1 + 2*250 = 501 <= 1024 (zero cone self-wrap); 256 + 2*250 = 756 <= 1024 (exact infinite obs)
        "steps": 250,
        "obs_window": 256,
        "metric_time_window": 50,
        "num_seeds": 16,
        "init_density": 0.5,
        "block_size": 4,
    },
    "uniform": {
        "lattice_size": 1024,       # Standardized constant N=1024 across ALL experiments; divisible by 64..2
        "spacings": [64, 32, 16, 8, 4, 2],
        "steps": 250,
        "metric_time_window": 50,
        "num_seeds": 10,
        "init_density": 0.5,
        "block_size": 4,
    },
    "gate": {
        "pass_threshold": 0.90,
        "heal_threshold": 0.90,
        "speed_tol": 0.05,
        "width_margin": 12,
        "delta_h_tol": 0.05,
        "delta_rho_tol": 0.05,
        "emergence_zlib_margin": 0.05,
        "takeover_margin": 0.05,
    },
    "async_mode2": {
        "lattice_size": 1024,       # Standardized constant N=1024 across ALL experiments
        "eff_sweep_horizon": 2000,  # EQUALIZED effective-sweep horizon across ALL async modes!
        "num_seeds": 30,
        "init_density": 0.5,
        "alphas": [0.2, 0.5, 0.8],
        "include_fully_async": True,
        "metric_time_window": 50,
        "block_size": 4,
    },
}


def foreign_column_mask(lattice_size: int, spacing: int | None) -> np.ndarray:
    """
    Boolean mask of columns permanently running foreign rule B.
    - If spacing is None: single centered column (m = 1, index (N - 1) // 2).
    - Otherwise: uniformly spaced columns starting at 0: indices 0, spacing, 2*spacing, ...
    """
    mask = np.zeros(lattice_size, dtype=bool)
    if spacing is None:
        mask[(lattice_size - 1) // 2] = True
    else:
        if lattice_size % spacing != 0:
            raise ValueError(f"lattice_size={lattice_size} must be divisible by spacing={spacing}")
        mask[::spacing] = True
    return mask


def evolve_mode2_full(
    base_rule: int,
    foreign_rule: int,
    init_row: np.ndarray,
    steps: int,
    spacing: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Mode 2 full spacetime trajectory for single seed visualization.
    Returns (pure_grid, mixed_grid, foreign_mask).
    Each grid has shape (steps + 1, N), uint8.
    """
    lut_a = rule_lut(base_rule)
    lut_b = rule_lut(foreign_rule)
    n_cells = init_row.shape[0]
    fmask = foreign_column_mask(n_cells, spacing)

    pure = np.empty((steps + 1, n_cells), dtype=np.uint8)
    mixed = np.empty((steps + 1, n_cells), dtype=np.uint8)
    pure[0] = init_row
    mixed[0] = init_row

    for t in range(1, steps + 1):
        pure[t] = step_sync_batch(pure[t - 1], lut_a)
        nxt_a = step_sync_batch(mixed[t - 1], lut_a)
        nxt_b = step_sync_batch(mixed[t - 1], lut_b)
        mixed[t] = np.where(fmask, nxt_b, nxt_a)

    return pure, mixed, fmask


def step_mode2_batch(state: np.ndarray, lut_a: np.ndarray, lut_b: np.ndarray, fmask: np.ndarray) -> np.ndarray:
    """Advance batch (..., N) by 1 synchronous persistent-defect step."""
    left = np.roll(state, 1, axis=-1)
    right = np.roll(state, -1, axis=-1)
    idx = (left << 2) | (state << 1) | right
    nxt_a = lut_a[idx]
    nxt_b = lut_b[idx]
    return np.where(fmask, nxt_b, nxt_a)


def _mode2_single_worker(args: tuple[int, list[int], dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Single persistent column (m = 1, centered on N = 1024) for one base rule A against all foreign B."""
    base_rule, foreign_rules, cfg = args
    seed_root = int(cfg["seed_root"])
    sc = cfg["single_col"]
    gc = cfg["gate"]

    n_cells = int(sc["lattice_size"])
    steps = int(sc["steps"])
    w_obs = int(sc["obs_window"])
    w_t = int(sc["metric_time_window"])
    s_count = int(sc["num_seeds"])
    density = float(sc["init_density"])
    block_size = int(sc["block_size"])

    speed_tol = float(gc["speed_tol"])
    width_margin = int(gc["width_margin"])
    dh_tol = float(gc["delta_h_tol"])
    drho_tol = float(gc["delta_rho_tol"])

    obs_sl = center_slice(n_cells, w_obs)
    fmask = foreign_column_mask(n_cells, None)
    base_only_mask = ~fmask
    col_idx = int(np.nonzero(fmask)[0][0])

    lut_a = rule_lut(base_rule)
    init_rows = make_init_rows(seed_root, 1, base_rule, s_count, n_cells, density)

    # Pure baseline trajectory saved in RAM (250 * 16 * 1024 bytes = 4.1 MB)
    pure_states = np.empty((steps, s_count, n_cells), dtype=np.uint8)
    state_p = init_rows.copy()
    for t in range(steps):
        state_p = step_sync_batch(state_p, lut_a)
        pure_states[t] = state_p

    obs_tail_a = np.transpose(pure_states[steps - w_t : steps, :, obs_sl], (1, 0, 2))
    base_m = spatial_block_metrics_batch(obs_tail_a, block_size=block_size)

    base_rec: dict[str, Any] = {
        "rule": base_rule,
        "wolfram_ref": wolfram_class_label(base_rule),
        "n_seeds": s_count,
        "rho_mean": float(base_m["rho"].mean()),
        "h1_mean": float(base_m["h1"].mean()),
        "hL_norm_mean": float(base_m["hL_norm"].mean()),
        "entropy_rate_mean": float(base_m["entropy_rate"].mean()),
        "activity_mean": float(base_m["activity"].mean()),
        "zlib_ratio_mean": float(base_m["zlib_ratio"].mean()),
    }

    t_start_save = steps - w_t + 1
    denom_speed = float(max(1, 2 * (steps - 1)))
    cone_denom = float(1 + 2 * steps)
    base_only_win_count = float(base_only_mask[obs_sl].sum())

    rows: list[dict[str, Any]] = []
    for foreign_rule in foreign_rules:
        if foreign_rule == base_rule:
            continue
        lut_b = rule_lut(foreign_rule)

        state = init_rows.copy()
        ever_flipped = np.zeros(s_count, dtype=bool)
        first_flip_t = np.zeros(s_count, dtype=np.int32)
        max_width = np.zeros(s_count, dtype=np.int32)
        final_width = np.zeros(s_count, dtype=np.int32)
        final_ham_count = np.zeros(s_count, dtype=np.int32)
        final_ham_win_count = np.zeros(s_count, dtype=np.int32)
        final_ham_base_win_count = np.zeros(s_count, dtype=np.int32)
        obs_tails = np.empty((s_count, w_t, w_obs), dtype=np.uint8)
        save_i = 0

        # Track whether column itself changed vs pure A across all steps (nontrivial injection)
        for t in range(1, steps + 1):
            state = step_mode2_batch(state, lut_a, lut_b, fmask)
            diff = state != pure_states[t - 1]
            wt, ct = diff_span_stats(diff)
            newly_flipped = (~ever_flipped) & (ct > 0)
            if newly_flipped.any():
                ever_flipped[newly_flipped] = True
                first_flip_t[newly_flipped] = t
            max_width = np.maximum(max_width, wt)

            if t >= t_start_save:
                obs_tails[:, save_i, :] = state[:, obs_sl]
                save_i += 1
            if t == steps:
                final_width = wt
                final_ham_count = ct
                d_obs = diff[:, obs_sl]
                final_ham_win_count = d_obs.sum(axis=1, dtype=np.int32)
                # Exclude the foreign column itself (index col_idx inside obs_sl)
                col_in_obs = col_idx - obs_sl.start
                final_ham_base_win_count = final_ham_win_count - d_obs[:, col_in_obs].astype(np.int32)

        mix_m = spatial_block_metrics_batch(obs_tails, block_size=block_size)
        abs_dhL = np.abs(mix_m["hL_norm"] - base_m["hL_norm"])
        abs_drho = np.abs(mix_m["rho"] - base_m["rho"])
        abs_dzlib = np.abs(mix_m["zlib_ratio"] - base_m["zlib_ratio"])
        abs_dact = np.abs(mix_m["activity"] - base_m["activity"])

        speed = np.maximum(0.0, (final_width - 1.0) / denom_speed)
        healed = final_width == 0
        contained = (final_width <= (1 + width_margin)) | (speed <= speed_tol)
        macro_pres = (abs_dhL <= dh_tol) & (abs_drho <= drho_tol)

        nt = ever_flipped
        n_nt = int(nt.sum())
        ham_win = final_ham_win_count / float(w_obs)
        ham_base_win = final_ham_base_win_count / base_only_win_count
        ham_cone = final_ham_count / cone_denom

        rows.append(
            {
                "base_rule": base_rule,
                "foreign_rule": foreign_rule,
                "base_class_ref": wolfram_class_label(base_rule),
                "foreign_class_ref": wolfram_class_label(foreign_rule),
                "n_seeds": s_count,
                "n_nontrivial": n_nt,
                "mean_first_flip_t": float(first_flip_t[nt].mean()) if n_nt > 0 else np.nan,
                "heal_rate_all": float(healed.mean()),
                "contained_rate_all": float(contained.mean()),
                "macro_preserve_rate_all": float(macro_pres.mean()),
                "heal_rate_cond": float(healed[nt].mean()) if n_nt > 0 else np.nan,
                "contained_rate_cond": float(contained[nt].mean()) if n_nt > 0 else np.nan,
                "macro_preserve_rate_cond": float(macro_pres[nt].mean()) if n_nt > 0 else np.nan,
                "mean_spread_speed_cond": float(speed[nt].mean()) if n_nt > 0 else np.nan,
                "mean_final_width_cond": float(final_width[nt].mean()) if n_nt > 0 else np.nan,
                "mean_max_width_cond": float(max_width[nt].mean()) if n_nt > 0 else np.nan,
                "mean_final_hamming_win_cond": float(ham_win[nt].mean()) if n_nt > 0 else np.nan,
                "mean_final_hamming_base_win_cond": float(ham_base_win[nt].mean()) if n_nt > 0 else np.nan,
                "mean_final_hamming_cone_cond": float(ham_cone[nt].mean()) if n_nt > 0 else np.nan,
                "mix_rho_mean": float(mix_m["rho"].mean()),
                "mix_h1_mean": float(mix_m["h1"].mean()),
                "mix_hL_norm_mean": float(mix_m["hL_norm"].mean()),
                "mix_entropy_rate_mean": float(mix_m["entropy_rate"].mean()),
                "mix_activity_mean": float(mix_m["activity"].mean()),
                "mix_zlib_ratio_mean": float(mix_m["zlib_ratio"].mean()),
                "mean_abs_dhL_cond": float(abs_dhL[nt].mean()) if n_nt > 0 else np.nan,
                "mean_abs_drho_cond": float(abs_drho[nt].mean()) if n_nt > 0 else np.nan,
                "mean_abs_dzlib_cond": float(abs_dzlib[nt].mean()) if n_nt > 0 else np.nan,
                "mean_abs_dact_cond": float(abs_dact[nt].mean()) if n_nt > 0 else np.nan,
            }
        )

    return base_rec, rows


def _mode2_uniform_worker(args: tuple[int, list[int], dict[str, Any], dict[int, dict[str, float]]]) -> list[dict[str, Any]]:
    """Uniformly spaced persistent foreign columns d in {64, 32, 16, 8, 4, 2} on N = 512."""
    base_rule, foreign_rules, cfg, pure_baselines = args
    seed_root = int(cfg["seed_root"])
    uc = cfg["uniform"]
    gc = cfg["gate"]

    n_cells = int(uc["lattice_size"])
    spacings = [int(d) for d in uc["spacings"]]
    steps = int(uc["steps"])
    w_t = int(uc["metric_time_window"])
    s_count = int(uc["num_seeds"])
    density = float(uc["init_density"])
    block_size = int(uc["block_size"])

    emerg_margin = float(gc["emergence_zlib_margin"])
    take_margin = float(gc["takeover_margin"])

    lut_a = rule_lut(base_rule)
    init_rows = make_init_rows(seed_root, 2, base_rule, s_count, n_cells, density)

    # Pure A final state & tail metrics
    _, obs_tail_a, final_a = evolve_sync_pure_window(base_rule, init_rows, steps, n_cells, w_t)
    bm_a = spatial_block_metrics_batch(obs_tail_a, block_size=block_size)
    a_hL = float(bm_a["hL_norm"].mean())
    a_zlib = float(bm_a["zlib_ratio"].mean())
    a_rho = float(bm_a["rho"].mean())
    a_act = float(bm_a["activity"].mean())

    fmasks = {d: foreign_column_mask(n_cells, d) for d in spacings}
    base_masks = {d: ~fmasks[d] for d in spacings}
    base_counts = {d: float(base_masks[d].sum()) for d in spacings}
    t_start_save = steps - w_t + 1

    rows: list[dict[str, Any]] = []
    for foreign_rule in foreign_rules:
        if foreign_rule == base_rule:
            continue
        lut_b = rule_lut(foreign_rule)
        pb = pure_baselines[foreign_rule]
        b_hL = pb["hL_norm_mean"]
        b_zlib = pb["zlib_ratio_mean"]
        b_rho = pb["rho_mean"]
        b_act = pb["activity_mean"]

        for d in spacings:
            fmask = fmasks[d]
            bmask = base_masks[d]
            state = init_rows.copy()
            obs_tails = np.empty((s_count, w_t, n_cells), dtype=np.uint8)
            save_i = 0

            for t in range(1, steps + 1):
                state = step_mode2_batch(state, lut_a, lut_b, fmask)
                if t >= t_start_save:
                    obs_tails[:, save_i, :] = state
                    save_i += 1

            diff = state != final_a
            ham_all = float(diff.mean())
            ham_base_only = float(diff[:, bmask].sum() / (s_count * base_counts[d]))

            mm = spatial_block_metrics_batch(obs_tails, block_size=block_size)
            m_rho = float(mm["rho"].mean())
            m_h1 = float(mm["h1"].mean())
            m_hL = float(mm["hL_norm"].mean())
            m_rate = float(mm["entropy_rate"].mean())
            m_act = float(mm["activity"].mean())
            m_zlib = float(mm["zlib_ratio"].mean())

            dhL_A = m_hL - a_hL
            dhL_B = m_hL - b_hL
            dzlib_A = m_zlib - a_zlib
            dzlib_B = m_zlib - b_zlib

            max_z = max(a_zlib, b_zlib)
            min_z = min(a_zlib, b_zlib)
            super_add_z = m_zlib > (max_z + emerg_margin)
            suppress_z = m_zlib < (min_z - emerg_margin)

            if super_add_z:
                regime = "emergent_complex"
            elif suppress_z:
                regime = "order_induced"
            elif abs(dzlib_A) <= take_margin and abs(dhL_A) <= take_margin and ham_base_only <= 0.08:
                regime = "base_dominant"
            elif abs(dzlib_B) <= take_margin and abs(dhL_B) <= take_margin and abs(m_rho - b_rho) <= 0.08:
                regime = "foreign_takeover"
            else:
                regime = "intermediate"

            rows.append(
                {
                    "base_rule": base_rule,
                    "foreign_rule": foreign_rule,
                    "base_class_ref": wolfram_class_label(base_rule),
                    "foreign_class_ref": wolfram_class_label(foreign_rule),
                    "spacing_d": d,
                    "n_foreign_cols": n_cells // d,
                    "foreign_fraction": 1.0 / d,
                    "d2_shift_sym_pair": bool(d == 2),
                    "n_seeds": s_count,
                    "hamming_all": ham_all,
                    "hamming_base_only": ham_base_only,
                    "base_rho_mean": a_rho,
                    "base_hL_norm_mean": a_hL,
                    "base_zlib_ratio_mean": a_zlib,
                    "base_activity_mean": a_act,
                    "foreign_rho_mean": b_rho,
                    "foreign_hL_norm_mean": b_hL,
                    "foreign_zlib_ratio_mean": b_zlib,
                    "foreign_activity_mean": b_act,
                    "mix_rho_mean": m_rho,
                    "mix_h1_mean": m_h1,
                    "mix_hL_norm_mean": m_hL,
                    "mix_entropy_rate_mean": m_rate,
                    "mix_activity_mean": m_act,
                    "mix_zlib_ratio_mean": m_zlib,
                    "delta_hL_vs_A": dhL_A,
                    "delta_hL_vs_B": dhL_B,
                    "delta_zlib_vs_A": dzlib_A,
                    "delta_zlib_vs_B": dzlib_B,
                    "super_additive_zlib": bool(super_add_z),
                    "suppressive_zlib": bool(suppress_z),
                    "regime_tag": regime,
                }
            )
    return rows


def _async_equalized_worker(args: tuple[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Equalized effective-sweep horizon async test for one rule."""
    rule, cfg = args
    seed_root = int(cfg["seed_root"])
    ac = cfg["async_mode2"]
    n_cells = int(ac["lattice_size"])
    horizon_eff = int(ac["eff_sweep_horizon"])
    s_count = int(ac["num_seeds"])
    density = float(ac["init_density"])
    w_t = int(ac["metric_time_window"])
    block_size = int(ac["block_size"])
    alphas = [float(a) for a in ac["alphas"]]
    do_seq = bool(ac["include_fully_async"])

    init_rows = make_init_rows(seed_root, 32, rule, s_count, n_cells, density)
    modes: list[tuple[str, float]] = [(f"alpha_{a:.1f}", a) for a in alphas]
    if do_seq:
        modes.append(("random_seq", 1.0))

    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mode_idx, (mode_name, alpha_val) in enumerate(modes):
        rng = np.random.default_rng(np.random.SeedSequence([seed_root, 320, rule, mode_idx]))
        if mode_name == "random_seq":
            max_sweeps = horizon_eff
            res = evolve_async_sequential(rule, init_rows, max_sweeps, rng, w_t)
        else:
            # Equalize expected updates per cell: max_sweeps * alpha == horizon_eff
            max_sweeps = int(round(horizon_eff / alpha_val))
            res = evolve_async_alpha(rule, init_rows, alpha_val, max_sweeps, rng, w_t)

        m = spatial_block_metrics_batch(res["tail_states"], block_size=block_size)
        conv = res["converged"]
        t_eff = res["conv_eff_sweeps"]
        act = res["final_activity"]

        for s_i in range(s_count):
            trial_rows.append(
                {
                    "rule": rule,
                    "wolfram_ref": wolfram_class_label(rule),
                    "async_mode": mode_name,
                    "alpha": np.nan if mode_name == "random_seq" else alpha_val,
                    "seed_idx": s_i,
                    "converged": bool(conv[s_i]),
                    "conv_sweeps": float(res["conv_sweeps"][s_i]),
                    "conv_eff_sweeps": float(t_eff[s_i]),
                    "final_activity": float(act[s_i]),
                    "rho_inf": float(m["rho"][s_i]),
                    "hL_norm_inf": float(m["hL_norm"][s_i]),
                    "zlib_ratio_inf": float(m["zlib_ratio"][s_i]),
                }
            )

        conv_t_eff = t_eff[conv]
        rmst_eff = restricted_mean_time(t_eff, conv, horizon=float(horizon_eff))
        summary_rows.append(
            {
                "rule": rule,
                "wolfram_ref": wolfram_class_label(rule),
                "async_mode": mode_name,
                "alpha": np.nan if mode_name == "random_seq" else alpha_val,
                "n_seeds": s_count,
                "max_sweeps": max_sweeps,
                "horizon_eff_sweeps": float(horizon_eff),
                "conv_fraction": float(conv.mean()),
                "n_converged": int(conv.sum()),
                "median_conv_eff_all": float(np.median(t_eff)),
                "q25_conv_eff_all": float(np.percentile(t_eff, 25)),
                "q75_conv_eff_all": float(np.percentile(t_eff, 75)),
                "median_conv_eff_converged_only": float(np.median(conv_t_eff)) if conv_t_eff.size > 0 else np.nan,
                "rmst_eff_sweeps": rmst_eff,
                "final_activity_mean": float(act.mean()),
                "rho_inf_mean": float(m["rho"].mean()),
                "hL_norm_inf_mean": float(m["hL_norm"].mean()),
                "zlib_ratio_inf_mean": float(m["zlib_ratio"].mean()),
            }
        )
    return trial_rows, summary_rows


def compute_pure_baselines_n512(cfg: dict[str, Any], rules: list[int]) -> dict[int, dict[str, float]]:
    uc = cfg["uniform"]
    n_cells = int(uc["lattice_size"])
    steps = int(uc["steps"])
    w_t = int(uc["metric_time_window"])
    s_count = int(uc["num_seeds"])
    density = float(uc["init_density"])
    block_size = int(uc["block_size"])
    seed_root = int(cfg["seed_root"])

    out: dict[int, dict[str, float]] = {}
    for r in rules:
        init_rows = make_init_rows(seed_root, 2, r, s_count, n_cells, density)
        _, tail, _ = evolve_sync_pure_window(r, init_rows, steps, n_cells, w_t)
        bm = spatial_block_metrics_batch(tail, block_size=block_size)
        out[r] = {
            "rho_mean": float(bm["rho"].mean()),
            "h1_mean": float(bm["h1"].mean()),
            "hL_norm_mean": float(bm["hL_norm"].mean()),
            "entropy_rate_mean": float(bm["entropy_rate"].mean()),
            "activity_mean": float(bm["activity"].mean()),
            "zlib_ratio_mean": float(bm["zlib_ratio"].mean()),
        }
    return out


def compute_mode2_gate(
    df_base: pd.DataFrame,
    df_single: pd.DataFrame,
    cfg: dict[str, Any],
    out_dir: Path = MODE2_DIR,
) -> pd.DataFrame:
    gc = cfg["gate"]
    pass_thr = float(gc["pass_threshold"])
    heal_thr = float(gc["heal_threshold"])

    # Load Mode 1 robust_rules.parquet-derived stats directly from sync_mode1_summary.parquet (pristine binary!)
    m1_lookup: dict[int, tuple[float, float]] = {}
    m1_path = MODE1_DIR / "sync_mode1_summary.parquet"
    if m1_path.exists():
        m1_df = pd.read_parquet(m1_path)
        m1_sub = m1_df[m1_df["k"].isin([1, 3, 5])]
        for r, grp in m1_sub.groupby("base_rule"):
            nt = grp["n_nontrivial"].sum()
            if nt > 0:
                m1_lookup[int(r)] = (
                    float((grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt),
                    float((grp["heal_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt),
                )

    recs: list[dict[str, Any]] = []
    for r, grp in df_single.groupby("base_rule"):
        nt = int(grp["n_nontrivial"].sum())
        n_all = int(grp["n_seeds"].sum())
        cont_c = float((grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        heal_c = float((grp["heal_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        macro_c = float((grp["macro_preserve_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        spd_c = float((grp["mean_spread_speed_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        hwin_c = float((grp["mean_final_hamming_win_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        hbase_c = float((grp["mean_final_hamming_base_win_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        hcone_c = float((grp["mean_final_hamming_cone_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan
        dhL_c = float((grp["mean_abs_dhL_cond"].fillna(0) * grp["n_nontrivial"]).sum() / nt) if nt > 0 else np.nan

        pass_cont = bool(nt > 0 and cont_c >= pass_thr)
        pass_heal = bool(nt > 0 and heal_c >= heal_thr)
        m1_cont, m1_heal = m1_lookup.get(int(r), (np.nan, np.nan))
        m1_pass = bool(not np.isnan(m1_cont) and m1_cont >= pass_thr)

        if pass_heal:
            status = "pass_exact_heal_and_contained"
        elif pass_cont:
            status = "pass_contained"
        elif m1_pass:
            status = "broke_under_persistent_forcing"
        else:
            status = "fail_both_modes"

        br = df_base[df_base["rule"] == r].iloc[0]
        recs.append(
            {
                "rule": int(r),
                "wolfram_ref": wolfram_class_label(int(r)),
                "rho_mean": float(br["rho_mean"]),
                "hL_norm_mean": float(br["hL_norm_mean"]),
                "zlib_ratio_mean": float(br["zlib_ratio_mean"]),
                "n_all_trials": n_all,
                "n_nontrivial_trials": nt,
                "mode1_contained_cond": m1_cont,
                "mode1_heal_cond": m1_heal,
                "mode2_contained_cond": cont_c,
                "mode2_heal_cond": heal_c,
                "mode2_macro_preserve_cond": macro_c,
                "mode2_spread_speed_cond": spd_c,
                "mode2_hamming_win_cond": hwin_c,
                "mode2_hamming_base_win_cond": hbase_c,
                "mode2_hamming_cone_cond": hcone_c,
                "mode2_abs_dhL_cond": dhL_c,
                "robust_mode1": m1_pass,
                "robust_mode2": pass_cont,
                "robust_mode2_exact_heal": pass_heal,
                "mode2_status": status,
            }
        )

    df_gate = pd.DataFrame(recs).sort_values(
        ["robust_mode2", "mode2_contained_cond", "mode2_heal_cond", "rule"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    df_gate.to_csv(out_dir / "robust_rules_mode2.csv", index=False)
    df_gate.to_parquet(out_dir / "robust_rules_mode2.parquet", index=False)
    print(
        f"[Mode2 Gate] robust_mode2={int(df_gate['robust_mode2'].sum())}/{len(df_gate)} | "
        f"exact_heal={int(df_gate['robust_mode2_exact_heal'].sum())}/{len(df_gate)} | "
        f"broke_vs_mode1={(df_gate['mode2_status'] == 'broke_under_persistent_forcing').sum()}"
    )
    return df_gate


def run_mode2(
    cfg: dict[str, Any] = MODE2_CFG,
    rules: list[int] | None = None,
    workers: int | None = None,
    out_dir: Path = MODE2_DIR,
    skip_async: bool = False,
    skip_single: bool = False,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rs = MINIMAL_RULES if rules is None else rules
    n_workers = workers or max(1, min(len(rs), (os.cpu_count() or 4) - 2))
    t0_all = time.perf_counter()

    # 1. Single persistent column (m = 1, N = 1024)
    if skip_single and (out_dir / "baselines_mode2_n1024.parquet").exists() and (out_dir / "mode2_single_col_summary.parquet").exists():
        print("[Mode2 Single] Reusing existing N=1024 single-column results...")
        df_base = pd.read_parquet(out_dir / "baselines_mode2_n1024.parquet")
        df_single = pd.read_parquet(out_dir / "mode2_single_col_summary.parquet")
    else:
        print(f"[Mode2 Single] {len(rs)} base rules x {len(rs)-1} foreign rules on N={cfg['single_col']['lattice_size']}, T={cfg['single_col']['steps']}, workers={n_workers}")
        t0 = time.perf_counter()
        base_rows: list[dict[str, Any]] = []
        single_rows: list[dict[str, Any]] = []
        tasks_s = [(a, rs, cfg) for a in rs]
        if n_workers == 1 or len(tasks_s) == 1:
            for i, tk in enumerate(tasks_s, 1):
                b, rows = _mode2_single_worker(tk)
                base_rows.append(b)
                single_rows.extend(rows)
                if i % 10 == 0 or i == len(tasks_s):
                    print(f"  [Single] {i}/{len(tasks_s)} ({time.perf_counter() - t0:.1f}s)")
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                for i, (b, rows) in enumerate(pool.map(_mode2_single_worker, tasks_s), 1):
                    base_rows.append(b)
                    single_rows.extend(rows)
                    if i % 11 == 0 or i == len(tasks_s):
                        print(f"  [Single] {i}/{len(tasks_s)} ({time.perf_counter() - t0:.1f}s)")

        df_base = pd.DataFrame(base_rows).sort_values("rule").reset_index(drop=True)
        df_single = pd.DataFrame(single_rows).sort_values(["base_rule", "foreign_rule"]).reset_index(drop=True)
        df_base.to_parquet(out_dir / "baselines_mode2_n1024.parquet", index=False)
        df_single.to_parquet(out_dir / "mode2_single_col_summary.parquet", index=False)
        print(f"[Mode2 Single] Done in {time.perf_counter() - t0:.1f}s | rows={len(df_single)}")

    # Gate (Mode 1 vs Mode 2 comparison)
    df_gate = compute_mode2_gate(df_base, df_single, cfg, out_dir=out_dir)

    # 2. Uniformly spaced persistent columns (d in {64, 32, 16, 8, 4, 2}, constant N = 1024)
    print(f"[Mode2 Uniform] Pure N={cfg['uniform']['lattice_size']} baselines...")
    t0 = time.perf_counter()
    pure_uni = compute_pure_baselines_n512(cfg, rs)
    df_bu = pd.DataFrame([{"rule": r, "wolfram_ref": wolfram_class_label(r), **v} for r, v in sorted(pure_uni.items())])
    df_bu.to_parquet(out_dir / "baselines_mode2_uniform_n1024.parquet", index=False)

    print(f"[Mode2 Uniform] Running spacings={cfg['uniform']['spacings']} across {n_workers} workers...")
    uniform_rows: list[dict[str, Any]] = []
    tasks_u = [(a, rs, cfg, pure_uni) for a in rs]
    if n_workers == 1 or len(tasks_u) == 1:
        for i, tk in enumerate(tasks_u, 1):
            uniform_rows.extend(_mode2_uniform_worker(tk))
            if i % 10 == 0 or i == len(tasks_u):
                print(f"  [Uniform] {i}/{len(tasks_u)} ({time.perf_counter() - t0:.1f}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for i, rows in enumerate(pool.map(_mode2_uniform_worker, tasks_u), 1):
                uniform_rows.extend(rows)
                if i % 11 == 0 or i == len(tasks_u):
                    print(f"  [Uniform] {i}/{len(tasks_u)} ({time.perf_counter() - t0:.1f}s)")

    df_uniform = pd.DataFrame(uniform_rows).sort_values(["base_rule", "foreign_rule", "spacing_d"]).reset_index(drop=True)
    df_uniform.to_parquet(out_dir / "mode2_uniform_summary.parquet", index=False)
    print(f"[Mode2 Uniform] Done in {time.perf_counter() - t0:.1f}s | rows={len(df_uniform)}")

    # 3. Equalized-horizon async convergence for Mode-2 robust base rules
    robust_m2 = df_gate.loc[df_gate["robust_mode2"], "rule"].tolist()
    if not skip_async and robust_m2:
        t0 = time.perf_counter()
        nw_a = min(n_workers, len(robust_m2))
        print(f"[Mode2 Async] Running equalized-horizon ({cfg['async_mode2']['eff_sweep_horizon']} eff. sweeps) for {len(robust_m2)} rules across {nw_a} workers...")
        at_rows: list[dict[str, Any]] = []
        as_rows: list[dict[str, Any]] = []
        tasks_a = [(int(r), cfg) for r in robust_m2]
        if nw_a == 1 or len(tasks_a) == 1:
            for tk in tasks_a:
                tr, sr = _async_equalized_worker(tk)
                at_rows.extend(tr)
                as_rows.extend(sr)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=nw_a) as pool:
                for tr, sr in pool.map(_async_equalized_worker, tasks_a):
                    at_rows.extend(tr)
                    as_rows.extend(sr)
        pd.DataFrame(at_rows).sort_values(["rule", "async_mode", "seed_idx"]).to_parquet(out_dir / "async_mode2_trials.parquet", index=False)
        pd.DataFrame(as_rows).sort_values(["rule", "async_mode"]).to_parquet(out_dir / "async_mode2_summary.parquet", index=False)
        print(f"[Mode2 Async] Done in {time.perf_counter() - t0:.1f}s | summary={len(as_rows)}")

    manifest = {
        "experiment_name": "ECA_Mode2_Persistent_and_Uniform_Mixing",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "total_runtime_seconds": round(time.perf_counter() - t0_all, 2),
        "rules_tested": len(rs),
        "directed_pair_count": len(rs) * (len(rs) - 1),
        "robust_mode2_count": len(robust_m2),
        "robust_mode2_rules": robust_m2,
        "symmetry_note": (
            "Both base and foreign rules are drawn from the 88 minimal representative ECAs. "
            "At spacing d=2 (alternating B A B A...), (base=A, foreign=B) and (base=B, foreign=A) "
            "are shift-equivalent (flagged via d2_shift_sym_pair=True)."
        ),
        "config": cfg,
    }
    with open(out_dir / "mode2_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Mode2] ALL COMPLETE in {manifest['total_runtime_seconds']}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mode 2 persistent & uniform multi-column ECA sweep")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-async", action="store_true")
    parser.add_argument("--skip-single", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        smoke_rules = [0, 4, 30, 54, 108, 110, 184, 232]
        import copy
        scfg = copy.deepcopy(MODE2_CFG)
        scfg["single_col"]["num_seeds"] = 4
        scfg["uniform"]["num_seeds"] = 4
        scfg["async_mode2"]["num_seeds"] = 4
        scfg["async_mode2"]["eff_sweep_horizon"] = 300
        run_mode2(cfg=scfg, rules=smoke_rules, workers=1, out_dir=MODE2_DIR / "smoke", skip_async=args.skip_async)
        return

    run_mode2(cfg=MODE2_CFG, rules=MINIMAL_RULES, workers=args.workers, out_dir=MODE2_DIR, skip_async=args.skip_async, skip_single=args.skip_single)


if __name__ == "__main__":
    main()
