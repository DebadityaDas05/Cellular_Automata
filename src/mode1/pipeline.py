"""Automated research pipeline: Stage 0 (manifest) -> Stage 1 & 2 (sync baselines & Mode 1 sweep) -> Gate -> Stage 3 (async convergence)."""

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
import yaml

from ..shared.metrics import (
    diff_span_stats,
    restricted_mean_time,
    spatial_block_metrics_batch,
)
from ..shared.rules import MINIMAL_RULES, rule_lut, wolfram_class_label
from ..shared.simulator import (
    center_slice,
    evolve_async_alpha,
    evolve_async_sequential,
    evolve_sync_pure_window,
    step_sync_batch,
)


ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT_DIR / "results" / "mode1"


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg_path = path or (ROOT_DIR / "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_light_cone(cfg: dict[str, Any]) -> dict[str, Any]:
    s = cfg["sync"]
    t_steps = int(s["steps"])
    n_cells = int(s["lattice_size"])
    w_obs = int(s["obs_window"])
    k_max = max(int(k) for k in s["k_sweep"])

    min_n_obs = w_obs + 2 * t_steps
    min_n_full_cone = k_max + 4 * t_steps
    if n_cells < min_n_obs:
        raise ValueError(
            f"Light-cone violation for obs_window: N={n_cells} < W_obs + 2*T = {min_n_obs}"
        )
    if n_cells < min_n_full_cone:
        raise ValueError(
            f"Light-cone violation for full defect cone: N={n_cells} < k_max + 4*T = {min_n_full_cone}"
        )
    return {
        "N": n_cells,
        "T": t_steps,
        "W_obs": w_obs,
        "k_max": k_max,
        "min_N_obs_exact": min_n_obs,
        "min_N_full_cone_exact": min_n_full_cone,
        "max_cone_width": k_max + 2 * t_steps,
        "infinite_lattice_exact": True,
    }


def make_init_rows(seed_root: int, stage_id: int, rule_id: int, num_seeds: int, n_cells: int, density: float) -> np.ndarray:
    """Deterministic initial random rows per (stage, rule) so all foreign rules share identical baselines."""
    ss = np.random.SeedSequence([seed_root, stage_id, rule_id])
    rng = np.random.default_rng(ss)
    return (rng.random((num_seeds, n_cells)) < density).astype(np.uint8)


def _sync_worker_for_base_rule(args: tuple[int, list[int], dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Evaluate pure sync baseline + all Mode 1 (base=A, foreign=B, k) trials for one base rule A.
    Uses exact active-pair tracking: once a perturbed trajectory merges identically with pure A,
    it stays merged forever under deterministic Mode 1 and is safely skipped.
    """
    base_rule, foreign_rules, cfg = args
    seed_root = int(cfg["seed_root"])
    sc = cfg["sync"]
    gc = cfg["robustness_gate"]

    k_sweep = [int(k) for k in sc["k_sweep"]]
    k_count = len(k_sweep)
    steps = int(sc["steps"])
    n_cells = int(sc["lattice_size"])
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
    lut_a = rule_lut(base_rule)

    init_rows = make_init_rows(seed_root, 1, base_rule, s_count, n_cells, density)

    # Pure baseline trajectory (save full row1 and tail window for baseline metrics)
    row1_a, obs_tail_a, final_a = evolve_sync_pure_window(base_rule, init_rows, steps, w_obs, w_t)
    base_m = spatial_block_metrics_batch(obs_tail_a, block_size=block_size)

    baseline_rec: dict[str, Any] = {
        "rule": base_rule,
        "wolfram_ref": wolfram_class_label(base_rule),
        "n_seeds": s_count,
        "rho_mean": float(base_m["rho"].mean()),
        "rho_std": float(base_m["rho"].std(ddof=0)),
        "h1_mean": float(base_m["h1"].mean()),
        "h1_std": float(base_m["h1"].std(ddof=0)),
        "hL_norm_mean": float(base_m["hL_norm"].mean()),
        "hL_norm_std": float(base_m["hL_norm"].std(ddof=0)),
        "entropy_rate_mean": float(base_m["entropy_rate"].mean()),
        "entropy_rate_std": float(base_m["entropy_rate"].std(ddof=0)),
        "activity_mean": float(base_m["activity"].mean()),
        "activity_std": float(base_m["activity"].std(ddof=0)),
        "zlib_ratio_mean": float(base_m["zlib_ratio"].mean()),
        "zlib_ratio_std": float(base_m["zlib_ratio"].std(ddof=0)),
    }

    # Precompute pure A states at every step t = 1..steps ONLY when needed:
    # We keep row1_a and step pure A in lockstep per foreign rule, OR even better:
    # store pure_states[t] for all t=1..steps -> 250 * 20 * 1024 bytes = 5.1 MB! Super tiny & zero redundant work!
    pure_states = np.empty((steps, s_count, n_cells), dtype=np.uint8)
    pure_states[0] = row1_a
    for t in range(1, steps):
        pure_states[t] = step_sync_batch(pure_states[t - 1], lut_a)

    inj_slices = [center_slice(n_cells, k) for k in k_sweep]
    t_start_save = steps - w_t + 1  # 1-indexed step
    denom_speed = float(max(1, 2 * (steps - 1)))

    # Precompute foreign rule LUTs
    summary_rows: list[dict[str, Any]] = []

    for foreign_rule in foreign_rules:
        if foreign_rule == base_rule:
            continue
        lut_b = rule_lut(foreign_rule)
        foreign_row1 = step_sync_batch(init_rows, lut_b)

        # Build initial perturbed batch for all (k, seed) together: shape (K, S, N)
        total_tr = k_count * s_count
        state_batch = np.broadcast_to(row1_a[None, :, :], (k_count, s_count, n_cells)).copy()
        k_arr = np.repeat(np.array(k_sweep, dtype=np.int32), s_count)
        seed_idx_arr = np.tile(np.arange(s_count, dtype=np.int32), k_count)

        for ki, sl in enumerate(inj_slices):
            state_batch[ki, :, sl] = foreign_row1[:, sl]

        state_flat = state_batch.reshape(total_tr, n_cells)
        pure_row1_flat = pure_states[0][seed_idx_arr]
        diff1 = (state_flat != pure_row1_flat)
        w1, c1 = diff_span_stats(diff1)

        init_flips = c1.astype(np.int32)
        nontrivial = init_flips > 0

        final_width = np.zeros(total_tr, dtype=np.int32)
        max_width = w1.copy()
        final_ham_count = np.zeros(total_tr, dtype=np.int32)
        final_ham_win_count = np.zeros(total_tr, dtype=np.int32)

        # Track tail states ONLY for trajectories still active entering the tail window
        active = np.nonzero(nontrivial)[0]
        obs_tails_active: np.ndarray | None = None
        active_tail_map: dict[int, int] = {}

        # Copy pure/mixed deltas step by step for active trajectories only
        for t in range(2, steps + 1):
            if active.size == 0:
                break

            sub_next = step_sync_batch(state_flat[active], lut_a)
            pure_next = pure_states[t - 1][seed_idx_arr[active]]
            diff = sub_next != pure_next
            wt, ct = diff_span_stats(diff)

            max_width[active] = np.maximum(max_width[active], wt)
            state_flat[active] = sub_next

            if t == t_start_save:
                # Allocate tail buffer only for trajectories that survived to the tail window
                still_alive = ct > 0
                if still_alive.any():
                    alive_global = active[still_alive]
                    obs_tails_active = np.empty((alive_global.size, w_t, w_obs), dtype=np.uint8)
                    for pos, g_idx in enumerate(alive_global.tolist()):
                        active_tail_map[g_idx] = pos
                    obs_tails_active[:, 0, :] = sub_next[still_alive][:, obs_sl]
            elif t > t_start_save and obs_tails_active is not None:
                save_slot = t - t_start_save
                for local_i, g_idx in enumerate(active.tolist()):
                    pos = active_tail_map.get(g_idx)
                    if pos is not None:
                        obs_tails_active[pos, save_slot, :] = sub_next[local_i, obs_sl]

            # Record final values before dropping healed trajectories
            if t == steps:
                final_width[active] = wt
                final_ham_count[active] = ct
                final_ham_win_count[active] = diff[:, obs_sl].sum(axis=1, dtype=np.int32)
            else:
                # Drop completely healed trajectories (deterministic Mode 1 stays healed forever)
                still_alive = ct > 0
                if not still_alive.all():
                    # If healed during tail window, fill remaining tail slots with exact pure A states
                    if t >= t_start_save and obs_tails_active is not None:
                        healed_global = active[~still_alive]
                        save_slot = t - t_start_save
                        if save_slot < w_t:
                            for g_idx in healed_global.tolist():
                                pos = active_tail_map.get(g_idx)
                                if pos is not None:
                                    s_i = seed_idx_arr[g_idx]
                                    obs_tails_active[pos, save_slot:, :] = pure_states[
                                        t - 1 : steps, s_i, obs_sl
                                    ]
                    active = active[still_alive]

        # Compute macroscopic differences (0 for any trajectory that healed before t_start_save)
        abs_dhL = np.zeros(total_tr, dtype=np.float32)
        abs_dh1 = np.zeros(total_tr, dtype=np.float32)
        abs_drho = np.zeros(total_tr, dtype=np.float32)
        abs_dact = np.zeros(total_tr, dtype=np.float32)
        abs_dzlib = np.zeros(total_tr, dtype=np.float32)
        abs_drate = np.zeros(total_tr, dtype=np.float32)

        if obs_tails_active is not None and len(active_tail_map) > 0:
            mix_m = spatial_block_metrics_batch(obs_tails_active, block_size=block_size)
            for g_idx, pos in active_tail_map.items():
                s_i = seed_idx_arr[g_idx]
                abs_dhL[g_idx] = abs(float(mix_m["hL_norm"][pos] - base_m["hL_norm"][s_i]))
                abs_dh1[g_idx] = abs(float(mix_m["h1"][pos] - base_m["h1"][s_i]))
                abs_drho[g_idx] = abs(float(mix_m["rho"][pos] - base_m["rho"][s_i]))
                abs_dact[g_idx] = abs(float(mix_m["activity"][pos] - base_m["activity"][s_i]))
                abs_dzlib[g_idx] = abs(float(mix_m["zlib_ratio"][pos] - base_m["zlib_ratio"][s_i]))
                abs_drate[g_idx] = abs(float(mix_m["entropy_rate"][pos] - base_m["entropy_rate"][s_i]))

        # Per-trial flags
        speed = np.maximum(0.0, (final_width - k_arr) / denom_speed)
        healed = final_width == 0
        contained = (final_width <= (k_arr + width_margin)) | (speed <= speed_tol)
        macro_pres = (abs_dhL <= dh_tol) & (abs_drho <= drho_tol)

        # Aggregate per k value
        for ki, k_val in enumerate(k_sweep):
            sl = slice(ki * s_count, (ki + 1) * s_count)
            nt = nontrivial[sl]
            n_nt = int(nt.sum())
            cone_denom = float(k_val + 2 * steps)

            ham_win = final_ham_win_count[sl] / float(w_obs)
            ham_cone = final_ham_count[sl] / cone_denom

            if n_nt > 0:
                heal_cond = float(healed[sl][nt].mean())
                cont_cond = float(contained[sl][nt].mean())
                macro_cond = float(macro_pres[sl][nt].mean())
                speed_cond = float(speed[sl][nt].mean())
                fw_cond = float(final_width[sl][nt].mean())
                mw_cond = float(max_width[sl][nt].mean())
                hw_cond = float(ham_win[nt].mean())
                hc_cond = float(ham_cone[nt].mean())
                dhL_cond = float(abs_dhL[sl][nt].mean())
                drho_cond = float(abs_drho[sl][nt].mean())
                dzlib_cond = float(abs_dzlib[sl][nt].mean())
            else:
                heal_cond = np.nan
                cont_cond = np.nan
                macro_cond = np.nan
                speed_cond = np.nan
                fw_cond = np.nan
                mw_cond = np.nan
                hw_cond = np.nan
                hc_cond = np.nan
                dhL_cond = np.nan
                drho_cond = np.nan
                dzlib_cond = np.nan

            summary_rows.append(
                {
                    "base_rule": base_rule,
                    "foreign_rule": foreign_rule,
                    "base_class_ref": wolfram_class_label(base_rule),
                    "foreign_class_ref": wolfram_class_label(foreign_rule),
                    "k": k_val,
                    "n_seeds": s_count,
                    "n_nontrivial": n_nt,
                    "mean_init_flips": float(init_flips[sl].mean()),
                    "heal_rate_all": float(healed[sl].mean()),
                    "contained_rate_all": float(contained[sl].mean()),
                    "macro_preserve_rate_all": float(macro_pres[sl].mean()),
                    "heal_rate_cond": heal_cond,
                    "contained_rate_cond": cont_cond,
                    "macro_preserve_rate_cond": macro_cond,
                    "mean_final_hamming_win_all": float(ham_win.mean()),
                    "mean_final_hamming_cone_all": float(ham_cone.mean()),
                    "mean_final_hamming_win_cond": hw_cond,
                    "mean_final_hamming_cone_cond": hc_cond,
                    "mean_final_width_all": float(final_width[sl].mean()),
                    "mean_final_width_cond": fw_cond,
                    "mean_max_width_cond": mw_cond,
                    "mean_spread_speed_all": float(speed[sl].mean()),
                    "mean_spread_speed_cond": speed_cond,
                    "mean_abs_dhL_all": float(abs_dhL[sl].mean()),
                    "mean_abs_dhL_cond": dhL_cond,
                    "mean_abs_dh1_all": float(abs_dh1[sl].mean()),
                    "mean_abs_drho_all": float(abs_drho[sl].mean()),
                    "mean_abs_drho_cond": drho_cond,
                    "mean_abs_drate_all": float(abs_drate[sl].mean()),
                    "mean_abs_dact_all": float(abs_dact[sl].mean()),
                    "mean_abs_dzlib_all": float(abs_dzlib[sl].mean()),
                    "mean_abs_dzlib_cond": dzlib_cond,
                }
            )

    return baseline_rec, summary_rows


def run_sync_stage(
    cfg: dict[str, Any],
    base_rules: list[int] | None = None,
    foreign_rules: list[int] | None = None,
    workers: int | None = None,
    out_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bs = MINIMAL_RULES if base_rules is None else base_rules
    fs = MINIMAL_RULES if foreign_rules is None else foreign_rules
    n_workers = workers or max(1, min(len(bs), (os.cpu_count() or 4) - 2))

    t0 = time.perf_counter()
    baseline_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []

    tasks = [(a, fs, cfg) for a in bs]
    if n_workers == 1 or len(tasks) == 1:
        for idx, task in enumerate(tasks, 1):
            b_rec, p_rows = _sync_worker_for_base_rule(task)
            baseline_rows.append(b_rec)
            pair_rows.extend(p_rows)
            if idx % 10 == 0 or idx == len(tasks):
                print(f"[Sync] {idx}/{len(tasks)} base rules complete ({time.perf_counter() - t0:.1f}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for idx, (b_rec, p_rows) in enumerate(pool.map(_sync_worker_for_base_rule, tasks), 1):
                baseline_rows.append(b_rec)
                pair_rows.extend(p_rows)
                if idx % 11 == 0 or idx == len(tasks):
                    print(f"[Sync] {idx}/{len(tasks)} base rules complete ({time.perf_counter() - t0:.1f}s)")

    df_base = pd.DataFrame(baseline_rows).sort_values("rule").reset_index(drop=True)
    df_pairs = pd.DataFrame(pair_rows).sort_values(["base_rule", "foreign_rule", "k"]).reset_index(drop=True)

    df_base.to_parquet(out_dir / "baselines_sync.parquet", index=False)
    df_pairs.to_parquet(out_dir / "sync_mode1_summary.parquet", index=False)
    print(f"[Sync] Done in {time.perf_counter() - t0:.1f}s | baselines={len(df_base)} | summary_rows={len(df_pairs)}")
    return df_base, df_pairs


def compute_robustness_gate(
    df_base: pd.DataFrame,
    df_pairs: pd.DataFrame,
    cfg: dict[str, Any],
    out_dir: Path = RESULTS_DIR,
) -> pd.DataFrame:
    gc = cfg["robustness_gate"]
    gate_ks = [int(k) for k in gc["gate_k_values"]]
    pass_thr = float(gc["pass_threshold"])
    heal_thr = float(gc["heal_threshold"])
    macro_thr = float(gc["macro_threshold"])
    min_nt = int(gc["min_nontrivial_trials"])

    sub = df_pairs[df_pairs["k"].isin(gate_ks)].copy()
    records: list[dict[str, Any]] = []

    for rule, grp in sub.groupby("base_rule"):
        n_nt_total = int(grp["n_nontrivial"].sum())
        n_all_total = int(grp["n_seeds"].sum())

        if n_nt_total > 0:
            heal_cond = float((grp["heal_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            cont_cond = float((grp["contained_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            macro_cond = float((grp["macro_preserve_rate_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            speed_cond = float((grp["mean_spread_speed_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            ham_win_cond = float((grp["mean_final_hamming_win_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            ham_cone_cond = float((grp["mean_final_hamming_cone_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            dhL_cond = float((grp["mean_abs_dhL_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            drho_cond = float((grp["mean_abs_drho_cond"].fillna(0) * grp["n_nontrivial"]).sum() / n_nt_total)
            # Worst-case k slice inside gate_ks (stricter audit column)
            per_k_cont = []
            for kv, kg in grp.groupby("k"):
                nt_k = int(kg["n_nontrivial"].sum())
                if nt_k > 0:
                    per_k_cont.append(float((kg["contained_rate_cond"].fillna(0) * kg["n_nontrivial"]).sum() / nt_k))
            min_k_cont = min(per_k_cont) if per_k_cont else np.nan
        else:
            heal_cond = cont_cond = macro_cond = speed_cond = ham_win_cond = ham_cone_cond = np.nan
            dhL_cond = drho_cond = min_k_cont = np.nan

        heal_all = float((grp["heal_rate_all"] * grp["n_seeds"]).sum() / n_all_total)
        cont_all = float((grp["contained_rate_all"] * grp["n_seeds"]).sum() / n_all_total)
        macro_all = float((grp["macro_preserve_rate_all"] * grp["n_seeds"]).sum() / n_all_total)

        # Fraction of foreign rules for which contained_rate_cond >= pass_thr (per-partner audit)
        foreign_pass = 0
        foreign_eval = 0
        for _, fg in grp.groupby("foreign_rule"):
            nt_f = int(fg["n_nontrivial"].sum())
            if nt_f > 0:
                foreign_eval += 1
                c_f = float((fg["contained_rate_cond"].fillna(0) * fg["n_nontrivial"]).sum() / nt_f)
                if c_f >= pass_thr:
                    foreign_pass += 1

        enough_nt = n_nt_total >= min_nt
        pass_contained = bool(enough_nt and (cont_cond >= pass_thr))
        pass_heal = bool(enough_nt and (heal_cond >= heal_thr))
        pass_macro_only = bool(enough_nt and (macro_cond >= macro_thr) and not pass_contained)

        if not enough_nt:
            reason = f"insufficient_nontrivial_trials ({n_nt_total} < {min_nt})"
        elif pass_heal:
            reason = "pass_exact_heal_and_contained"
        elif pass_contained:
            reason = "pass_contained"
        elif pass_macro_only:
            reason = "fail_spreads_ballistically_but_macro_invariant"
        else:
            reason = f"fail_contained_rate ({cont_cond:.3f} < {pass_thr})"

        base_row = df_base[df_base["rule"] == rule].iloc[0]
        records.append(
            {
                "rule": int(rule),
                "wolfram_ref": wolfram_class_label(int(rule)),
                "rho_mean": float(base_row["rho_mean"]),
                "hL_norm_mean": float(base_row["hL_norm_mean"]),
                "entropy_rate_mean": float(base_row["entropy_rate_mean"]),
                "activity_mean": float(base_row["activity_mean"]),
                "zlib_ratio_mean": float(base_row["zlib_ratio_mean"]),
                "gate_k_values": ",".join(str(k) for k in gate_ks),
                "n_all_trials": n_all_total,
                "n_nontrivial_trials": n_nt_total,
                "heal_rate_cond": heal_cond,
                "contained_rate_cond": cont_cond,
                "min_k_contained_rate_cond": min_k_cont,
                "macro_preserve_rate_cond": macro_cond,
                "heal_rate_all": heal_all,
                "contained_rate_all": cont_all,
                "macro_preserve_rate_all": macro_all,
                "foreign_rules_evaluated": foreign_eval,
                "foreign_rules_contained": foreign_pass,
                "mean_spread_speed_cond": speed_cond,
                "mean_final_hamming_win_cond": ham_win_cond,
                "mean_final_hamming_cone_cond": ham_cone_cond,
                "mean_abs_dhL_cond": dhL_cond,
                "mean_abs_drho_cond": drho_cond,
                "robust_contained": pass_contained,
                "robust_exact_heal": pass_heal,
                "macro_only_invariant": pass_macro_only,
                "gate_status": reason,
            }
        )

    df_gate = pd.DataFrame(records).sort_values(
        ["robust_contained", "contained_rate_cond", "heal_rate_cond", "rule"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    df_gate.to_csv(out_dir / "robust_rules.csv", index=False)

    n_cont = int(df_gate["robust_contained"].sum())
    n_heal = int(df_gate["robust_exact_heal"].sum())
    n_macro_only = int(df_gate["macro_only_invariant"].sum())
    print(
        f"[Gate] robust_contained={n_cont}/{len(df_gate)} | robust_exact_heal={n_heal}/{len(df_gate)} | "
        f"macro_only_invariant={n_macro_only}/{len(df_gate)}"
    )
    return df_gate


def _async_worker_for_rule(args: tuple[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rule, cfg = args
    seed_root = int(cfg["seed_root"])
    ac = cfg["async"]
    n_cells = int(ac["lattice_size"])
    max_sweeps = int(ac["max_sweeps"])
    s_count = int(ac["num_seeds"])
    density = float(ac["init_density"])
    w_t = int(ac["metric_time_window"])
    block_size = int(ac["block_size"])
    alphas = [float(a) for a in ac["alphas"]]
    do_seq = bool(ac["include_fully_async"])

    init_rows = make_init_rows(seed_root, 3, rule, s_count, n_cells, density)

    modes: list[tuple[str, float]] = [(f"alpha_{a:.1f}", a) for a in alphas]
    if do_seq:
        modes.append(("random_seq", 1.0))

    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for mode_idx, (mode_name, alpha_val) in enumerate(modes):
        rng = np.random.default_rng(np.random.SeedSequence([seed_root, 30, rule, mode_idx]))
        if mode_name == "random_seq":
            res = evolve_async_sequential(rule, init_rows, max_sweeps, rng, w_t)
        else:
            res = evolve_async_alpha(rule, init_rows, alpha_val, max_sweeps, rng, w_t)

        m = spatial_block_metrics_batch(res["tail_states"], block_size=block_size)
        conv = res["converged"]
        t_raw = res["conv_sweeps"]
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
                    "conv_sweeps": float(t_raw[s_i]),
                    "conv_eff_sweeps": float(t_eff[s_i]),
                    "final_activity": float(act[s_i]),
                    "rho_inf": float(m["rho"][s_i]),
                    "h1_inf": float(m["h1"][s_i]),
                    "hL_norm_inf": float(m["hL_norm"][s_i]),
                    "entropy_rate_inf": float(m["entropy_rate"][s_i]),
                    "zlib_ratio_inf": float(m["zlib_ratio"][s_i]),
                }
            )

        conv_t_eff = t_eff[conv]
        horizon_eff = max_sweeps if mode_name == "random_seq" else max_sweeps * alpha_val
        rmst_eff = restricted_mean_time(t_eff, conv, horizon=horizon_eff)

        summary_rows.append(
            {
                "rule": rule,
                "wolfram_ref": wolfram_class_label(rule),
                "async_mode": mode_name,
                "alpha": np.nan if mode_name == "random_seq" else alpha_val,
                "n_seeds": s_count,
                "max_sweeps": max_sweeps,
                "horizon_eff_sweeps": horizon_eff,
                "conv_fraction": float(conv.mean()),
                "n_converged": int(conv.sum()),
                "median_conv_eff_all": float(np.median(t_eff)),
                "q25_conv_eff_all": float(np.percentile(t_eff, 25)),
                "q75_conv_eff_all": float(np.percentile(t_eff, 75)),
                "median_conv_eff_converged_only": float(np.median(conv_t_eff)) if conv_t_eff.size > 0 else np.nan,
                "rmst_eff_sweeps": rmst_eff,
                "final_activity_mean": float(act.mean()),
                "final_activity_std": float(act.std(ddof=0)),
                "rho_inf_mean": float(m["rho"].mean()),
                "hL_norm_inf_mean": float(m["hL_norm"].mean()),
                "entropy_rate_inf_mean": float(m["entropy_rate"].mean()),
                "zlib_ratio_inf_mean": float(m["zlib_ratio"].mean()),
            }
        )

    return trial_rows, summary_rows


def run_async_stage(
    cfg: dict[str, Any],
    robust_rules: list[int],
    workers: int | None = None,
    out_dir: Path = RESULTS_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not robust_rules:
        print("[Async] No rules passed the robustness gate. Skipping async stage.")
        return pd.DataFrame(), pd.DataFrame()

    n_workers = workers or max(1, min(len(robust_rules), (os.cpu_count() or 4) - 2))
    t0 = time.perf_counter()
    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    tasks = [(int(r), cfg) for r in robust_rules]

    print(f"[Async] Running {len(robust_rules)} robust rules across {n_workers} workers...")
    if n_workers == 1 or len(tasks) == 1:
        for idx, task in enumerate(tasks, 1):
            tr, sr = _async_worker_for_rule(task)
            trial_rows.extend(tr)
            summary_rows.extend(sr)
            if idx % 5 == 0 or idx == len(tasks):
                print(f"[Async] {idx}/{len(tasks)} rules complete ({time.perf_counter() - t0:.1f}s)")
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            for idx, (tr, sr) in enumerate(pool.map(_async_worker_for_rule, tasks), 1):
                trial_rows.extend(tr)
                summary_rows.extend(sr)
                if idx % 10 == 0 or idx == len(tasks):
                    print(f"[Async] {idx}/{len(tasks)} rules complete ({time.perf_counter() - t0:.1f}s)")

    df_trials = pd.DataFrame(trial_rows).sort_values(["rule", "async_mode", "seed_idx"]).reset_index(drop=True)
    df_summary = pd.DataFrame(summary_rows).sort_values(["rule", "async_mode"]).reset_index(drop=True)
    df_trials.to_parquet(out_dir / "async_robust_trials.parquet", index=False)
    df_summary.to_parquet(out_dir / "async_robust_summary.parquet", index=False)
    print(f"[Async] Done in {time.perf_counter() - t0:.1f}s | trials={len(df_trials)} | summary={len(df_summary)}")
    return df_trials, df_summary


def write_manifest(cfg: dict[str, Any], cone_info: dict[str, Any], extra: dict[str, Any], out_dir: Path = RESULTS_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment_name": cfg["experiment_name"],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "light_cone_verification": cone_info,
        "minimal_rules_count": len(MINIMAL_RULES),
        "minimal_rules": MINIMAL_RULES,
        "directed_pair_count": len(MINIMAL_RULES) * (len(MINIMAL_RULES) - 1),
        "symmetry_note": (
            "Both base and foreign rules are drawn from the 88 Wolfram minimal representative ECAs "
            "(directed pairs: 88 x 87 = 7,656). Joint pair-level reflection/complement orbits are larger "
            "and explicitly outside this canonical minimal-representative scope."
        ),
        "config": cfg,
        **extra,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated ECA Mode 1 robustness & async convergence pipeline")
    parser.add_argument("--config", type=Path, default=ROOT_DIR / "config.yaml")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Fast correctness check on a small subset of rules")
    parser.add_argument("--sync", action="store_true", help="Run Stage 1 & 2 (sync baselines + Mode 1 sweep)")
    parser.add_argument("--gate", action="store_true", help="Run automated Robustness Gate on existing sync results")
    parser.add_argument("--async-stage", action="store_true", help="Run Stage 3 (async convergence for robust rules)")
    parser.add_argument("--all", action="store_true", help="Run full pipeline (sync -> gate -> async)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cone_info = validate_light_cone(cfg)
    print(f"[Config] Light-cone verified: N={cone_info['N']}, T={cone_info['T']}, max_cone={cone_info['max_cone_width']}, exact_infinite={cone_info['infinite_lattice_exact']}")

    if args.smoke:
        smoke_rules = [0, 4, 30, 54, 90, 108, 110, 184, 232]
        smoke_cfg = json.loads(json.dumps(cfg))
        smoke_cfg["sync"]["num_seeds"] = 4
        smoke_cfg["async"]["num_seeds"] = 4
        smoke_cfg["async"]["max_sweeps"] = 300
        smoke_out = args.out_dir / "smoke"
        df_base, df_pairs = run_sync_stage(smoke_cfg, base_rules=smoke_rules, foreign_rules=smoke_rules, workers=1, out_dir=smoke_out)
        df_gate = compute_robustness_gate(df_base, df_pairs, smoke_cfg, out_dir=smoke_out)
        robust = df_gate.loc[df_gate["robust_contained"], "rule"].tolist()
        run_async_stage(smoke_cfg, robust_rules=robust, workers=1, out_dir=smoke_out)
        write_manifest(smoke_cfg, cone_info, {"mode": "smoke", "robust_rules": robust}, out_dir=smoke_out)
        print(df_gate[["rule", "wolfram_ref", "heal_rate_cond", "contained_rate_cond", "macro_preserve_rate_cond", "gate_status"]].to_string(index=False))
        return

    run_all = args.all or (not args.sync and not args.gate and not args.async_stage)
    t_start = time.perf_counter()
    extra: dict[str, Any] = {}

    if run_all or args.sync:
        df_base, df_pairs = run_sync_stage(cfg, workers=args.workers, out_dir=args.out_dir)
    else:
        df_base = pd.read_parquet(args.out_dir / "baselines_sync.parquet")
        df_pairs = pd.read_parquet(args.out_dir / "sync_mode1_summary.parquet")

    if run_all or args.gate or args.async_stage:
        df_gate = compute_robustness_gate(df_base, df_pairs, cfg, out_dir=args.out_dir)
        robust_rules = df_gate.loc[df_gate["robust_contained"], "rule"].tolist()
        extra["robust_contained_count"] = len(robust_rules)
        extra["robust_exact_heal_count"] = int(df_gate["robust_exact_heal"].sum())
        extra["robust_contained_rules"] = robust_rules

    if run_all or args.async_stage:
        run_async_stage(cfg, robust_rules=robust_rules, workers=args.workers, out_dir=args.out_dir)

    extra["total_runtime_seconds"] = round(time.perf_counter() - t_start, 2)
    write_manifest(cfg, cone_info, extra, out_dir=args.out_dir)
    print(f"[Pipeline] Complete in {extra['total_runtime_seconds']}s")


if __name__ == "__main__":
    main()
