"""Vectorized multi-rule synchronous and coupled-noise (CRN) asynchronous ECA engine.

Every column i keeps its assigned rule in an integer `rule_map` of length N.
Adding a new foreign rule produces a new rule_map without overwriting prior foreign rules.
"""

from __future__ import annotations

import numpy as np
from multiclass.src.rules import LUT_TABLE


def build_rule_map_m1(n_cells: int, base: int, foreign_b: int, b_col: int = 511) -> np.ndarray:
    rm = np.full(n_cells, base, dtype=np.uint8)
    rm[b_col] = foreign_b
    return rm


def build_rule_map_periodic(n_cells: int, base: int, foreign_b: int, period: int, offset: int = 0) -> np.ndarray:
    rm = np.full(n_cells, base, dtype=np.uint8)
    rm[offset::period] = foreign_b
    return rm


def interior_obs_slice(n_cells: int, obs_window: int, total_steps: int, check_infinite: bool = True) -> slice:
    """
    Return exact centered observation slice [start:end] of width `obs_window` inside `n_cells`.
    When `check_infinite=True`, asserts that margin >= total_steps on BOTH sides so no causal
    signal from the lattice boundary (0 or n_cells-1) can ever reach the observed portion.
    """
    if obs_window <= 0 or obs_window > n_cells:
        raise ValueError(f"obs_window={obs_window} must be in [1, {n_cells}]")
    start = (n_cells - obs_window) // 2
    end = start + obs_window
    left_margin = start
    right_margin = n_cells - end
    if check_infinite and (left_margin < total_steps or right_margin < total_steps):
        raise ValueError(
            f"Infinite-lattice violation: N={n_cells}, W_obs={obs_window}, T_total={total_steps} "
            f"gives margins ({left_margin}, {right_margin}) < {total_steps}. "
            f"Require N >= {obs_window + 2 * total_steps}."
        )
    return slice(start, end)


def inject_column(prev_map: np.ndarray, new_rule: int, col: int, forbid_overwrite: tuple[int, ...] = ()) -> np.ndarray:
    """Return a copy of `prev_map` with `col` set to `new_rule` (asserts no forbidden rule overwritten)."""
    if int(prev_map[col]) in forbid_overwrite:
        raise ValueError(f"Column {col} already holds protected foreign rule {int(prev_map[col])}")
    out = prev_map.copy()
    out[col] = new_rule
    return out


def inject_periodic(
    prev_map: np.ndarray,
    new_rule: int,
    period: int,
    offset: int,
    forbid_overwrite: tuple[int, ...] = (),
) -> np.ndarray:
    """Return a copy of `prev_map` with `offset::period` set to `new_rule` (asserts no overwrite)."""
    target_vals = set(np.unique(prev_map[offset::period]).tolist())
    clash = target_vals.intersection(forbid_overwrite)
    if clash:
        raise ValueError(f"Periodic injection ({offset}::{period}) would overwrite protected rule(s) {sorted(clash)}")
    out = prev_map.copy()
    out[offset::period] = new_rule
    return out


def _sync_step_single_map(state: np.ndarray, rule_map: np.ndarray) -> np.ndarray:
    """Exact synchronous step for batch `state` (S, N) with shared `rule_map` (N,)."""
    left = np.roll(state, 1, axis=1)
    right = np.roll(state, -1, axis=1)
    idx = (left << 2) | (state << 1) | right
    return LUT_TABLE[rule_map[None, :], idx]


def _sync_step_multi_map(state: np.ndarray, rule_maps: np.ndarray) -> np.ndarray:
    """Exact synchronous step for batch `state` (B, N) with per-row `rule_maps` (B, N)."""
    left = np.roll(state, 1, axis=1)
    right = np.roll(state, -1, axis=1)
    idx = (left << 2) | (state << 1) | right
    return LUT_TABLE[rule_maps, idx]


def evolve_sync_with_tail(
    init_state: np.ndarray,
    rule_map: np.ndarray,
    steps: int,
    tail_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Evolve `init_state` (S, N) for `steps` synchronous steps under `rule_map` (N,).

    Returns:
        final_state: (S, N) state at step `steps`
        tail: (S, tail_window, N) states from steps [steps - tail_window + 1 .. steps]
    """
    s_count, n_cells = init_state.shape
    cur = init_state.astype(np.uint8, copy=True)
    tail = np.empty((s_count, tail_window, n_cells), dtype=np.uint8)
    start_rec = steps - tail_window + 1
    for t in range(1, steps + 1):
        cur = _sync_step_single_map(cur, rule_map)
        if t >= start_rec:
            tail[:, t - start_rec, :] = cur
    return cur, tail


def evolve_sync_branch_single_injection_batch(
    branch_state: np.ndarray,
    ctrl_rule_map: np.ndarray,
    ctrl_final: np.ndarray,
    ctrl_tail: np.ndarray,
    inject_cols: np.ndarray,
    new_rules: list[int],
    steps: int,
    tail_window: int,
    obs_slice: slice | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Branch simultaneously from `branch_state` (S, N) for a batch of K new foreign rules `new_rules`
    injected at fixed site(s) `inject_cols` (leaving all other columns at `ctrl_rule_map`).

    Returns:
        test_final: (K, S, N) final state at t = steps
        test_tail:  (K, S, tail_window, W) tail slice (full N if obs_slice is None)
        nontrivial: (K, S) bool — True if any site ever differed from Control during 1..steps
        first_diff_sum: (K, S) int32 — number of differing cells at t = 1
    """
    s_count, n_cells = branch_state.shape
    k_count = len(new_rules)
    w_len = n_cells if obs_slice is None else len(range(n_cells)[obs_slice])

    # Pre-run control states aren't stored for every t unless needed — instead evolve control
    # inline alongside the K test copies in ONE fast NumPy pass? Wait: K=37 so running control
    # once inline alongside the batch costs only +2.7%! Exact, tiny RAM, zero extra storage.
    ctrl = branch_state.astype(np.uint8, copy=True)
    # Build (K, S, N) state & LUT slices once
    test = np.broadcast_to(branch_state[None, :, :], (k_count, s_count, n_cells)).copy()
    test_flat = test.reshape(k_count * s_count, n_cells)

    # Rule LUTs for the injected columns only: shape (K, 8)
    new_luts = LUT_TABLE[np.asarray(new_rules, dtype=np.uint8)]
    ctrl_col_luts = LUT_TABLE[ctrl_rule_map[inject_cols]]  # (m_inj, 8)

    test_tail = np.empty((k_count, s_count, tail_window, w_len), dtype=np.uint8)
    nontrivial = np.zeros((k_count, s_count), dtype=bool)
    first_diff_sum = np.zeros((k_count, s_count), dtype=np.int32)
    start_rec = steps - tail_window + 1
    sl = slice(None) if obs_slice is None else obs_slice

    # Also clean up unused placeholder lines
    lut_flat = LUT_TABLE.ravel()
    rm_shift = (ctrl_rule_map.astype(np.int32) << 3)[None, :]
    inj_rule_shift = (np.asarray(new_rules, dtype=np.int32) << 3)[:, None, None]
    ctrl_inj_cols = inject_cols

    # Step loop: apply base rule_map globally, then override ONLY inject_cols for test copies
    for t in range(1, steps + 1):
        # Advance control (S, N)
        c_idx = (np.roll(ctrl, 1, axis=1) << 2) | (ctrl << 1) | np.roll(ctrl, -1, axis=1)
        ctrl = lut_flat[rm_shift | c_idx]

        # Advance all K*S test states with ctrl_rule_map, then override inject_cols with new_rules
        t_idx = (np.roll(test_flat, 1, axis=1) << 2) | (test_flat << 1) | np.roll(test_flat, -1, axis=1)
        nxt = lut_flat[rm_shift | t_idx]

        # Override injected columns (1D lookup into lut_flat — zero 3D broadcast allocation!)
        nxt_3d = nxt.reshape(k_count, s_count, n_cells)
        inj_idx = t_idx.reshape(k_count, s_count, n_cells)[:, :, ctrl_inj_cols]
        nxt_3d[:, :, ctrl_inj_cols] = lut_flat[inj_rule_shift | inj_idx]
        test_flat = nxt

        # Check nontriviality until all (K, S) triggered
        if t == 1:
            d1 = (nxt_3d != ctrl[None, :, :]).sum(axis=2, dtype=np.int32)
            first_diff_sum = d1
            nontrivial |= d1 > 0
        elif not nontrivial.all():
            nontrivial |= (nxt_3d[:, :, ctrl_inj_cols] != ctrl[None, :, ctrl_inj_cols]).any(axis=2)

        if t >= start_rec:
            test_tail[:, :, t - start_rec, :] = nxt_3d[:, :, sl]

    return test_flat.reshape(k_count, s_count, n_cells), test_tail, nontrivial, first_diff_sum


def evolve_sync_branch_single_rule(
    branch_state: np.ndarray,
    ctrl_rule_map: np.ndarray,
    test_rule_map: np.ndarray,
    steps: int,
    tail_window: int,
    obs_slice: slice | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact single-injection branch (used for verification and Stage 3/4 spotlight runs).
    Returns: ctrl_final, test_final, ctrl_tail, test_tail, nontrivial (S,), first_diff_sum (S,).
    """
    s_count, n_cells = branch_state.shape
    sl = slice(None) if obs_slice is None else obs_slice
    w_len = n_cells if obs_slice is None else len(range(n_cells)[obs_slice])
    diff_cols = np.flatnonzero(ctrl_rule_map != test_rule_map)

    ctrl = branch_state.astype(np.uint8, copy=True)
    test = branch_state.astype(np.uint8, copy=True)
    ctrl_tail = np.empty((s_count, tail_window, w_len), dtype=np.uint8)
    test_tail = np.empty((s_count, tail_window, w_len), dtype=np.uint8)
    nontrivial = np.zeros(s_count, dtype=bool)
    first_diff_sum = np.zeros(s_count, dtype=np.int32)
    start_rec = steps - tail_window + 1

    for t in range(1, steps + 1):
        ctrl = _sync_step_single_map(ctrl, ctrl_rule_map)
        test = _sync_step_single_map(test, test_rule_map)
        if t == 1:
            d1 = (test != ctrl).sum(axis=1, dtype=np.int32)
            first_diff_sum = d1
            nontrivial |= d1 > 0
        elif diff_cols.size > 0 and not nontrivial.all():
            nontrivial |= (test[:, diff_cols] != ctrl[:, diff_cols]).any(axis=1)
        if t >= start_rec:
            ctrl_tail[:, t - start_rec, :] = ctrl[:, sl]
            test_tail[:, t - start_rec, :] = test[:, sl]

    return ctrl, test, ctrl_tail, test_tail, nontrivial, first_diff_sum


def evolve_sync_trajectory(init_state_1d: np.ndarray, rule_map: np.ndarray, steps: int) -> np.ndarray:
    """Return full (steps+1, N) spacetime diagram for a single 1D initial row."""
    n_cells = init_state_1d.shape[0]
    grid = np.empty((steps + 1, n_cells), dtype=np.uint8)
    grid[0] = init_state_1d
    cur = init_state_1d[None, :].astype(np.uint8, copy=True)
    for t in range(1, steps + 1):
        cur = _sync_step_single_map(cur, rule_map)
        grid[t] = cur[0]
    return grid


def unstable_mask(state: np.ndarray, rule_map: np.ndarray) -> np.ndarray:
    """Return boolean (S, N) mask where rule_map(neighbors) != state."""
    return _sync_step_single_map(state, rule_map) != state


def evolve_async_alpha_crn_branch(
    init_state: np.ndarray,
    ctrl_rule_map: np.ndarray,
    test_rule_map: np.ndarray,
    alpha: float,
    h_burn: float,
    h_eval: float,
    rng: np.random.Generator,
    metric_window: int = 40,
) -> dict[str, np.ndarray]:
    """
    Burn-in `ctrl_rule_map` for `h_burn` effective sweeps, clone into (Control, Test),
    and run `h_eval` effective sweeps under alpha-asynchronous updating with COMMON RANDOM NUMBERS.
    """
    s_count, n_cells = init_state.shape
    t_burn = max(1, int(round(h_burn / alpha)))
    t_eval = max(1, int(round(h_eval / alpha)))
    diff_cols = np.flatnonzero(ctrl_rule_map != test_rule_map)

    state = init_state.astype(np.uint8, copy=True)
    for _ in range(t_burn):
        prop = _sync_step_single_map(state, ctrl_rule_map)
        upd = rng.random((s_count, n_cells)) < alpha
        state = np.where(upd, prop, state)

    ctrl = state.copy()
    test = state.copy()
    nontrivial = np.zeros(s_count, dtype=bool)
    ctrl_conv_step = np.full(s_count, t_eval, dtype=np.int32)
    test_conv_step = np.full(s_count, t_eval, dtype=np.int32)
    ctrl_conv = np.zeros(s_count, dtype=bool)
    test_conv = np.zeros(s_count, dtype=bool)

    rec_start = max(1, t_eval - metric_window + 1)
    ctrl_act_sum = np.zeros(s_count, dtype=np.float64)
    test_act_sum = np.zeros(s_count, dtype=np.float64)
    rec_n = 0

    for step in range(1, t_eval + 1):
        upd = rng.random((s_count, n_cells)) < alpha
        cp = _sync_step_single_map(ctrl, ctrl_rule_map)
        tp = _sync_step_single_map(test, test_rule_map)
        ctrl = np.where(upd, cp, ctrl)
        test = np.where(upd, tp, test)

        if diff_cols.size > 0 and not nontrivial.all():
            nontrivial |= (test[:, diff_cols] != ctrl[:, diff_cols]).any(axis=1)

        cu = (_sync_step_single_map(ctrl, ctrl_rule_map) != ctrl)
        tu = (_sync_step_single_map(test, test_rule_map) != test)
        c_zero = ~cu.any(axis=1)
        t_zero = ~tu.any(axis=1)
        newly_c = c_zero & (~ctrl_conv)
        newly_t = t_zero & (~test_conv)
        ctrl_conv_step[newly_c] = step
        test_conv_step[newly_t] = step
        ctrl_conv |= newly_c
        test_conv |= newly_t

        if step >= rec_start:
            ctrl_act_sum += cu.mean(axis=1)
            test_act_sum += tu.mean(axis=1)
            rec_n += 1

    final_tu = _sync_step_single_map(test, test_rule_map) != test
    final_cu = _sync_step_single_map(ctrl, ctrl_rule_map) != ctrl
    return {
        "ctrl_final": ctrl,
        "test_final": test,
        "ctrl_unstable": final_cu,
        "test_unstable": final_tu,
        "nontrivial": nontrivial,
        "ctrl_conv": ctrl_conv,
        "test_conv": test_conv,
        "ctrl_conv_eff": ctrl_conv_step.astype(np.float64) * alpha,
        "test_conv_eff": test_conv_step.astype(np.float64) * alpha,
        "ctrl_act_tail": ctrl_act_sum / max(1, rec_n),
        "test_act_tail": test_act_sum / max(1, rec_n),
        "t_eval_eff": np.full(s_count, t_eval * alpha, dtype=np.float64),
    }
