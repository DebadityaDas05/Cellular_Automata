"""Fast pure-NumPy ECA simulator for synchronous Mode 1 (one-shot injection) and async modes."""

from __future__ import annotations

import numpy as np

from .rules import rule_lut


def center_slice(lattice_size: int, width: int) -> slice:
    """Return exact centered slice of length `width` inside `lattice_size`."""
    if width <= 0 or width > lattice_size:
        raise ValueError(f"width={width} must be in [1, {lattice_size}]")
    start = (lattice_size - width) // 2
    return slice(start, start + width)


def step_sync_batch(state: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Advance a batch of binary rows (..., N) by 1 synchronous periodic ECA step."""
    left = np.roll(state, 1, axis=-1)
    right = np.roll(state, -1, axis=-1)
    idx = (left << 2) | (state << 1) | right
    return lut[idx]


def evolve_sync_pure_window(
    rule: int,
    init_rows: np.ndarray,
    steps: int,
    obs_window: int,
    metric_time_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evolve pure synchronous ECA from `init_rows` (S, N).

    Returns:
        row1: Full lattice after step 1, shape (S, N), uint8.
        obs_tail: Central `obs_window` cells over last `metric_time_window` steps, shape (S, W_t, W_obs), uint8.
        final_rows: Full lattice at step `steps`, shape (S, N), uint8.
    """
    lut = rule_lut(rule)
    s_count, n_cells = init_rows.shape
    obs_sl = center_slice(n_cells, obs_window)
    t_start_save = steps - metric_time_window + 1
    obs_tail = np.empty((s_count, metric_time_window, obs_window), dtype=np.uint8)

    state = init_rows.astype(np.uint8, copy=True)
    row1 = None
    save_idx = 0

    for t in range(1, steps + 1):
        state = step_sync_batch(state, lut)
        if t == 1:
            row1 = state.copy()
        if t >= t_start_save:
            obs_tail[:, save_idx, :] = state[:, obs_sl]
            save_idx += 1

    return row1, obs_tail, state


def evolve_sync_mode1_full(
    base_rule: int,
    foreign_rule: int,
    init_row: np.ndarray,
    k: int,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Mode 1 (one-shot injection) full spacetime trajectory for single seed visualization.
    Returns (pure_grid, mixed_grid), each shape (steps + 1, N), uint8.
    """
    lut_a = rule_lut(base_rule)
    lut_b = rule_lut(foreign_rule)
    n_cells = init_row.shape[0]
    inj_sl = center_slice(n_cells, k)

    pure = np.empty((steps + 1, n_cells), dtype=np.uint8)
    mixed = np.empty((steps + 1, n_cells), dtype=np.uint8)
    pure[0] = init_row
    mixed[0] = init_row

    # t = 0 -> 1: base rule everywhere except central k cells use foreign rule
    pure[1] = step_sync_batch(pure[0], lut_a)
    mixed[1] = pure[1].copy()
    foreign_row1 = step_sync_batch(init_row, lut_b)
    mixed[1, inj_sl] = foreign_row1[inj_sl]

    # t = 1 -> steps: base rule A everywhere
    for t in range(2, steps + 1):
        pure[t] = step_sync_batch(pure[t - 1], lut_a)
        mixed[t] = step_sync_batch(mixed[t - 1], lut_a)

    return pure, mixed


def _unstable_mask(state: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Boolean mask of cells whose state would change under a synchronous step."""
    return step_sync_batch(state, lut) != state


def evolve_async_alpha(
    rule: int,
    init_rows: np.ndarray,
    alpha: float,
    max_sweeps: int,
    rng: np.random.Generator,
    metric_time_window: int,
) -> dict[str, np.ndarray]:
    """
    Vectorized alpha-asynchronous (random independent update) simulation.
    1 sweep = every cell attempts an update independently with probability `alpha`
    (to keep total attempted updates comparable across alpha values, we count macro-sweeps
    in units of expected updates = N, OR direct synchronous-clock sweeps? Standard Fatès
    convention: 1 step = each cell updates with prob `alpha`; we report both step count
    and normalized effective sweeps = steps * alpha).

    Note: Stopping condition is exact fixed point (zero unstable cells across the lattice).
    """
    lut = rule_lut(rule)
    s_count, n_cells = init_rows.shape
    state = init_rows.astype(np.uint8, copy=True)

    converged = np.zeros(s_count, dtype=bool)
    conv_step = np.full(s_count, max_sweeps, dtype=np.int32)
    final_activity = np.zeros(s_count, dtype=np.float32)

    # Ring buffer of last `metric_time_window` states for each seed
    tail_buf = np.empty((s_count, metric_time_window, n_cells), dtype=np.uint8)
    act_buf = np.zeros((s_count, metric_time_window), dtype=np.float32)

    active_seeds = np.arange(s_count, dtype=np.int32)

    # Check if any initial condition is already a fixed point at t=0
    unst0 = _unstable_mask(state, lut)
    already_fp = ~unst0.any(axis=1)
    if already_fp.any():
        converged[already_fp] = True
        conv_step[already_fp] = 0
        tail_buf[already_fp] = state[already_fp, None, :]
        active_seeds = np.nonzero(~converged)[0]

    for t in range(1, max_sweeps + 1):
        if active_seeds.size == 0:
            break

        sub_state = state[active_seeds]
        nxt = step_sync_batch(sub_state, lut)
        upd_mask = rng.random(sub_state.shape) < alpha
        new_state = np.where(upd_mask, nxt, sub_state)

        unst = step_sync_batch(new_state, lut) != new_state
        act_frac = unst.mean(axis=1, dtype=np.float32)

        slot = (t - 1) % metric_time_window
        tail_buf[active_seeds, slot, :] = new_state
        act_buf[active_seeds, slot] = act_frac
        state[active_seeds] = new_state

        fp_local = ~unst.any(axis=1)
        if fp_local.any():
            fp_global = active_seeds[fp_local]
            converged[fp_global] = True
            conv_step[fp_global] = t
            final_activity[fp_global] = 0.0
            # Fill tail buffer with the absorbing fixed point
            tail_buf[fp_global] = new_state[fp_local, None, :]
            act_buf[fp_global] = 0.0
            active_seeds = active_seeds[~fp_local]

    if active_seeds.size > 0:
        final_activity[active_seeds] = act_buf[active_seeds].mean(axis=1)

    return {
        "converged": converged,
        "conv_sweeps": conv_step.astype(np.float64),
        "conv_eff_sweeps": conv_step.astype(np.float64) * alpha,
        "final_activity": final_activity,
        "tail_states": tail_buf,
        "final_states": state,
    }


def evolve_async_sequential_single(
    rule: int,
    init_row: np.ndarray,
    max_sweeps: int,
    rng: np.random.Generator,
    metric_time_window: int,
) -> dict[str, object]:
    """
    Exact fully-asynchronous (random sequential) ECA simulation with O(1) active-site tracking.
    1 sweep = N random single-cell update attempts.
    """
    lut = [int((rule >> i) & 1) for i in range(8)]
    n = int(init_row.shape[0])
    s = init_row.astype(np.uint8, copy=True).tolist()

    # Exact initial unstable array: unstable[j] = 1 iff f(s[j-1], s[j], s[j+1]) != s[j]
    unst = [0] * n
    n_unst = 0
    for j in range(n):
        idx = (s[(j - 1) % n] << 2) | (s[j] << 1) | s[(j + 1) % n]
        u = 1 if lut[idx] != s[j] else 0
        unst[j] = u
        n_unst += u

    tail = np.empty((metric_time_window, n), dtype=np.uint8)
    act_tail = np.zeros(metric_time_window, dtype=np.float32)

    if n_unst == 0:
        row_arr = np.array(s, dtype=np.uint8)
        tail[:] = row_arr[None, :]
        return {
            "converged": True,
            "conv_sweeps": 0.0,
            "final_activity": 0.0,
            "tail_states": tail,
            "final_state": row_arr,
        }

    converged = False
    conv_sweeps = float(max_sweeps)
    n_minus_1 = n - 1
    randint = rng.integers

    for sweep in range(1, max_sweeps + 1):
        # Generate one full sweep of random cell indices at once (much faster than per-call RNG)
        indices = randint(0, n, size=n)
        for micro, i in enumerate(indices.tolist()):
            lm = i - 1 if i > 0 else n_minus_1
            rp = i + 1 if i < n_minus_1 else 0
            old = s[i]
            new = lut[(s[lm] << 2) | (old << 1) | s[rp]]
            if new != old:
                s[i] = new
                # Update instability strictly for the 3 affected sites {lm, i, rp}
                # 1. Site i (must re-evaluate: f(l, new, r) need not equal new!)
                u_new_i = 1 if lut[(s[lm] << 2) | (new << 1) | s[rp]] != new else 0
                n_unst += u_new_i - unst[i]
                unst[i] = u_new_i
                # 2. Left neighbor lm
                l2 = lm - 1 if lm > 0 else n_minus_1
                slm = s[lm]
                u_new_lm = 1 if lut[(s[l2] << 2) | (slm << 1) | new] != slm else 0
                n_unst += u_new_lm - unst[lm]
                unst[lm] = u_new_lm
                # 3. Right neighbor rp
                r2 = rp + 1 if rp < n_minus_1 else 0
                srp = s[rp]
                u_new_rp = 1 if lut[(new << 2) | (srp << 1) | s[r2]] != srp else 0
                n_unst += u_new_rp - unst[rp]
                unst[rp] = u_new_rp

                if n_unst == 0:
                    converged = True
                    conv_sweeps = (sweep - 1) + (micro + 1) / n
                    row_arr = np.array(s, dtype=np.uint8)
                    tail[:] = row_arr[None, :]
                    return {
                        "converged": True,
                        "conv_sweeps": conv_sweeps,
                        "final_activity": 0.0,
                        "tail_states": tail,
                        "final_state": row_arr,
                    }

        slot = (sweep - 1) % metric_time_window
        tail[slot] = s
        act_tail[slot] = n_unst / n

    return {
        "converged": converged,
        "conv_sweeps": conv_sweeps,
        "final_activity": float(act_tail.mean()),
        "tail_states": tail,
        "final_state": np.array(s, dtype=np.uint8),
    }


def evolve_async_sequential(
    rule: int,
    init_rows: np.ndarray,
    max_sweeps: int,
    rng: np.random.Generator,
    metric_time_window: int,
) -> dict[str, np.ndarray]:
    """Run exact random-sequential async ECA across a batch of seeds."""
    s_count, n_cells = init_rows.shape
    converged = np.zeros(s_count, dtype=bool)
    conv_sweeps = np.empty(s_count, dtype=np.float64)
    final_activity = np.empty(s_count, dtype=np.float32)
    tail_states = np.empty((s_count, metric_time_window, n_cells), dtype=np.uint8)
    final_states = np.empty((s_count, n_cells), dtype=np.uint8)

    for idx in range(s_count):
        res = evolve_async_sequential_single(rule, init_rows[idx], max_sweeps, rng, metric_time_window)
        converged[idx] = res["converged"]
        conv_sweeps[idx] = res["conv_sweeps"]
        final_activity[idx] = res["final_activity"]
        tail_states[idx] = res["tail_states"]
        final_states[idx] = res["final_state"]

    return {
        "converged": converged,
        "conv_sweeps": conv_sweeps,
        "conv_eff_sweeps": conv_sweeps,
        "final_activity": final_activity,
        "tail_states": tail_states,
        "final_states": final_states,
    }
