"""Quantitative ECA metrics: multi-scale Shannon entropy, zlib complexity, Hamming damage, spread width."""

from __future__ import annotations

import zlib
import numpy as np


def binary_entropy(p: np.ndarray | float) -> np.ndarray | float:
    """Single-cell Shannon entropy H_1(p) in bits."""
    p_arr = np.asarray(p, dtype=np.float64)
    out = np.zeros_like(p_arr)
    mask = (p_arr > 0.0) & (p_arr < 1.0)
    pm = p_arr[mask]
    out[mask] = -pm * np.log2(pm) - (1.0 - pm) * np.log2(1.0 - pm)
    return float(out) if np.ndim(p) == 0 else out


def _entropy_from_counts(counts: np.ndarray) -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-np.sum(probs * np.log2(probs)))


def spatial_block_metrics(obs_tail: np.ndarray, block_size: int = 4) -> tuple[float, float, float, float]:
    """
    Compute spatial entropy metrics on a 2D binary window (W_t, W_obs).

    Returns:
        rho: mean density of 1s
        h1: single-cell Shannon entropy H_1
        hL_norm: normalized spatial block entropy H_L / L
        entropy_rate: empirical entropy rate Δh = H_L - H_{L-1}
    """
    rho = float(obs_tail.mean())
    h1 = float(binary_entropy(rho))
    width = obs_tail.shape[1]
    if block_size <= 1 or width < block_size:
        return rho, h1, h1, h1

    # Vectorized sliding-window integer packing for L and L-1
    L = block_size
    n_pos_L = width - L + 1
    codes_L = np.zeros((obs_tail.shape[0], n_pos_L), dtype=np.int32)
    for b in range(L):
        codes_L = (codes_L << 1) | obs_tail[:, b : b + n_pos_L]
    counts_L = np.bincount(codes_L.ravel(), minlength=1 << L)
    h_L = _entropy_from_counts(counts_L)

    L_prev = L - 1
    n_pos_prev = width - L_prev + 1
    codes_prev = np.zeros((obs_tail.shape[0], n_pos_prev), dtype=np.int32)
    for b in range(L_prev):
        codes_prev = (codes_prev << 1) | obs_tail[:, b : b + n_pos_prev]
    counts_prev = np.bincount(codes_prev.ravel(), minlength=1 << L_prev)
    h_prev = _entropy_from_counts(counts_prev)

    return rho, h1, h_L / L, max(0.0, h_L - h_prev)


def spatial_block_metrics_batch(obs_tails: np.ndarray, block_size: int = 4) -> dict[str, np.ndarray]:
    """
    Compute (rho, h1, hL_norm, entropy_rate, activity, zlib_ratio) per seed
    on `obs_tails` with shape (S, W_t, W_obs).
    """
    s_count = obs_tails.shape[0]
    rho = np.empty(s_count, dtype=np.float32)
    h1 = np.empty(s_count, dtype=np.float32)
    hL_norm = np.empty(s_count, dtype=np.float32)
    dh = np.empty(s_count, dtype=np.float32)
    activity = np.empty(s_count, dtype=np.float32)
    zlib_ratio = np.empty(s_count, dtype=np.float32)

    for i in range(s_count):
        block = obs_tails[i]
        r, e1, eL, rate = spatial_block_metrics(block, block_size=block_size)
        rho[i] = r
        h1[i] = e1
        hL_norm[i] = eL
        dh[i] = rate
        activity[i] = float((block[1:] != block[:-1]).mean()) if block.shape[0] > 1 else 0.0
        packed = np.packbits(block)
        raw_len = packed.size
        zlib_ratio[i] = float(len(zlib.compress(packed.tobytes(), level=1)) / raw_len) if raw_len > 0 else 0.0

    return {
        "rho": rho,
        "h1": h1,
        "hL_norm": hL_norm,
        "entropy_rate": dh,
        "activity": activity,
        "zlib_ratio": zlib_ratio,
    }


def diff_span_stats(diff_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute (width, count) of differing bits per row for a non-wrapping difference array (..., N).
    Width is inclusive span: last_diff - first_diff + 1, or 0 if no bits differ.
    """
    n_cells = diff_rows.shape[-1]
    counts = diff_rows.sum(axis=-1, dtype=np.int32)
    has_diff = counts > 0
    first = diff_rows.argmax(axis=-1)
    last = (n_cells - 1) - diff_rows[..., ::-1].argmax(axis=-1)
    widths = np.where(has_diff, last - first + 1, 0).astype(np.int32)
    return widths, counts


def kaplan_meier_curve(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute exact Kaplan-Meier survival curve S(t) = P(T_c > t) with right-censoring.

    Args:
        times: observed or censored times, shape (n,)
        events: boolean array, True if converged (event observed), False if right-censored at T_max.

    Returns:
        (t_vals, surv_vals) step arrays starting at (0.0, 1.0).
    """
    order = np.argsort(times)
    t_sorted = times[order]
    e_sorted = events[order].astype(bool)

    n_at_risk = len(times)
    surv = 1.0
    t_out = [0.0]
    s_out = [1.0]

    unique_event_times = np.unique(t_sorted[e_sorted])
    idx = 0
    n_total = len(times)
    for t in unique_event_times:
        while idx < n_total and t_sorted[idx] < t:
            idx += 1
            n_at_risk -= 1
        d = 0
        c = 0
        while idx < n_total and t_sorted[idx] == t:
            if e_sorted[idx]:
                d += 1
            else:
                c += 1
            idx += 1
        if n_at_risk > 0:
            surv *= 1.0 - d / n_at_risk
        t_out.append(float(t))
        s_out.append(float(surv))
        n_at_risk -= d + c

    return np.array(t_out, dtype=np.float64), np.array(s_out, dtype=np.float64)


def restricted_mean_time(times: np.ndarray, events: np.ndarray, horizon: float) -> float:
    """Area under the Kaplan-Meier survival curve up to `horizon` (RMST)."""
    t_vals, s_vals = kaplan_meier_curve(times, events)
    area = 0.0
    for i in range(len(t_vals) - 1):
        t0 = min(t_vals[i], horizon)
        t1 = min(t_vals[i + 1], horizon)
        if t1 > t0:
            area += s_vals[i] * (t1 - t0)
    if t_vals[-1] < horizon:
        area += s_vals[-1] * (horizon - t_vals[-1])
    return float(area)
