"""Quantitative ECA metrics for multi-class sequential mixing."""

from __future__ import annotations

import zlib
import numpy as np


def binary_entropy(p: np.ndarray | float) -> np.ndarray | float:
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
    """Compute (rho, H1, H_L/L, entropy_rate Δh) on a 2D binary window (W_t, W_obs)."""
    rho = float(obs_tail.mean())
    h1 = float(binary_entropy(rho))
    width = obs_tail.shape[1]
    if block_size <= 1 or width < block_size:
        return rho, h1, h1, h1

    L = block_size
    n_pos_L = width - L + 1
    codes_L = np.zeros((obs_tail.shape[0], n_pos_L), dtype=np.int32)
    for b in range(L):
        codes_L = (codes_L << 1) | obs_tail[:, b : b + n_pos_L]
    h_L = _entropy_from_counts(np.bincount(codes_L.ravel(), minlength=1 << L))

    L_prev = L - 1
    n_pos_prev = width - L_prev + 1
    codes_prev = np.zeros((obs_tail.shape[0], n_pos_prev), dtype=np.int32)
    for b in range(L_prev):
        codes_prev = (codes_prev << 1) | obs_tail[:, b : b + n_pos_prev]
    h_prev = _entropy_from_counts(np.bincount(codes_prev.ravel(), minlength=1 << L_prev))

    return rho, h1, h_L / L, max(0.0, h_L - h_prev)


def zlib_ratio(block: np.ndarray) -> float:
    packed = np.packbits(block)
    return float(len(zlib.compress(packed.tobytes(), level=1)) / packed.size) if packed.size > 0 else 0.0


def macro_metrics_batch(obs_tails: np.ndarray, block_size: int = 4) -> dict[str, np.ndarray]:
    """Compute per-seed macroscopic observables on `obs_tails` shape (S, W_t, W_obs)."""
    s_count = obs_tails.shape[0]
    rho = np.empty(s_count, dtype=np.float32)
    h1 = np.empty(s_count, dtype=np.float32)
    h4 = np.empty(s_count, dtype=np.float32)
    dh = np.empty(s_count, dtype=np.float32)
    act = np.empty(s_count, dtype=np.float32)
    zr = np.empty(s_count, dtype=np.float32)

    for i in range(s_count):
        blk = obs_tails[i]
        r, e1, eL, rate = spatial_block_metrics(blk, block_size=block_size)
        rho[i] = r
        h1[i] = e1
        h4[i] = eL
        dh[i] = rate
        act[i] = float((blk[1:] != blk[:-1]).mean()) if blk.shape[0] > 1 else 0.0
        zr[i] = zlib_ratio(blk)

    return {
        "rho": rho,
        "h1": h1,
        "h4": h4,
        "dh": dh,
        "activity": act,
        "zlib": zr,
    }


def circular_span_width(diff_rows: np.ndarray, center: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute inclusive damage span width and count centered on `center` for periodic rows (..., N).

    Unwraps coordinates relative to `center` so damage strictly inside (center - N//2, center + N//2)
    gives exact span `max_rel - min_rel + 1` even if shifted slightly across index 0.
    Also reports `wrapped` implicitly when span >= N - 2.
    """
    n_cells = diff_rows.shape[-1]
    half = n_cells // 2
    shift = half - center
    rolled = np.roll(diff_rows, shift=shift, axis=-1)
    counts = rolled.sum(axis=-1, dtype=np.int32)
    has_diff = counts > 0
    first = rolled.argmax(axis=-1)
    last = (n_cells - 1) - rolled[..., ::-1].argmax(axis=-1)
    widths = np.where(has_diff, last - first + 1, 0).astype(np.int32)
    return widths, counts


def kaplan_meier_curve(times: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
