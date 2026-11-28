"""
Pure-Raw Multi-Scale Laplace / Empirical-PIT Front-End for `BreakPFN`
(`scratch/breakpfn/raw_laplace_fe.py`):
  - ZERO parametric fitting (no AR, no Kalman, no GARCH, no two-sample KS/AD/CUSUM tests).
  - Given raw `(x_hist, x_online)`:
      1. Computes robust historical location/scale `(m0, s0)` and sorted historical array `x_sorted` in `O(H log H)` ONCE at `t=0`.
      2. At each tick `u`, forms `12` pure-raw instantaneous observables (`robust z, Gaussianized empirical PIT psi, z^2, |psi|,
         tail indicator, dx_1, |dx_1|, lag-1/2/4 PIT products, log(1+|z|), turning-point sign`) and integrates them through
         `3` continuous-time Laplace exponential memory banks (`tau = 8, 32, 128` ticks) -> `48` raw channels in `O(1)` per tick!
      3. Emits `K = 16` historical regime anchor vectors `R_hist (16, 48)` from `x_hist` AND `R_on (L, 48)` for `x_online`.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

N_RAW_OBS = 12
N_RAW_CH = 48  # 12 instantaneous + 3 * 12 Laplace memory states (tau = 8, 32, 128)
K_HIST_TOKENS = 16


@njit(cache=True)
def _acklam_norm_ppf_nb(p: float) -> float:
    """High-precision rational inverse normal CDF (`max |err| < 1.2e-9`), odd around `p = 0.5`."""
    if p <= 1e-6:
        p = 1e-6
    elif p >= 1.0 - 1e-6:
        p = 1.0 - 1e-6

    a1 = -3.969683028665376e01
    a2 = 2.209460984245205e02
    a3 = -2.759285104469687e02
    a4 = 1.383577518672690e02
    a5 = -3.066479806614716e01
    a6 = 2.506628277459239e00

    b1 = -5.447609879822406e01
    b2 = 1.615858368580409e02
    b3 = -1.556989798598866e02
    b4 = 6.680131188771972e01
    b5 = -1.328068155288572e01

    c1 = -7.784894002430293e-03
    c2 = -3.223964580411365e-01
    c3 = -2.400758277161838e00
    c4 = -2.549732539343734e00
    c5 = 4.374664141464968e00
    c6 = 2.938163982698783e00

    d1 = 7.784695709041462e-03
    d2 = 3.224671290700398e-01
    d3 = 2.445134137142996e00
    d4 = 3.754408661907416e00

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q / (
            ((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )


@njit(cache=True)
def _hist_pit_midrank_nb(val: float, x_sorted: np.ndarray) -> float:
    """Mid-rank empirical CDF `(left + right + 1) / (2 * (H + 1))` — EXACTLY antisymmetric (`u(-x) = 1 - u(+x)`) even with ties!"""
    H = x_sorted.shape[0]
    if H == 0 or not math.isfinite(val):
        return 0.5
    # bisect_left
    lo = 0
    hi = H
    while lo < hi:
        mid = (lo + hi) >> 1
        if x_sorted[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    left = lo
    # bisect_right
    lo = left
    hi = H
    while lo < hi:
        mid = (lo + hi) >> 1
        if x_sorted[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    right = lo
    return (0.5 * float(left + right) + 0.5) / float(H + 1)


@njit(cache=True)
def _step_raw_48_nb(
    v: float,
    m0: float,
    inv_s0: float,
    x_sorted: np.ndarray,
    lag_z: np.ndarray,
    lag_psi: np.ndarray,
    step_idx: int,
    ema8: np.ndarray,
    ema32: np.ndarray,
    ema128: np.ndarray,
    out48: np.ndarray,
):
    """Updates causal 4-lag ring + 3 Laplace memory states in O(1) and writes `out48`."""
    z = (v - m0) * inv_s0
    if not math.isfinite(z):
        z = 0.0
    if z > 10.0:
        z = 10.0
    elif z < -10.0:
        z = -10.0

    u = _hist_pit_midrank_nb(v, x_sorted)
    psi = _acklam_norm_ppf_nb(u)
    if psi > 3.8:
        psi = 3.8
    elif psi < -3.8:
        psi = -3.8

    p1 = (step_idx - 1) & 3
    p2 = (step_idx - 2) & 3
    p4 = step_idx & 3  # 4 steps ago before overwrite!

    z_m1 = lag_z[p1] if step_idx >= 1 else z
    z_m2 = lag_z[p2] if step_idx >= 2 else z_m1
    psi_m1 = lag_psi[p1] if step_idx >= 1 else 0.0
    psi_m2 = lag_psi[p2] if step_idx >= 2 else 0.0
    psi_m4 = lag_psi[p4] if step_idx >= 4 else 0.0

    dz1 = z - z_m1
    if dz1 > 8.0:
        dz1 = 8.0
    elif dz1 < -8.0:
        dz1 = -8.0
    dz_prev = z_m1 - z_m2

    s_cur = 1.0 if dz1 > 1e-12 else (-1.0 if dz1 < -1e-12 else 0.0)
    s_prv = 1.0 if dz_prev > 1e-12 else (-1.0 if dz_prev < -1e-12 else 0.0)

    obs = np.empty(N_RAW_OBS, dtype=np.float64)
    obs[0] = z
    obs[1] = psi
    obs[2] = min(z * z, 25.0) - 1.0
    obs[3] = abs(psi) - 0.7978845608028654
    obs[4] = (1.0 if abs(psi) > 1.959964 else 0.0) - 0.05
    obs[5] = dz1
    obs[6] = abs(dz1)
    obs[7] = min(max(psi * psi_m1, -8.0), 8.0)
    obs[8] = min(max(psi * psi_m2, -8.0), 8.0)
    obs[9] = min(max(psi * psi_m4, -8.0), 8.0)
    obs[10] = math.log1p(abs(z))
    obs[11] = s_cur * s_prv

    lag_z[step_idx & 3] = z
    lag_psi[step_idx & 3] = psi

    if step_idx == 0:
        for j in range(N_RAW_OBS):
            ema8[j] = obs[j]
            ema32[j] = obs[j]
            ema128[j] = obs[j]
    else:
        a8 = 0.125
        a32 = 0.03125
        a128 = 0.0078125
        for j in range(N_RAW_OBS):
            vj = obs[j]
            ema8[j] = (1.0 - a8) * ema8[j] + a8 * vj
            ema32[j] = (1.0 - a32) * ema32[j] + a32 * vj
            ema128[j] = (1.0 - a128) * ema128[j] + a128 * vj

    for j in range(N_RAW_OBS):
        out48[j] = np.float32(obs[j])
        out48[12 + j] = np.float32(ema8[j])
        out48[24 + j] = np.float32(ema32[j])
        out48[36 + j] = np.float32(ema128[j])


@njit(cache=True)
def extract_breakpfn_raw_tokens_nb(xh: np.ndarray, xo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Pure-raw causal extraction for `(xh, xo)`:
      Returns:
        - `R_hist`: `(16, 48)` `float32` anchor tokens sampled across `xh` (after burn-in).
        - `R_on`: `(L, 48)` `float32` online tokens at every single tick `t = 0 .. L-1`.
    """
    H = xh.shape[0]
    L = xo.shape[0]
    R_hist = np.zeros((K_HIST_TOKENS, N_RAW_CH), dtype=np.float32)
    R_on = np.zeros((L, N_RAW_CH), dtype=np.float32)
    if H == 0:
        return R_hist, R_on

    x_sorted = np.sort(xh)
    # Mid-quantile median & IQR (exact Z_2 odd/even symmetry!)
    mid_l = (H - 1) >> 1
    mid_r = H >> 1
    m0 = 0.5 * (x_sorted[mid_l] + x_sorted[mid_r])
    q25_i = int(0.25 * float(H - 1))
    q75_i = (H - 1) - q25_i
    iqr_sd = (x_sorted[q75_i] - x_sorted[q25_i]) / 1.3489795
    # Fallback std if heavily tied
    ss = 0.0
    for i in range(H):
        d = xh[i] - m0
        ss += d * d
    std0 = math.sqrt(ss / float(max(H, 1)))
    s0 = iqr_sd if iqr_sd > 0.25 * std0 else std0
    if s0 < 1e-8 or not math.isfinite(s0):
        s0 = 1.0
    inv_s0 = 1.0 / s0

    lag_z = np.zeros(4, dtype=np.float64)
    lag_psi = np.zeros(4, dtype=np.float64)
    ema8 = np.zeros(N_RAW_OBS, dtype=np.float64)
    ema32 = np.zeros(N_RAW_OBS, dtype=np.float64)
    ema128 = np.zeros(N_RAW_OBS, dtype=np.float64)
    buf48 = np.empty(N_RAW_CH, dtype=np.float32)

    # Choose 16 evenly spaced anchor indices in [burn, H-1]
    burn = min(64, H // 4)
    span = max(H - 1 - burn, 0)
    anchors = np.empty(K_HIST_TOKENS, dtype=np.int64)
    for k in range(K_HIST_TOKENS):
        anchors[k] = burn + int(round(float(k) * float(span) / float(K_HIST_TOKENS - 1)))
        if anchors[k] >= H:
            anchors[k] = H - 1

    ak_ptr = 0
    for i in range(H):
        _step_raw_48_nb(xh[i], m0, inv_s0, x_sorted, lag_z, lag_psi, i, ema8, ema32, ema128, buf48)
        while ak_ptr < K_HIST_TOKENS and anchors[ak_ptr] == i:
            for c in range(N_RAW_CH):
                R_hist[ak_ptr, c] = buf48[c]
            ak_ptr += 1

    while ak_ptr < K_HIST_TOKENS:
        for c in range(N_RAW_CH):
            R_hist[ak_ptr, c] = buf48[c]
        ak_ptr += 1

    for t in range(L):
        _step_raw_48_nb(xo[t], m0, inv_s0, x_sorted, lag_z, lag_psi, H + t, ema8, ema32, ema128, R_on[t])

    return R_hist, R_on
