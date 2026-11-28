"""
Classical Parametric Sequential Stopping Baselines (Appendix B.1):
  - C1: Page Joint Location-Scale CUSUM (`Page 1954`)
  - C2: Shiryaev-Roberts Three-Component Composite Gaussian Mixture (`Shiryaev 1963`)
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True)
def classical_cusum_and_sr_nb(xh: np.ndarray, xo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes causal online trajectories for C1 (Page Joint CUSUM) and C2 (Shiryaev-Roberts Mixture)."""
    H = xh.shape[0]
    L = xo.shape[0]
    c_out = np.zeros(L, dtype=np.float64)
    sr_out = np.zeros(L, dtype=np.float64)
    if H == 0 or L == 0:
        return c_out, sr_out

    mu = 0.0
    for i in range(H):
        mu += xh[i]
    mu /= float(H)
    vv = 0.0
    for i in range(H):
        d = xh[i] - mu
        vv += d * d
    sd = math.sqrt(vv / float(max(H, 1)))
    if sd < 1e-8:
        sd = 1.0
    inv_sd = 1.0 / sd

    gp = 0.0
    gm = 0.0
    gv_p = 0.0
    gv_m = 0.0
    log_sr = -4.0
    for t in range(L):
        z = min(max((xo[t] - mu) * inv_sd, -8.0), 8.0)
        gp = max(0.0, gp + z - 0.25)
        gm = max(0.0, gm - z - 0.25)
        v_inn = min(z * z, 16.0) - 1.0
        gv_p = max(0.0, gv_p + 0.5 * v_inn - 0.20)
        gv_m = max(0.0, gv_m - 0.5 * v_inn - 0.20)
        c_out[t] = math.log1p(max(gp, gm) + max(gv_p, gv_m))

        ll0 = -0.5 * z * z
        ll_p = -0.5 * (z - 0.45) * (z - 0.45)
        ll_m = -0.5 * (z + 0.45) * (z + 0.45)
        ll_v = -0.5 * (z * z) / (1.35 * 1.35) - math.log(1.35)
        m_max = max(ll_p, max(ll_m, ll_v))
        llr = m_max + math.log((math.exp(ll_p - m_max) + math.exp(ll_m - m_max) + math.exp(ll_v - m_max)) / 3.0) - ll0
        r_prev = math.exp(min(log_sr, 20.0))
        log_sr = min(math.log(1.0 + r_prev) + llr, 20.0)
        sr_out[t] = log_sr
    return c_out, sr_out
