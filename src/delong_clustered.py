"""
Exact Tie-Adjusted Horizon-Weighted Concordance (`wTS-AUC`) and Series-Clustered
Hájek-DeLong Influence Decomposition (Equations 1-2 of the manuscript).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit
from scipy.stats import norm


@njit(cache=True)
def auc_and_delong_nb(
    sc: np.ndarray,
    order: np.ndarray,
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    ys_ord: np.ndarray,
    sids_ord: np.ndarray,
    n_total_series: int,
    compute_phi: bool,
) -> tuple[float, np.ndarray]:
    """Exact O(R log N) mid-rank wTS-AUC + Series-Clustered DeLong influence vector `phi`."""
    ss = sc[order]
    num_tot = 0.0
    den_tot = 0.0
    c_num = np.zeros(n_total_series, dtype=np.float64)
    c_den = np.zeros(n_total_series, dtype=np.float64)

    for v_i in range(a_arr.shape[0]):
        a = a_arr[v_i]
        b = b_arr[v_i]
        m = b - a
        sub = ss[a:b]
        yt = ys_ord[a:b]
        idx = np.argsort(sub)

        npos = 0
        for k in range(m):
            if yt[k] == 1:
                npos += 1
        nneg = m - npos
        if npos == 0 or nneg == 0:
            continue
        den_tot += float(npos) * float(nneg)

        cum_neg = 0.0
        cum_pos = 0.0
        k = 0
        while k < m:
            k_end = k + 1
            v0 = sub[idx[k]]
            while k_end < m and sub[idx[k_end]] == v0:
                k_end += 1
            g_pos = 0
            g_neg = 0
            for q in range(k, k_end):
                if yt[idx[q]] == 1:
                    g_pos += 1
                else:
                    g_neg += 1
            c10_val = cum_neg + 0.5 * float(g_neg)
            num_tot += float(g_pos) * c10_val
            if compute_phi:
                c01_val = float(npos) - cum_pos - 0.5 * float(g_pos)
                for q in range(k, k_end):
                    orig_pos = a + idx[q]
                    sid = sids_ord[orig_pos]
                    if yt[idx[q]] == 1:
                        c_num[sid] += c10_val
                        c_den[sid] += float(nneg)
                    else:
                        c_num[sid] += c01_val
                        c_den[sid] += float(npos)
            cum_neg += float(g_neg)
            cum_pos += float(g_pos)
            k = k_end

    theta = num_tot / max(den_tot, 1e-12)
    phi = (c_num - theta * c_den) / max(den_tot, 1e-12)
    return theta, phi


@njit(cache=True)
def apply_leaky_ratchet_nb(z_vec: np.ndarray, offs: np.ndarray, gamma: float, floor_val: float = -6.0) -> np.ndarray:
    """Applies discounted running-maximum recursion R_{i,t}(gamma) = max(z_{i,t}, c_0 + gamma*(R_{i,t-1} - c_0))."""
    out = np.empty(z_vec.shape[0], dtype=np.float64)
    if gamma <= 0.0:
        for i in range(z_vec.shape[0]):
            out[i] = z_vec[i]
        return out
    for s in range(offs.shape[0] - 1):
        a, b = offs[s], offs[s + 1]
        if b <= a:
            continue
        pk = z_vec[a]
        out[a] = pk
        for i in range(a + 1, b):
            v = z_vec[i]
            dec = floor_val + gamma * (pk - floor_val)
            pk = v if v > dec else dec
            out[i] = pk
    return out


def prepare_slice_index(t_arr: np.ndarray, y_bin: np.ndarray, s_arr: np.ndarray | None = None):
    """Precomputes tick-slice boundaries for exact wTS-AUC and stream-clustered DeLong evaluation."""
    t_max = int(t_arr.max()) + 1
    order = np.argsort(t_arr, kind="mergesort").astype(np.int64)
    ts = t_arr[order]
    ys_ord = y_bin[order].astype(np.int8)
    sids_ord = s_arr[order].astype(np.int64) if s_arr is not None else np.zeros(len(order), dtype=np.int64)
    splits = np.concatenate([[0], np.cumsum(np.bincount(ts, minlength=t_max))])
    a_list, b_list = [], []
    for t in range(t_max):
        a, b = int(splits[t]), int(splits[t + 1])
        if b - a < 2:
            continue
        yt = ys_ord[a:b]
        npos = int(yt.sum())
        if npos == 0 or npos == (b - a):
            continue
        a_list.append(a)
        b_list.append(b)
    return order, np.array(a_list, dtype=np.int64), np.array(b_list, dtype=np.int64), ys_ord, sids_ord


def paired_delong_test(theta_a: float, theta_b: float, phi_a: np.ndarray, phi_b: np.ndarray, n_clusters: int) -> dict:
    """Computes paired difference (bps), series-clustered DeLong SE (bps), z-statistic, and two-sided p-value."""
    dof = math.sqrt(float(n_clusters) / float(max(n_clusters - 1, 1)))
    diff_bps = (theta_a - theta_b) * 1e4
    d_phi = (phi_a - phi_b) * 1e4
    se_bps = dof * math.sqrt(float(np.dot(d_phi, d_phi)))
    z_stat = diff_bps / max(se_bps, 1e-9)
    p_val = float(2.0 * norm.sf(abs(z_stat)))
    return {"diff_bps": float(diff_bps), "se_bps": float(se_bps), "z": float(z_stat), "p": p_val}
