"""
180-Channel Pre-Whitened Quasi-Pivotal Summary Engine (`src/qp_summaries.py`, Section 4.2).

Self-contained NumPy + `@njit` Numba implementation producing 180 strictly causal summary statistics per online tick:
  - Block A (86 channels): Clamped empirical PIT -> Acklam normal quantile -> AIC OLS AR(p<=10) -> frozen
    Nelder-Mead GARCH(1,1) standardized innovations `u_{i,t}`, plus parallel rolling empirical-process contrasts
    (moments, two-sample Kolmogorov-Smirnov, Anderson-Darling tail log-odds, amortized Mann-Whitney ranks).
  - Block B (94 channels): Warm-started ring buffers for O(1) Lo-MacKinlay variance ratios, GLR variance shifts,
    O(log n_ref) binary-search Fligner-Killeen scale ranks, expanding dual-heap robust one-sigma (+/-1.4826 MAD)
    median-band dwell runs, and history-calibrated rolling log-variances.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit

N_ORTHO_COLS = 180
N_BASE125 = 125
N_TCN121 = 121
N_SEQ126 = 126  # cols [0..120] + SelfCal5 [175..179]

# Exact 20 heavy-tailed non-negative accumulator indices inside [0..124] for MLP log1p-delta view
MLP_LOG_IDX_125 = np.array(
    [2, 3, 4, 5, 36, 45, 46, 47, 48, 88, 89, 90, 94, 95, 101, 102, 104, 105, 106, 108],
    dtype=np.int64,
)
DELTA_LAGS_7 = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.int64)
HISTCAL_DIM = 9


def _build_dft_tables():
    cos_t = np.zeros((65, 33, 64), dtype=np.float64)
    sin_t = np.zeros((65, 33, 64), dtype=np.float64)
    for lw in range(8, 65):
        n_freq = lw // 2 + 1
        t_idx = np.arange(lw, dtype=np.float64)
        for k in range(1, n_freq):
            ang = (-2.0 * math.pi * k / float(lw)) * t_idx
            cos_t[lw, k, :lw] = np.cos(ang)
            sin_t[lw, k, :lw] = np.sin(ang)
    return cos_t, sin_t


_DFT_COS, _DFT_SIN = _build_dft_tables()

# Precomputed Fligner standard half-normal expectation & std: ndtri(0.5 + q/2) over uniform q in (0,1)
# E[|Z|] = sqrt(2/pi), Var(|Z|) = 1 - 2/pi
_FLIG_A0_MU = math.sqrt(2.0 / math.pi)
_FLIG_A0_SD = math.sqrt(1.0 - 2.0 / math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
# 2 * (1 - Phi(2.5))
_TAIL_25 = math.erfc(2.5 / math.sqrt(2.0))


@njit(cache=True)
def _ndtri(p: float) -> float:
    """Peter Acklam's rational approximation for standard normal quantile (rel error < 1.15e-9)."""
    if p <= 1e-12:
        p = 1e-12
    elif p >= 1.0 - 1e-12:
        p = 1.0 - 1e-12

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
        return (
            (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6)
            * q
            / (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) / (
            (((d1 * q + d2) * q + d3) * q + d4) * q + 1.0
        )


@njit(cache=True)
def _searchsorted_right(arr: np.ndarray, n: int, val: float) -> int:
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if val < arr[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


@njit(cache=True)
def _searchsorted_left(arr: np.ndarray, n: int, val: float) -> int:
    lo = 0
    hi = n
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _insertion_sort_copy(src: np.ndarray, n: int, dst: np.ndarray):
    for i in range(n):
        v = src[i]
        j = i - 1
        while j >= 0 and dst[j] > v:
            dst[j + 1] = dst[j]
            j -= 1
        dst[j + 1] = v


@njit(cache=True)
def _quantile_sorted(s_arr: np.ndarray, n: int, q: float) -> float:
    if n <= 0:
        return 0.0
    if n == 1:
        return s_arr[0]
    pos = q * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo >= n - 1:
        return s_arr[n - 1]
    if lo == hi:
        return s_arr[lo]
    frac = pos - float(lo)
    return s_arr[lo] * (1.0 - frac) + s_arr[hi] * frac


@njit(cache=True)
def _solve_small_lin_nb(A: np.ndarray, b: np.ndarray, m: int, out: np.ndarray) -> bool:
    """Deterministic Gaussian elimination with partial pivoting (zero BLAS dependency)."""
    M = np.empty((m, m + 1), dtype=np.float64)
    for i in range(m):
        for j in range(m):
            M[i, j] = A[i, j]
        M[i, m] = b[i]

    for k in range(m):
        piv = k
        max_v = abs(M[k, k])
        for i in range(k + 1, m):
            av = abs(M[i, k])
            if av > max_v:
                max_v = av
                piv = i
        if max_v < 1e-13:
            return False
        if piv != k:
            for j in range(k, m + 1):
                tmp = M[k, j]
                M[k, j] = M[piv, j]
                M[piv, j] = tmp
        inv_p = 1.0 / M[k, k]
        for i in range(k + 1, m):
            fac = M[i, k] * inv_p
            for j in range(k, m + 1):
                M[i, j] -= fac * M[k, j]

    for i in range(m - 1, -1, -1):
        s = M[i, m]
        for j in range(i + 1, m):
            s -= M[i, j] * out[j]
        out[i] = s / M[i, i]
    return True


@njit(cache=True)
def _fit_ar_no_ic_nb(z: np.ndarray, pmax: int):
    """AIC AR(p) without intercept for zero-mean PIT innovations `zh`, matching `consol_stream._fit_ar`."""
    n = z.shape[0]
    rss0 = 0.0
    for i in range(n):
        rss0 += z[i] * z[i]
    best_aic = float(n) * math.log(rss0 / float(max(n, 1)) + 1e-12)
    best_p = 0
    best_phi = np.zeros(pmax, dtype=np.float64)
    cand_phi = np.zeros(pmax, dtype=np.float64)
    A = np.zeros((pmax, pmax), dtype=np.float64)
    rhs = np.zeros(pmax, dtype=np.float64)

    for p in range(1, pmax + 1):
        if n <= p + 5:
            break
        for i in range(p):
            s_y = 0.0
            for t in range(p, n):
                s_y += z[t - 1 - i] * z[t]
            rhs[i] = s_y
            for j in range(i, p):
                s_xx = 0.0
                for t in range(p, n):
                    s_xx += z[t - 1 - i] * z[t - 1 - j]
                if i == j:
                    s_xx += 1e-12
                A[i, j] = s_xx
                A[j, i] = s_xx
        ok = _solve_small_lin_nb(A, rhs, p, cand_phi)
        if not ok:
            continue
        mx_abs = 0.0
        for i in range(p):
            av = abs(cand_phi[i])
            if av > mx_abs:
                mx_abs = av
        if mx_abs > 0.98:
            continue
        rss = 0.0
        neff = n - p
        for t in range(p, n):
            pred = 0.0
            for i in range(p):
                pred += cand_phi[i] * z[t - 1 - i]
            r = z[t] - pred
            rss += r * r
        aic = float(neff) * math.log(rss / float(neff) + 1e-12) + 2.0 * float(p)
        if aic < best_aic:
            best_aic = aic
            best_p = p
            for i in range(p):
                best_phi[i] = cand_phi[i]

    neff = n - best_p
    resid = np.empty(neff, dtype=np.float64)
    s1 = 0.0
    s2 = 0.0
    for idx in range(neff):
        t = best_p + idx
        pred = 0.0
        for i in range(best_p):
            pred += best_phi[i] * z[t - 1 - i]
        r = z[t] - pred
        resid[idx] = r
        s1 += r
        s2 += r * r
    if neff > 1:
        m = s1 / float(neff)
        v = max(s2 / float(neff) - m * m, 0.0)
        sigma = math.sqrt(v)
    else:
        sigma = 1.0
    if (not math.isfinite(sigma)) or sigma < 1e-9:
        sigma = 1.0
    inv_s = 1.0 / sigma
    for idx in range(neff):
        resid[idx] *= inv_s
    return best_p, best_phi, sigma, resid


@njit(cache=True)
def _fit_ar_ic_nb(x: np.ndarray, pmax: int, use_common_n: bool):
    """OLS AR(p) with intercept selected by AIC over 0..pmax."""
    n = x.shape[0]
    p_cap = min(pmax, max(0, n // 5)) if use_common_n else min(pmax, max(0, n - 6))
    common_n = n - p_cap

    mu0 = 0.0
    for i in range(n):
        mu0 += x[i]
    mu0 /= float(max(n, 1))

    rss0 = 0.0
    var0_s = 0.0
    for i in range(n):
        d = x[i] - mu0
        var0_s += d * d
        if (not use_common_n) or (i >= p_cap):
            rss0 += d * d
    eff0 = common_n if use_common_n else n
    best_aic = float(max(eff0, 1)) * math.log(rss0 / float(max(eff0, 1)) + 1e-30) + 2.0
    best_p = 0
    best_ic = mu0
    best_co = np.zeros(pmax, dtype=np.float64)
    best_s2 = max(var0_s / float(max(n, 1)), 1e-12)

    A = np.zeros((pmax + 1, pmax + 1), dtype=np.float64)
    rhs = np.zeros(pmax + 1, dtype=np.float64)
    sol = np.zeros(pmax + 1, dtype=np.float64)

    for p in range(1, p_cap + 1):
        if n <= p + 5:
            break
        m = p + 1
        for r in range(m):
            rhs[r] = 0.0
            for c in range(m):
                A[r, c] = 0.0
        for t in range(p, n):
            yv = x[t]
            rhs[0] += yv
            A[0, 0] += 1.0
            for i in range(1, m):
                xi = x[t - i]
                rhs[i] += xi * yv
                A[0, i] += xi
                for j in range(i, m):
                    A[i, j] += xi * x[t - j]
        for i in range(1, m):
            A[i, 0] = A[0, i]
            A[i, i] += 1e-12
            for j in range(i + 1, m):
                A[j, i] = A[i, j]
        A[0, 0] += 1e-12
        ok = _solve_small_lin_nb(A, rhs, m, sol)
        if not ok:
            continue
        rss_c = 0.0
        s1_r = 0.0
        s2_r = 0.0
        nr = n - p
        c_start = p_cap if use_common_n else p
        for t in range(p, n):
            pred = sol[0]
            for i in range(1, m):
                pred += sol[i] * x[t - i]
            rv = x[t] - pred
            s1_r += rv
            s2_r += rv * rv
            if t >= c_start:
                rss_c += rv * rv
        eff_n = common_n if use_common_n else n
        aic = float(max(eff_n, 1)) * math.log(rss_c / float(max(eff_n, 1)) + 1e-30) + 2.0 * float(p + 1)
        if aic < best_aic:
            best_aic = aic
            best_p = p
            best_ic = sol[0]
            for i in range(p):
                best_co[i] = sol[i + 1]
            mr = s1_r / float(max(nr, 1))
            best_s2 = max(s2_r / float(max(nr, 1)) - mr * mr, 1e-12)

    return best_p, best_ic, best_co, best_s2


@njit(cache=True)
def _garch_nll_nb(th0: float, th1: float, e2: np.ndarray, v0: float) -> float:
    al = 0.6 / (1.0 + math.exp(-min(max(th0, -40.0), 40.0)))
    be = 0.98 / (1.0 + math.exp(-min(max(th1, -40.0), 40.0)))
    if al + be > 0.999:
        be = 0.999 - al
    om = v0 * (1.0 - al - be)
    n = e2.shape[0]
    g = v0
    gv = g if g > 1e-12 else 1e-12
    acc = math.log(gv) + e2[0] / gv
    for i in range(1, n):
        g = om + al * e2[i - 1] + be * g
        gv = g if g > 1e-12 else 1e-12
        acc += math.log(gv) + e2[i] / gv
    return 0.5 * acc


@njit(cache=True)
def _fit_garch_nm_nb(he: np.ndarray, init0: float, init1: float):
    """Deterministic 2D Nelder-Mead MLE for frozen GARCH(1,1) (~80 us in @njit)."""
    n = he.shape[0]
    if n < 50:
        if n > 0:
            s1 = 0.0
            s2 = 0.0
            for i in range(n):
                s1 += he[i]
                s2 += he[i] * he[i]
            m = s1 / float(n)
            v = max(s2 / float(n) - m * m, 1e-9)
        else:
            v = 1.0
        return v, 0.0, 0.0, v

    s1 = 0.0
    s2 = 0.0
    e2 = np.empty(n, dtype=np.float64)
    for i in range(n):
        v = he[i]
        s1 += v
        vv = v * v
        s2 += vv
        e2[i] = vv
    m = s1 / float(n)
    v0 = max(s2 / float(n) - m * m, 1e-9)

    # Standard scipy Nelder-Mead initial 2D simplex
    simplex = np.empty((3, 2), dtype=np.float64)
    fvals = np.empty(3, dtype=np.float64)
    simplex[0, 0] = init0
    simplex[0, 1] = init1
    d0 = 0.05 * init0 if init0 != 0.0 else 0.00025
    d1 = 0.05 * init1 if init1 != 0.0 else 0.00025
    simplex[1, 0] = init0 + d0
    simplex[1, 1] = init1
    simplex[2, 0] = init0
    simplex[2, 1] = init1 + d1

    for k in range(3):
        fvals[k] = _garch_nll_nb(simplex[k, 0], simplex[k, 1], e2, v0)

    for _it in range(100):
        # Sort 3 vertices
        for i in range(2):
            for j in range(i + 1, 3):
                if fvals[j] < fvals[i]:
                    tf = fvals[i]
                    fvals[i] = fvals[j]
                    fvals[j] = tf
                    t0, t1 = simplex[i, 0], simplex[i, 1]
                    simplex[i, 0], simplex[i, 1] = simplex[j, 0], simplex[j, 1]
                    simplex[j, 0], simplex[j, 1] = t0, t1
        if abs(fvals[2] - fvals[0]) <= 1e-2:
            break
        c0 = 0.5 * (simplex[0, 0] + simplex[1, 0])
        c1 = 0.5 * (simplex[0, 1] + simplex[1, 1])
        xr0 = c0 + (c0 - simplex[2, 0])
        xr1 = c1 + (c1 - simplex[2, 1])
        fr = _garch_nll_nb(xr0, xr1, e2, v0)
        if fr < fvals[0]:
            xe0 = c0 + 2.0 * (xr0 - c0)
            xe1 = c1 + 2.0 * (xr1 - c1)
            fe = _garch_nll_nb(xe0, xe1, e2, v0)
            if fe < fr:
                simplex[2, 0], simplex[2, 1], fvals[2] = xe0, xe1, fe
            else:
                simplex[2, 0], simplex[2, 1], fvals[2] = xr0, xr1, fr
        elif fr < fvals[1]:
            simplex[2, 0], simplex[2, 1], fvals[2] = xr0, xr1, fr
        else:
            if fr < fvals[2]:
                xc0 = c0 + 0.5 * (xr0 - c0)
                xc1 = c1 + 0.5 * (xr1 - c1)
                fc = _garch_nll_nb(xc0, xc1, e2, v0)
                if fc <= fr:
                    simplex[2, 0], simplex[2, 1], fvals[2] = xc0, xc1, fc
                    continue
            else:
                xc0 = c0 - 0.5 * (c0 - simplex[2, 0])
                xc1 = c1 - 0.5 * (c1 - simplex[2, 1])
                fc = _garch_nll_nb(xc0, xc1, e2, v0)
                if fc < fvals[2]:
                    simplex[2, 0], simplex[2, 1], fvals[2] = xc0, xc1, fc
                    continue
            for k in range(1, 3):
                simplex[k, 0] = simplex[0, 0] + 0.5 * (simplex[k, 0] - simplex[0, 0])
                simplex[k, 1] = simplex[0, 1] + 0.5 * (simplex[k, 1] - simplex[0, 1])
                fvals[k] = _garch_nll_nb(simplex[k, 0], simplex[k, 1], e2, v0)

    best_k = 0
    if fvals[1] < fvals[best_k]:
        best_k = 1
    if fvals[2] < fvals[best_k]:
        best_k = 2
    th0, th1 = simplex[best_k, 0], simplex[best_k, 1]
    al = 0.6 / (1.0 + math.exp(-min(max(th0, -40.0), 40.0)))
    be = 0.98 / (1.0 + math.exp(-min(max(th1, -40.0), 40.0)))
    if al + be > 0.999:
        be = 0.999 - al
    om = v0 * (1.0 - al - be)
    return om, al, be, v0


@njit(cache=True)
def _fast_ks_ad_mwu_sorted_nb(a_s: np.ndarray, na: int, b_s: np.ndarray, nb: int):
    """Exact two-pointer O(na + nb) KS, standardized 2-sample Anderson-Darling, and MWU."""
    if na <= 0 or nb <= 0:
        return 0.0, 0.0, 0.0
    n_tot = na + nb
    inv_na = 1.0 / float(na)
    inv_nb = 1.0 / float(nb)
    ia = 0
    ib = 0
    ks_max = 0.0
    ad_sum = 0.0
    u_sum = 0.0

    # MWU via left-rank scan
    jb = 0
    for i in range(na):
        v = a_s[i]
        while jb < nb and b_s[jb] < v:
            jb += 1
        u_sum += float(jb)
    mwu = abs(u_sum / float(na * nb) - 0.5) * 2.0

    # Pooled tie-aware KS + 2-sample Anderson-Darling (Scholz-Stephens A^2_kN)
    while ia < na or ib < nb:
        if ia < na and (ib >= nb or a_s[ia] <= b_s[ib]):
            val = a_s[ia]
        else:
            val = b_s[ib]
        la = 0
        while ia < na and a_s[ia] == val:
            ia += 1
            la += 1
        lb = 0
        while ib < nb and b_s[ib] == val:
            ib += 1
            lb += 1
        cdf_a = float(ia) * inv_na
        cdf_b = float(ib) * inv_nb
        diff = abs(cdf_a - cdf_b)
        if diff > ks_max:
            ks_max = diff

        h_comb = ia + ib
        l_comb = la + lb
        if h_comb < n_tot and h_comb > 0:
            # Midpoint rank formulation matching scipy anderson_ksamp
            f_a = float(ia) - 0.5 * float(la)
            f_b = float(ib) - 0.5 * float(lb)
            bj = float(h_comb) - 0.5 * float(l_comb)
            denom = bj * (float(n_tot) - bj)
            if denom > 1e-9:
                num_a = float(n_tot) * f_a - float(na) * bj
                num_b = float(n_tot) * f_b - float(nb) * bj
                ad_sum += float(l_comb) * (num_a * num_a * inv_na + num_b * num_b * inv_nb) / denom

    a2 = ad_sum / float(n_tot)
    # Standardize A^2 (df=1: mu=1, sigma ~ sqrt(2*(1 - 3/n_tot)*...) ~= 0.75)
    ad_stat = (a2 - 1.0) / 0.755
    if ad_stat < -2.0:
        ad_stat = -2.0
    elif ad_stat > 20.0:
        ad_stat = 20.0
    return ks_max, ad_stat, mwu


@njit(cache=True)
def _fast_ks_only_sorted_nb(a_s: np.ndarray, na: int, b_s: np.ndarray, nb: int) -> float:
    if na <= 0 or nb <= 0:
        return 0.0
    inv_na = 1.0 / float(na)
    inv_nb = 1.0 / float(nb)
    ia = 0
    ib = 0
    ks_max = 0.0
    while ia < na or ib < nb:
        if ia < na and (ib >= nb or a_s[ia] <= b_s[ib]):
            val = a_s[ia]
        else:
            val = b_s[ib]
        while ia < na and a_s[ia] == val:
            ia += 1
        while ib < nb and b_s[ib] == val:
            ib += 1
        diff = abs(float(ia) * inv_na - float(ib) * inv_nb)
        if diff > ks_max:
            ks_max = diff
    return ks_max


@njit(cache=True)
def _spec_hilo_nb(w: np.ndarray, lw: int, dft_cos: np.ndarray, dft_sin: np.ndarray) -> float:
    if lw < 8:
        return 0.0
    mw = 0.0
    for i in range(lw):
        mw += w[i]
    mw /= float(lw)
    n_freq = lw // 2 + 1
    half = n_freq // 2
    if half < 1:
        return 0.0
    p_lo = 0.0
    p_hi = 0.0
    p_tot = 0.0
    for k in range(1, n_freq):
        re = 0.0
        im = 0.0
        for t in range(lw):
            wc = w[t] - mw
            re += wc * dft_cos[lw, k, t]
            im += wc * dft_sin[lw, k, t]
        pk = re * re + im * im
        p_tot += pk
        if k < half:
            p_lo += pk
        else:
            p_hi += pk
    if p_tot < 1e-12:
        return 0.0
    return math.log((p_hi + 1e-12) / (p_lo + 1e-12))


@njit(cache=True)
def _ar2_window_nb(w: np.ndarray, lw: int):
    if lw < 8:
        return 0.0, 0.0
    mw = 0.0
    for i in range(lw):
        mw += w[i]
    mw /= float(lw)
    s11 = 0.0
    s22 = 0.0
    s12 = 0.0
    sy1 = 0.0
    sy2 = 0.0
    for t in range(2, lw):
        a1 = w[t - 1] - mw
        a2 = w[t - 2] - mw
        ay = w[t] - mw
        s11 += a1 * a1
        s22 += a2 * a2
        s12 += a1 * a2
        sy1 += a1 * ay
        sy2 += a2 * ay
    s11 += 1e-12
    s22 += 1e-12
    det = s11 * s22 - s12 * s12
    if abs(det) < 1e-14:
        return 0.0, 0.0
    inv_d = 1.0 / det
    return (sy1 * s22 - sy2 * s12) * inv_d, (s11 * sy2 - s12 * sy1) * inv_d


@njit(cache=True)
def _acf1_nb(w: np.ndarray, lw: int) -> float:
    if lw < 3:
        return 0.0
    mw = 0.0
    for i in range(lw):
        mw += w[i]
    mw /= float(lw)
    den = 0.0
    for i in range(lw):
        d = w[i] - mw
        den += d * d
    if den < 1e-12:
        return 0.0
    num = 0.0
    for i in range(lw - 1):
        num += (w[i] - mw) * (w[i + 1] - mw)
    return num / den


@njit(cache=True)
def _trim_mean_bins_nb(bcount: np.ndarray, bsum: np.ndarray, n: float, alpha: float) -> float:
    k = 0.5 * alpha * n
    hi_cut = n - k
    rc = 0.0
    num = 0.0
    den = 0.0
    for b in range(16):
        cnt = bcount[b]
        pb = rc
        rc += cnt
        if cnt > 0.0:
            olo = pb if pb > k else k
            ohi = rc if rc < hi_cut else hi_cut
            kept = ohi - olo
            if kept > 0.0:
                if kept > cnt:
                    kept = cnt
                num += bsum[b] * (kept / (cnt if cnt > 1e-8 else 1e-8))
                den += kept
    return num / (den if den > 1e-8 else 1e-8)


@njit(cache=True)
def _heap_push_max(heap: np.ndarray, sz: int, val: float) -> int:
    """Max-heap push (parent >= child)."""
    i = sz
    heap[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if heap[p] < heap[i]:
            tmp = heap[p]
            heap[p] = heap[i]
            heap[i] = tmp
            i = p
        else:
            break
    return sz + 1


@njit(cache=True)
def _heap_pop_max(heap: np.ndarray, sz: int):
    top = heap[0]
    sz -= 1
    if sz > 0:
        heap[0] = heap[sz]
        i = 0
        while True:
            l = (i << 1) + 1
            r = l + 1
            best = i
            if l < sz and heap[l] > heap[best]:
                best = l
            if r < sz and heap[r] > heap[best]:
                best = r
            if best != i:
                tmp = heap[i]
                heap[i] = heap[best]
                heap[best] = tmp
                i = best
            else:
                break
    return top, sz


@njit(cache=True)
def _heap_push_min(heap: np.ndarray, sz: int, val: float) -> int:
    """Min-heap push (parent <= child)."""
    i = sz
    heap[i] = val
    while i > 0:
        p = (i - 1) >> 1
        if heap[p] > heap[i]:
            tmp = heap[p]
            heap[p] = heap[i]
            heap[i] = tmp
            i = p
        else:
            break
    return sz + 1


@njit(cache=True)
def _heap_pop_min(heap: np.ndarray, sz: int):
    top = heap[0]
    sz -= 1
    if sz > 0:
        heap[0] = heap[sz]
        i = 0
        while True:
            l = (i << 1) + 1
            r = l + 1
            best = i
            if l < sz and heap[l] < heap[best]:
                best = l
            if r < sz and heap[r] < heap[best]:
                best = r
            if best != i:
                tmp = heap[i]
                heap[i] = heap[best]
                heap[best] = tmp
                i = best
            else:
                break
    return top, sz


@njit(cache=True)
def _median_stream_push_nb(heap_lo: np.ndarray, n_lo: int, heap_hi: np.ndarray, n_hi: int, val: float):
    """Exact running median via max-heap (`heap_lo`) + min-heap (`heap_hi`)."""
    if n_lo == 0 or val <= heap_lo[0]:
        n_lo = _heap_push_max(heap_lo, n_lo, val)
    else:
        n_hi = _heap_push_min(heap_hi, n_hi, val)
    if n_lo > n_hi + 1:
        top, n_lo = _heap_pop_max(heap_lo, n_lo)
        n_hi = _heap_push_min(heap_hi, n_hi, top)
    elif n_hi > n_lo:
        top, n_hi = _heap_pop_min(heap_hi, n_hi)
        n_lo = _heap_push_max(heap_lo, n_lo, top)
    if n_lo > n_hi:
        med = heap_lo[0]
    else:
        med = 0.5 * (heap_lo[0] + heap_hi[0])
    return med, n_lo, n_hi


@njit(cache=True)
def _p2_update_nb(st: np.ndarray, cnt_in: int, x: float) -> int:
    """
    Updates 5-marker Jain-Chlamtac P² quantile estimator stored in `st[16]`:
      `st[0..4]` = heights / buffer, `st[5..9]` = n, `st[10..14]` = desired, `st[15]` = p.
    """
    cnt = cnt_in + 1
    if cnt <= 5:
        st[cnt - 1] = x
        if cnt == 5:
            buf = np.empty(5, dtype=np.float64)
            _insertion_sort_copy(st[:5], 5, buf)
            for i in range(5):
                st[i] = buf[i]
        return cnt

    if x < st[0]:
        st[0] = x
        k = 0
    elif x >= st[4]:
        st[4] = x
        k = 3
    else:
        k = 0
        for idx in range(4):
            if st[idx] <= x < st[idx + 1]:
                k = idx
                break
    for idx in range(k + 1, 5):
        st[5 + idx] += 1.0
    p = st[15]
    st[11] += 0.5 * p
    st[12] += p
    st[13] += 0.5 * (1.0 + p)
    st[14] += 1.0

    for idx in range(1, 4):
        ni = st[5 + idx]
        nim1 = st[5 + idx - 1]
        nip1 = st[5 + idx + 1]
        dist = st[10 + idx] - ni
        if (dist >= 1.0 and nip1 - ni > 1.0) or (dist <= -1.0 and nim1 - ni < -1.0):
            d = 1.0 if dist >= 1.0 else -1.0
            den = nip1 - nim1
            hi = st[idx]
            hip1 = st[idx + 1]
            him1 = st[idx - 1]
            term = d * (
                (ni - nim1 + d) * (hip1 - hi) / (nip1 - ni)
                + (nip1 - ni - d) * (hi - him1) / (ni - nim1)
            )
            prop = hi + term / den
            if him1 < prop < hip1:
                st[idx] = prop
            else:
                nb_idx = idx + (1 if d > 0.0 else -1)
                st[idx] = hi + d * (st[nb_idx] - hi) / (st[5 + nb_idx] - ni)
            st[5 + idx] += d
    return cnt


@njit(cache=True)
def _p2_quantile_nb(st: np.ndarray, cnt: int) -> float:
    if cnt >= 5:
        return st[2]
    if cnt <= 0:
        return 0.0
    buf = np.empty(5, dtype=np.float64)
    _insertion_sort_copy(st[:cnt], cnt, buf)
    return _quantile_sorted(buf, cnt, st[15])


@njit(cache=True)
def _update_rich_v4_nb(
    xv_in: float,
    cfg: np.ndarray,
    st_rv: np.ndarray,
    ring64: np.ndarray,
    ref_s: np.ndarray,
    n_ref: int,
    habs_s: np.ndarray,
    n_habs: int,
    edges11: np.ndarray,
    hist_pr10: np.ndarray,
    win33: np.ndarray,
    dft_cos: np.ndarray,
    dft_sin: np.ndarray,
    out43: np.ndarray,
    off: int,
):
    """
    Exact `@njit` update of 43-column `RichFeaturizerV4(refresh=1, heavy_every=16)`:
      `cfg`: [0]=mu, [1]=sd, [2]=var_h, [3]=skew_h, [4]=kurt_h, [5]=acf_h,
             [6..10]=qh[5], [11]=hdiff_mu, [12]=hdiff_sd, [13]=hdiff_var,
             [14]=hdiff_sk, [15]=hdiff_ku, [16]=h_sign, [17]=h_spec,
             [18]=hdvar2, [19]=hdvar4, [20]=har1, [21]=har2,
             [22]=habs_mu, [23]=habs_var
      `st_rv`: [0]=n, [1]=s_pos, [2]=s_neg, [3]=v_pos, [4]=v_neg,
               [5]=s3_pos, [6]=s3_neg, [7]=s4_pos, [8]=s4_neg,
               [9]=sum_all, [10]=sumsq_all, [11]=ks, [12]=ad, [13]=mwu, [14]=abs_ks
    """
    mu = cfg[0]
    sd = cfg[1]
    x = xv_in if math.isfinite(xv_in) else mu

    n_int = int(st_rv[0]) + 1
    st_rv[0] = float(n_int)
    z = (x - mu) / sd

    # OnlineBreakDetector self-resetting moment CUSUMs
    sp = st_rv[1] + z - 0.5
    st_rv[1] = sp if sp > 0.0 else 0.0
    sn = st_rv[2] - z - 0.5
    st_rv[2] = sn if sn > 0.0 else 0.0

    u2 = z * z - 1.0
    vp = st_rv[3] + u2 - 0.5
    st_rv[3] = vp if vp > 0.0 else 0.0
    vn = st_rv[4] - u2 - 0.5
    st_rv[4] = vn if vn > 0.0 else 0.0

    u3 = z * z * z
    s3p = st_rv[5] + u3 - 1.5
    st_rv[5] = s3p if s3p > 0.0 else 0.0
    s3n = st_rv[6] - u3 - 1.5
    st_rv[6] = s3n if s3n > 0.0 else 0.0

    u4 = u3 * z - 3.0
    s4p = st_rv[7] + u4 - 3.0
    st_rv[7] = s4p if s4p > 0.0 else 0.0
    s4n = st_rv[8] - u4 - 3.0
    st_rv[8] = s4n if s4n > 0.0 else 0.0

    st_rv[9] += x
    st_rv[10] += x * x

    ring64[(n_int - 1) & 63] = x
    lw = n_int if n_int < 64 else 64
    w = np.empty(64, dtype=np.float64)
    start_p = n_int - lw
    for i in range(lw):
        w[i] = ring64[(start_p + i) & 63]

    # Windowed moments: w64, w32, w16
    m64 = v64 = sk64 = ku64 = 0.0
    if lw >= 2:
        sw = 0.0
        for i in range(lw):
            sw += w[i]
        mw = sw / float(lw)
        m2 = 0.0
        m3 = 0.0
        m4 = 0.0
        for i in range(lw):
            d = w[i] - mw
            d2 = d * d
            m2 += d2
            m3 += d2 * d
            m4 += d2 * d2
        m2 /= float(lw)
        m3 /= float(lw)
        m4 /= float(lw)
        astd = math.sqrt(max(m2, 0.0)) + 1e-12
        m64 = (mw - mu) / sd
        v64 = math.log((max(m2, 0.0) + 1e-12) / cfg[2])
        sk64 = m3 / (astd * astd * astd) - cfg[3]
        ku64 = m4 / (astd * astd * astd * astd) - cfg[4]

    lw16 = lw if lw < 16 else 16
    m16 = v16 = 0.0
    if lw16 >= 2:
        s16 = 0.0
        o16 = lw - lw16
        for i in range(lw16):
            s16 += w[o16 + i]
        mw16 = s16 / float(lw16)
        vv16 = 0.0
        for i in range(lw16):
            d = w[o16 + i] - mw16
            vv16 += d * d
        vv16 /= float(lw16)
        m16 = (mw16 - mu) / sd
        v16 = math.log((max(vv16, 0.0) + 1e-12) / cfg[2])

    lw32 = lw if lw < 32 else 32
    m32 = v32 = 0.0
    if lw32 >= 2:
        s32 = 0.0
        o32 = lw - lw32
        for i in range(lw32):
            s32 += w[o32 + i]
        mw32 = s32 / float(lw32)
        vv32 = 0.0
        for i in range(lw32):
            d = w[o32 + i] - mw32
            vv32 += d * d
        vv32 /= float(lw32)
        m32 = (mw32 - mu) / sd
        v32 = math.log((max(vv32, 0.0) + 1e-12) / cfg[2])

    if n_int >= 2:
        mean_all = st_rv[9] / float(n_int)
        var_all = st_rv[10] / float(n_int) - mean_all * mean_all
        if var_all < 0.0:
            var_all = 0.0
        mall = (mean_all - mu) / sd
        vall = math.log((var_all + 1e-12) / cfg[2])
    else:
        mall = 0.0
        vall = 0.0

    w_sorted = np.empty(64, dtype=np.float64)
    _insertion_sort_copy(w, lw, w_sorted)

    dq0 = dq1 = dq2 = dq3 = dq4 = 0.0
    if lw >= 5:
        inv_sd = 1.0 / sd
        dq0 = (_quantile_sorted(w_sorted, lw, 0.10) - cfg[6]) * inv_sd
        dq1 = (_quantile_sorted(w_sorted, lw, 0.25) - cfg[7]) * inv_sd
        dq2 = (_quantile_sorted(w_sorted, lw, 0.50) - cfg[8]) * inv_sd
        dq3 = (_quantile_sorted(w_sorted, lw, 0.75) - cfg[9]) * inv_sd
        dq4 = (_quantile_sorted(w_sorted, lw, 0.90) - cfg[10]) * inv_sd

    acf_w = (_acf1_nb(w, lw) - cfg[5]) if lw >= 4 else 0.0

    slope = 0.0
    diff_mean = diff_var = diff_skew = diff_kurt = sign_chg = 0.0
    if lw >= 4:
        tm = 0.5 * float(lw - 1)
        num_sl = 0.0
        den_sl = float(lw) * float(lw * lw - 1) / 12.0
        for i in range(lw):
            num_sl += (float(i) - tm) * w[i]
        slope = (num_sl / (den_sl if den_sl > 1e-12 else 1.0)) / sd

        nd = lw - 1
        sdw = 0.0
        for i in range(nd):
            sdw += w[i + 1] - w[i]
        mdw = sdw / float(nd)
        vd2 = 0.0
        vd3 = 0.0
        vd4 = 0.0
        sc_cnt = 0
        prev_sg = 1 if (w[0] - mu) > 0.0 else (-1 if (w[0] - mu) < 0.0 else 0)
        for i in range(nd):
            dv = (w[i + 1] - w[i]) - mdw
            dv2 = dv * dv
            vd2 += dv2
            vd3 += dv2 * dv
            vd4 += dv2 * dv2
            cur_sg = 1 if (w[i + 1] - mu) > 0.0 else (-1 if (w[i + 1] - mu) < 0.0 else 0)
            if cur_sg != prev_sg:
                sc_cnt += 1
            prev_sg = cur_sg
        vd2 /= float(nd)
        vd3 /= float(nd)
        vd4 /= float(nd)
        dstd = math.sqrt(max(vd2, 0.0)) + 1e-12
        diff_mean = (mdw - cfg[11]) / cfg[12]
        diff_var = math.log((max(vd2, 0.0) + 1e-12) / cfg[13])
        diff_skew = vd3 / (dstd * dstd * dstd) - cfg[14]
        diff_kurt = vd4 / (dstd * dstd * dstd * dstd) - cfg[15]
        sign_chg = float(sc_cnt) / float(nd) - cfg[16]

    spec = (_spec_hilo_nb(w, lw, dft_cos, dft_sin) - cfg[17]) if lw >= 8 else 0.0

    rank_shift = 0.0
    if lw > 0 and n_ref > 0:
        rs_acc = 0.0
        for i in range(lw):
            rs_acc += float(_searchsorted_left(ref_s, n_ref, w[i]))
        rank_shift = rs_acc / float(lw * n_ref) - 0.5

    js = 0.0
    if lw >= 8:
        cnt10 = np.zeros(10, dtype=np.float64)
        for i in range(lw):
            wv = w[i]
            # edges11[0]=-inf, edges11[10]=+inf; numpy histogram uses [e_b, e_{b+1})
            b = _searchsorted_right(edges11[1:10], 9, wv)
            cnt10[b] += 1.0
        inv_lw = 1.0 / (float(lw) + 1e-12)
        for b in range(10):
            pw = cnt10[b] * inv_lw + 1e-9
            pr = hist_pr10[b]
            mm = 0.5 * (pw + pr)
            js += 0.5 * pw * math.log(pw / mm) + 0.5 * pr * math.log(pr / mm)

    dvar2 = 0.0
    if lw > 2:
        nd2 = lw - 2
        s1_2 = 0.0
        s2_2 = 0.0
        for i in range(nd2):
            dv = w[i + 2] - w[i]
            s1_2 += dv
            s2_2 += dv * dv
        m_2 = s1_2 / float(nd2)
        v_2 = max(s2_2 / float(nd2) - m_2 * m_2, 1e-12)
        dvar2 = math.log(v_2 / cfg[18])

    dvar4 = 0.0
    if lw > 4:
        nd4 = lw - 4
        s1_4 = 0.0
        s2_4 = 0.0
        for i in range(nd4):
            dv = w[i + 4] - w[i]
            s1_4 += dv
            s2_4 += dv * dv
        m_4 = s1_4 / float(nd4)
        v_4 = max(s2_4 / float(nd4) - m_4 * m_4, 1e-12)
        dvar4 = math.log(v_4 / cfg[19])

    a1, a2 = _ar2_window_nb(w, lw)
    ar1c = a1 - cfg[20]
    ar2c = a2 - cfg[21]

    cs_cur = 0.0
    cs_min = 1e30
    cs_max = -1e30
    absw = np.empty(64, dtype=np.float64)
    sa1 = 0.0
    sa2 = 0.0
    inv_sd_all = 1.0 / sd
    for i in range(lw):
        d = w[i] - mu
        cs_cur += d
        if cs_cur < cs_min:
            cs_min = cs_cur
        if cs_cur > cs_max:
            cs_max = cs_cur
        av = abs(d * inv_sd_all)
        absw[i] = av
        sa1 += av
        sa2 += av * av
    cumsum_rng = (cs_max - cs_min) / (sd * math.sqrt(float(lw))) if lw > 0 else 0.0
    ma_abs = sa1 / float(lw)
    va_abs = max(sa2 / float(lw) - ma_abs * ma_abs, 0.0)
    abs_mean = ma_abs - cfg[22]
    abs_var = math.log((va_abs + 1e-12) / cfg[23])

    if (n_int & 15) == 0 and lw >= 8:
        ks_v, ad_v, mwu_v = _fast_ks_ad_mwu_sorted_nb(w_sorted, lw, ref_s, n_ref)
        absw_sorted = np.empty(64, dtype=np.float64)
        _insertion_sort_copy(absw, lw, absw_sorted)
        aks_v = _fast_ks_only_sorted_nb(absw_sorted, lw, habs_s, n_habs)
        st_rv[11] = ks_v
        st_rv[12] = ad_v
        st_rv[13] = mwu_v
        st_rv[14] = aks_v

    win33[0] = m64
    win33[1] = v64
    win33[2] = sk64
    win33[3] = ku64
    win33[4] = m16
    win33[5] = v16
    win33[6] = mall
    win33[7] = vall
    win33[8] = dq0
    win33[9] = dq1
    win33[10] = dq2
    win33[11] = dq3
    win33[12] = dq4
    win33[13] = acf_w
    win33[14] = slope
    win33[15] = diff_mean
    win33[16] = diff_var
    win33[17] = sign_chg
    win33[18] = spec
    win33[19] = rank_shift
    win33[20] = js
    win33[21] = dvar2
    win33[22] = dvar4
    win33[23] = ar1c
    win33[24] = ar2c
    win33[25] = m32
    win33[26] = v32
    win33[27] = cumsum_rng
    win33[28] = diff_skew
    win33[29] = diff_kurt
    win33[30] = abs_mean
    win33[31] = abs_var
    win33[32] = st_rv[14]

    out43[off + 0] = np.float32(float(n_int))
    out43[off + 1] = np.float32(math.log1p(float(n_int)))
    out43[off + 2] = np.float32(st_rv[1] if st_rv[1] > st_rv[2] else st_rv[2])
    out43[off + 3] = np.float32(st_rv[3] if st_rv[3] > st_rv[4] else st_rv[4])
    out43[off + 4] = np.float32(st_rv[5] if st_rv[5] > st_rv[6] else st_rv[6])
    out43[off + 5] = np.float32(st_rv[7] if st_rv[7] > st_rv[8] else st_rv[8])
    out43[off + 6] = np.float32(st_rv[11])
    out43[off + 7] = np.float32(st_rv[12])
    out43[off + 8] = np.float32(st_rv[13])
    for j in range(33):
        v = win33[j]
        out43[off + 9 + j] = np.float32(v if math.isfinite(v) else 0.0)
    out43[off + 42] = np.float32(z if math.isfinite(z) else 0.0)


@njit(cache=True)
def _build_rich_v4_cfg_nb(h: np.ndarray, dft_cos: np.ndarray, dft_sin: np.ndarray):
    nh = h.shape[0]
    h_sorted = np.empty(nh, dtype=np.float64)
    _insertion_sort_copy(h, nh, h_sorted)
    med = _quantile_sorted(h_sorted, nh, 0.50)

    abs_dev = np.empty(nh, dtype=np.float64)
    s1 = 0.0
    for i in range(nh):
        v = h[i]
        s1 += v
        abs_dev[i] = abs(v - med)
    mh = s1 / float(nh)
    abs_dev_s = np.empty(nh, dtype=np.float64)
    _insertion_sort_copy(abs_dev, nh, abs_dev_s)
    mad = _quantile_sorted(abs_dev_s, nh, 0.50)

    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    for i in range(nh):
        d = h[i] - mh
        d2 = d * d
        m2 += d2
        m3 += d2 * d
        m4 += d2 * d2
    m2 /= float(nh)
    m3 /= float(nh)
    m4 /= float(nh)
    hstd_raw = math.sqrt(max(m2, 0.0))
    sd = 1.4826 * mad if mad > 1e-9 else (hstd_raw if hstd_raw > 1e-9 else 1.0)
    if (not math.isfinite(sd)) or sd < 1e-9:
        sd = 1.0
    var_h = m2 if m2 > 1e-12 else 1e-12
    hstd = hstd_raw + 1e-12
    skew_h = m3 / (hstd * hstd * hstd)
    kurt_h = m4 / (hstd * hstd * hstd * hstd)
    acf_h = _acf1_nb(h, nh)

    cfg = np.zeros(24, dtype=np.float64)
    cfg[0] = med
    cfg[1] = sd
    cfg[2] = var_h
    cfg[3] = skew_h
    cfg[4] = kurt_h
    cfg[5] = acf_h
    cfg[6] = _quantile_sorted(h_sorted, nh, 0.10)
    cfg[7] = _quantile_sorted(h_sorted, nh, 0.25)
    cfg[8] = med
    cfg[9] = _quantile_sorted(h_sorted, nh, 0.75)
    cfg[10] = _quantile_sorted(h_sorted, nh, 0.90)

    n_ref = nh if nh < 250 else 250
    ref = np.empty(250, dtype=np.float64)
    ref_s = np.empty(250, dtype=np.float64)
    for i in range(n_ref):
        idx = int(float(i) * float(nh - 1) / float(max(n_ref - 1, 1))) if n_ref > 1 else 0
        ref[i] = h[idx]
    _insertion_sort_copy(ref, n_ref, ref_s)

    if nh >= 2:
        nd = nh - 1
        sdh = 0.0
        sc_cnt = 0
        prev_sg = 1 if (h[0] - med) > 0.0 else (-1 if (h[0] - med) < 0.0 else 0)
        for i in range(nd):
            sdh += h[i + 1] - h[i]
            cur_sg = 1 if (h[i + 1] - med) > 0.0 else (-1 if (h[i + 1] - med) < 0.0 else 0)
            if cur_sg != prev_sg:
                sc_cnt += 1
            prev_sg = cur_sg
        mdh = sdh / float(nd)
        vd2 = 0.0
        vd3 = 0.0
        vd4 = 0.0
        for i in range(nd):
            dv = (h[i + 1] - h[i]) - mdh
            dv2 = dv * dv
            vd2 += dv2
            vd3 += dv2 * dv
            vd4 += dv2 * dv2
        vd2 /= float(nd)
        vd3 /= float(nd)
        vd4 /= float(nd)
        dh_sd = math.sqrt(max(vd2, 0.0)) + 1e-9
        dh_s12 = math.sqrt(max(vd2, 0.0)) + 1e-12
        cfg[11] = mdh
        cfg[12] = dh_sd
        cfg[13] = vd2 if vd2 > 1e-12 else 1e-12
        cfg[14] = (vd3 / (dh_s12 * dh_s12 * dh_s12)) if nd >= 2 else 0.0
        cfg[15] = (vd4 / (dh_s12 * dh_s12 * dh_s12 * dh_s12)) if nd >= 2 else 0.0
        cfg[16] = float(sc_cnt) / float(nd)
    else:
        cfg[12] = 1.0
        cfg[13] = 1.0

    # Spectral hilo on history (use up to 64 evenly-subsampled or tail/segmented? Wait: on full history via rfft in init!)
    cfg[17] = 0.0  # overwritten by exact rfft in Python/init wrapper below!

    if nh > 2:
        nd2 = nh - 2
        s1_2 = 0.0
        s2_2 = 0.0
        for i in range(nd2):
            dv = h[i + 2] - h[i]
            s1_2 += dv
            s2_2 += dv * dv
        m_2 = s1_2 / float(nd2)
        cfg[18] = max(s2_2 / float(nd2) - m_2 * m_2, 1e-12)
    else:
        cfg[18] = 1e-12

    if nh > 4:
        nd4 = nh - 4
        s1_4 = 0.0
        s2_4 = 0.0
        for i in range(nd4):
            dv = h[i + 4] - h[i]
            s1_4 += dv
            s2_4 += dv * dv
        m_4 = s1_4 / float(nd4)
        cfg[19] = max(s2_4 / float(nd4) - m_4 * m_4, 1e-12)
    else:
        cfg[19] = 1e-12

    ha1, ha2 = _ar2_window_nb(h, nh)
    cfg[20] = ha1
    cfg[21] = ha2

    absh = np.empty(nh, dtype=np.float64)
    sa1 = 0.0
    sa2 = 0.0
    inv_sd = 1.0 / sd
    for i in range(nh):
        av = abs((h[i] - med) * inv_sd)
        absh[i] = av
        sa1 += av
        sa2 += av * av
    ma = sa1 / float(nh)
    cfg[22] = ma
    cfg[23] = max(sa2 / float(nh) - ma * ma, 1e-12)

    habs_ref = np.empty(250, dtype=np.float64)
    habs_s = np.empty(250, dtype=np.float64)
    for i in range(n_ref):
        idx = int(float(i) * float(nh - 1) / float(max(n_ref - 1, 1))) if n_ref > 1 else 0
        habs_ref[i] = absh[idx]
    _insertion_sort_copy(habs_ref, n_ref, habs_s)

    edges11 = np.empty(11, dtype=np.float64)
    edges11[0] = -1e300
    for b in range(1, 10):
        edges11[b] = _quantile_sorted(h_sorted, nh, 0.1 * float(b))
    edges11[10] = 1e300

    hist_pr10 = np.zeros(10, dtype=np.float64)
    for i in range(nh):
        # Reference count over ref[0:n_ref] matching _js(w, self.ref, self.edges)
        pass
    for i in range(n_ref):
        b = _searchsorted_right(edges11[1:10], 9, ref[i])
        hist_pr10[b] += 1.0
    inv_nr = 1.0 / (float(n_ref) + 1e-12)
    for b in range(10):
        hist_pr10[b] = hist_pr10[b] * inv_nr + 1e-9

    return cfg, h_sorted, ref_s, n_ref, habs_s, n_ref, edges11, hist_pr10


def _spec_hilo_full_np(a: np.ndarray) -> float:
    if a.size < 8:
        return 0.0
    ac = a - float(a.mean())
    p = np.abs(np.fft.rfft(ac)) ** 2
    if float(p.sum()) < 1e-12:
        return 0.0
    half = len(p) // 2
    return math.log((float(p[half:].sum()) + 1e-12) / (float(p[1:half].sum()) + 1e-12))


@njit(cache=True)
def _vr_win_push_nb(buf: np.ndarray, cap: int, ptr_len_s_s2: np.ndarray, row: int, val: float):
    """Ring push for VR window: `ptr_len_s_s2[row]` = `[ptr, length, sum, sumsq]`."""
    ptr = int(ptr_len_s_s2[row, 0])
    ln = int(ptr_len_s_s2[row, 1])
    if ln == cap:
        old = buf[row, ptr]
        ptr_len_s_s2[row, 2] -= old
        ptr_len_s_s2[row, 3] -= old * old
    else:
        ln += 1
        ptr_len_s_s2[row, 1] = float(ln)
    buf[row, ptr] = val
    ptr_len_s_s2[row, 2] += val
    ptr_len_s_s2[row, 3] += val * val
    ptr += 1
    if ptr == cap:
        ptr = 0
    ptr_len_s_s2[row, 0] = float(ptr)


@njit(cache=True)
def _vr_win_var_nb(ptr_len_s_s2: np.ndarray, row: int) -> float:
    ln = ptr_len_s_s2[row, 1]
    if ln <= 0.0:
        return 0.0
    m = ptr_len_s_s2[row, 2] / ln
    v = ptr_len_s_s2[row, 3] / ln - m * m
    return v if v > 0.0 else 0.0


@njit(cache=True)
def _vr_win_resync_nb(buf: np.ndarray, ptr_len_s_s2: np.ndarray, row: int):
    ln = int(ptr_len_s_s2[row, 1])
    s = 0.0
    s2 = 0.0
    for i in range(ln):
        v = buf[row, i]
        s += v
        s2 += v * v
    ptr_len_s_s2[row, 2] = s
    ptr_len_s_s2[row, 3] = s2


@njit(cache=True)
def compute_histcal9_nb(h: np.ndarray) -> np.ndarray:
    """9 per-series historical calibration features (`w64, w128, w256, w512, kurt, ar1, skew, absmean, lrough`)."""
    out = np.zeros(HISTCAL_DIM, dtype=np.float32)
    nh = h.shape[0]
    if nh < 4:
        return out
    ws = (64, 128, 256, 512)
    for wi in range(4):
        W = ws[wi]
        nw = nh // W
        if nw >= 2:
            lvs = np.empty(nw, dtype=np.float64)
            sl = 0.0
            for i in range(nw):
                s1 = 0.0
                s2 = 0.0
                base = i * W
                for j in range(W):
                    v = h[base + j]
                    s1 += v
                    s2 += v * v
                mv = s1 / float(W)
                vv = max(s2 / float(W) - mv * mv, 0.0)
                lv = math.log(vv + 1e-9)
                lvs[i] = lv
                sl += lv
            ml = sl / float(nw)
            vl = 0.0
            for i in range(nw):
                d = lvs[i] - ml
                vl += d * d
            out[wi] = np.float32(math.sqrt(max(vl / float(nw), 0.0)))
    mh = 0.0
    sa = 0.0
    for i in range(nh):
        mh += h[i]
        sa += abs(h[i])
    mh /= float(nh)
    m2 = m3 = m4 = c1 = 0.0
    for i in range(nh):
        c = h[i] - mh
        c2 = c * c
        m2 += c2
        m3 += c2 * c
        m4 += c2 * c2
        if i + 1 < nh:
            c1 += c * (h[i + 1] - mh)
    m2 /= float(nh)
    m3 /= float(nh)
    m4 /= float(nh)
    vh = m2 if m2 > 1e-12 else 1e-12
    sdh = math.sqrt(vh)
    ds2 = 0.0
    for i in range(nh - 1):
        d = h[i + 1] - h[i]
        ds2 += d * d
    ds2 /= float(nh - 1)
    out[4] = np.float32(m4 / (vh * vh))
    out[5] = np.float32((c1 / float(nh - 1)) / vh)
    out[6] = np.float32(m3 / (sdh * sdh * sdh))
    out[7] = np.float32(sa / float(nh))
    out[8] = np.float32(math.log(ds2 + 1e-9))
    return out


def init_v4001_ortho_state(x_historical, expected_online_cap: int = 4096):
    """
    Initializes the complete `@njit`-compatible state tuple for one series in ~0.25 ms.
    """
    h_raw = np.asarray(x_historical, dtype=np.float64).ravel()
    h = h_raw[np.isfinite(h_raw)]
    if h.size < 8:
        h = np.zeros(8, dtype=np.float64)
    nh = int(h.size)

    # 1. RichV4(raw x) config & references
    cfg_x, sh_x, ref_sx, n_ref_x, habs_sx, n_habs_x, edges11_x, hpr10_x = _build_rich_v4_cfg_nb(h, _DFT_COS, _DFT_SIN)
    cfg_x[17] = _spec_hilo_full_np(h)
    st_rv_x = np.zeros(15, dtype=np.float64)
    ring64_x = np.zeros(64, dtype=np.float64)
    win33_x = np.zeros(33, dtype=np.float64)

    # 2. InnovStream (PIT -> Acklam norm.ppf -> AIC AR(p<=10)) + GStdStream (frozen GARCH(1,1))
    u_scale = 1.0 / float(nh + 1)
    u_lo = u_scale
    u_hi = float(nh) * u_scale
    zh = np.empty(nh, dtype=np.float64)
    for i in range(nh):
        rk = _searchsorted_right(sh_x, nh, h[i])
        uu = float(rk) * u_scale
        if uu < u_lo:
            uu = u_lo
        elif uu > u_hi:
            uu = u_hi
        zh[i] = _ndtri(uu)
    ins_p, ins_phi10, ins_sigma, e_hist = _fit_ar_no_ic_nb(zh, 10)
    ins_lags10 = np.zeros(10, dtype=np.float64)
    if ins_p > 0:
        for i in range(ins_p):
            ins_lags10[i] = zh[nh - 1 - i]  # lag-1 at index 0, lag-p at index p-1

    eh_fin = e_hist[np.isfinite(e_hist)]
    gs_ok = 1 if eh_fin.size >= 50 else 0
    if gs_ok:
        gs_om, gs_al, gs_be, gs_v0 = _fit_garch_nm_nb(eh_fin, 0.0, 2.0)
        g_cur = gs_v0
        prev_e2 = float(np.mean(eh_fin * eh_fin))
        uh = np.empty(eh_fin.size, dtype=np.float64)
        for idx in range(eh_fin.size):
            g_cur = gs_om + gs_al * prev_e2 + gs_be * g_cur
            uh[idx] = eh_fin[idx] / math.sqrt(max(g_cur, 1e-12))
            prev_e2 = eh_fin[idx] * eh_fin[idx]
        if not np.isfinite(uh).all():
            gs_ok = 0
            uh = eh_fin.copy()
            gs_om = gs_al = gs_be = 0.0
            g_cur = 1.0
            prev_e2 = 1.0
    else:
        uh = eh_fin if eh_fin.size >= 8 else np.zeros(8, dtype=np.float64)
        gs_om = gs_al = gs_be = 0.0
        g_cur = 1.0
        prev_e2 = 1.0

    uh_use = uh if uh.size >= 8 else np.zeros(8, dtype=np.float64)
    cfg_u, _sh_u, ref_su, n_ref_u, habs_su, n_habs_u, edges11_u, hpr10_u = _build_rich_v4_cfg_nb(uh_use, _DFT_COS, _DFT_SIN)
    cfg_u[17] = _spec_hilo_full_np(uh_use)
    st_rv_u = np.zeros(15, dtype=np.float64)
    ring64_u = np.zeros(64, dtype=np.float64)
    win33_u = np.zeros(33, dtype=np.float64)

    # 3. Deep8 + EWMAVol7
    eh_v = eh_fin if eh_fin.size >= 2 else np.zeros(8, dtype=np.float64)
    best_lam = 0.94
    best_ll = -1e18
    eh2 = eh_v * eh_v
    for lam in (0.85, 0.90, 0.94, 0.97, 0.99):
        s2_v = 1.0
        ll = 0.0
        for i in range(eh_v.size):
            ll -= 0.5 * (math.log(s2_v + 1e-12) + eh2[i] / (s2_v + 1e-12))
            s2_v = lam * s2_v + (1.0 - lam) * eh2[i]
        if ll > best_ll:
            best_ll = ll
            best_lam = lam
    vh_arr = np.empty(eh_v.size, dtype=np.float64)
    ew_s2 = 1.0
    for i in range(eh_v.size):
        vh_arr[i] = eh_v[i] / math.sqrt(ew_s2 + 1e-12)
        ew_s2 = best_lam * ew_s2 + (1.0 - best_lam) * eh2[i]
    n_ref_v = min(vh_arr.size, 250)
    ref_v = np.empty(250, dtype=np.float64)
    ref_sv = np.empty(250, dtype=np.float64)
    for i in range(n_ref_v):
        idx = int(float(i) * float(vh_arr.size - 1) / float(max(n_ref_v - 1, 1))) if n_ref_v > 1 else 0
        ref_v[i] = vh_arr[idx]
    _insertion_sort_copy(ref_v, n_ref_v, ref_sv)
    ring64_e = np.zeros(64, dtype=np.float64)
    ring64_v = np.zeros(64, dtype=np.float64)

    # 4. ExtremeValue8 (AR p<=4) + GLRVar6 (AR p<=10) + GARCHVar6 (AR p<=4 + GARCH th0=[-3,2])
    ev_p, ev_ic, ev_co4, ev_s2 = _fit_ar_ic_nb(h, 4, True)
    nres4 = max(nh - ev_p, 1)
    ev_s0 = math.sqrt(max(ev_s2 * float(nres4) / float(max(nres4 - ev_p - 1, 1)), 1e-9))
    ev_lags4 = np.zeros(4, dtype=np.float64)
    for i in range(ev_p):
        ev_lags4[i] = h[nh - 1 - i]
    ring50_ev = np.zeros(50, dtype=np.float64)

    glr_p, glr_ic, glr_co10, glr_s2 = _fit_ar_ic_nb(h, 10, True)
    nres10 = max(nh - glr_p, 1)
    glr_s0 = math.sqrt(max(glr_s2 * float(nres10) / float(max(nres10 - glr_p - 1, 1)), 1e-9))
    glr_lags10 = np.zeros(10, dtype=np.float64)
    for i in range(glr_p):
        glr_lags10[i] = h[nh - 1 - i]

    # GARCHVar6 uses exact same AR(p<=4) fit `(ev_p, ev_ic, ev_co4)`
    if ev_p > 0:
        he_ga = np.empty(nh - ev_p, dtype=np.float64)
        for t in range(ev_p, nh):
            pred = ev_ic
            for j in range(ev_p):
                pred += ev_co4[j] * h[t - 1 - j]
            he_ga[t - ev_p] = h[t] - pred
    else:
        he_ga = h - ev_ic
    ga_om, ga_al, ga_be, ga_v0 = _fit_garch_nm_nb(he_ga, -3.0, 2.0)
    ga_gv = ga_v0
    ga_prev_e2 = 0.0
    if he_ga.size > 0:
        for i in range(1, he_ga.size):
            ga_gv = ga_om + ga_al * (he_ga[i - 1] * he_ga[i - 1]) + ga_be * ga_gv
        ga_gv = max(ga_gv, 1e-12)
        ga_prev_e2 = float(he_ga[-1] * he_ga[-1])
    ga_lags4 = ev_lags4.copy()

    # 5. TrimGap4(x) & TrimGap4(u)
    def _init_trimgap(arr: np.ndarray):
        an = arr.size
        qs = np.linspace(0.0, 1.0, 17)
        ed = np.quantile(arr, qs) if an >= 8 else (float(arr.mean()) + max(float(arr.std()), 1e-8) * np.linspace(-3.0, 3.0, 17))
        ed = np.maximum.accumulate(ed) + np.arange(17) * 1e-8
        inner15 = np.ascontiguousarray(ed[1:16], dtype=np.float64)
        sc = float(np.std(arr)) if an > 1 else 1.0
        sc = sc if (math.isfinite(sc) and sc >= 1e-8) else 1e-8
        bidx = np.clip(np.searchsorted(inner15, arr, side="right"), 0, 15)
        bc = np.bincount(bidx, minlength=16).astype(np.float64)
        bs = np.bincount(bidx, weights=arr, minlength=16).astype(np.float64)
        hgap = float(np.mean(arr)) - _trim_mean_bins_nb(bc, bs, float(an), 0.2)
        return inner15, sc, hgap

    tg_in_x, tg_sc_x, tg_hg_x = _init_trimgap(h)
    tg_in_u, tg_sc_u, tg_hg_u = _init_trimgap(uh_use)
    tg_bc_x = np.zeros(16, dtype=np.float64)
    tg_bs_x = np.zeros(16, dtype=np.float64)
    tg_ring_x = np.zeros(64, dtype=np.float64)
    tg_bc_u = np.zeros(16, dtype=np.float64)
    tg_bs_u = np.zeros(16, dtype=np.float64)
    tg_ring_u = np.zeros(64, dtype=np.float64)

    # 6. Compound16: MACXRate4 + MBDDwell3 + TPOrderDensity2 + IDRStdRatioP2_3 + BinModeConvStreak4
    csum_h = np.concatenate(([0.0], np.cumsum(h, dtype=np.float64)))
    idx_h = np.arange(nh)
    means_h = {}
    for w_mac in (4, 8, 16, 32, 64):
        lo_m = np.maximum(0, idx_h - w_mac + 1)
        means_h[w_mac] = (csum_h[idx_h + 1] - csum_h[lo_m]) / (idx_h - lo_m + 1).astype(np.float64)
    mac_hrates = np.zeros(4, dtype=np.float64)
    mac_psigns = np.zeros(4, dtype=np.float64)
    for ci, (wf, ws_) in enumerate(((4, 8), (8, 16), (16, 32), (32, 64))):
        sg = np.sign(means_h[wf] - means_h[ws_])
        cr = np.zeros(nh, dtype=np.float64)
        cr[1:] = (sg[1:] * sg[:-1] < 0.0).astype(np.float64)
        lo_c = min(ws_, nh)
        mac_hrates[ci] = float(cr[lo_c:nh].mean()) if (nh - lo_c) >= 8 else 0.0
        mac_psigns[ci] = float(sg[-1])
    mac_pref_tail = csum_h[-min(csum_h.size, 65) :]
    mac_ring65 = np.zeros(65, dtype=np.float64)
    mac_n_pref = int(mac_pref_tail.size)
    mac_ring65[:mac_n_pref] = mac_pref_tail
    mac_total = float(csum_h[-1])
    mac_cross4 = np.zeros(4, dtype=np.float64)

    # MBDDwell heaps initialized over h
    heap_cap = nh + max(int(expected_online_cap), 4096) + 32
    heap_lo = np.empty(heap_cap, dtype=np.float64)
    heap_hi = np.empty(heap_cap, dtype=np.float64)
    mbd_band = max(cfg_x[1], 1e-6)  # 1.4826 * MAD(h)
    n_lo, n_hi, mbd_cur_run, mbd_h_mean_run, mbd_h_entry = _init_mbd_heaps_nb(h, mbd_band, heap_lo, heap_hi)

    # TPOrderDensity
    if nh >= 3:
        dh = np.diff(h)
        s_dh = np.sign(dh)
        nz_dh = s_dh != 0
        vel_h = float(((s_dh[1:] != s_dh[:-1]) & nz_dh[1:] & nz_dh[:-1]).sum())
        d2h = np.diff(dh)
        s_d2 = np.sign(d2h)
        nz_d2 = s_d2 != 0
        acc_h = float(((s_d2[1:] != s_d2[:-1]) & nz_d2[1:] & nz_d2[:-1]).sum())
    else:
        vel_h = acc_h = 0.0
    tp_dens_vel_h = vel_h / float(max(nh - 1, 1))
    tp_dens_acc_h = acc_h / float(max(nh - 2, 1))
    tp_last_x = float(h[-1])
    tp_prev_dx = float(h[-1] - h[-2]) if nh >= 2 else 0.0
    tp_prev_vs = float(np.sign(tp_prev_dx))

    # IDRStdRatio P²
    q10_h = float(_quantile_sorted(sh_x, nh, 0.10))
    q90_h = float(_quantile_sorted(sh_x, nh, 0.90))
    std_h_plain = float(np.std(h))
    idr_hratio = min(max((q90_h - q10_h) / (std_h_plain + 1e-8), 0.0), 10.0) if nh >= 5 else 2.56
    p2_lo = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 1.2, 1.4, 3.2, 5.0, 0.10], dtype=np.float64)
    p2_hi = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.8, 4.6, 4.8, 5.0, 0.90], dtype=np.float64)

    # BinModeConvStreak
    bm_edges = np.unique(np.quantile(h, np.linspace(0.0, 1.0, 11)[1:-1]))
    bm_nb = int(bm_edges.size) + 1
    bm_active = 1 if (nh >= 5 and bm_nb >= 2) else 0
    bm_edges10 = np.zeros(10, dtype=np.float64)
    bm_counts11 = np.zeros(11, dtype=np.float64)
    bm_h_base = 0.0
    bm_mode = 0
    bm_prev_dist = 0
    if bm_active:
        bm_edges10[: bm_nb - 1] = bm_edges
        bm_h_base, bm_mode, bm_prev_dist = _init_binmode_nb(h, bm_edges10, bm_nb, bm_counts11)

    # 7. VrStream16(x and |x - mean_h|)
    vr_mean_h = float(h.mean())
    ah_vr = np.abs(h - vr_mean_h)
    vr_lh8 = np.zeros(8, dtype=np.float64)  # [0..3]=x q(2,4,8,16), [4..7]=|x-m| q(2,4,8,16)
    for chi, arr_c in enumerate((h, ah_vr)):
        cs_c = np.cumsum(np.r_[0.0, arr_c])
        vc_tot = float(arr_c.var())
        for qi, q in enumerate((2, 4, 8, 16)):
            sq = cs_c[q:] - cs_c[:-q]
            sq_v = float(sq.var()) if sq.size >= 2 else 0.0
            vr_lh8[4 * chi + qi] = math.log(sq_v / (float(q) * vc_tot + 1e-12) + 1e-9)

    vr_raw16 = np.zeros((2, 16), dtype=np.float64)
    vr_qs8 = np.zeros(8, dtype=np.float64)
    vr_w128 = np.zeros((10, 128), dtype=np.float64)
    vr_s128 = np.zeros((10, 4), dtype=np.float64)
    vr_w512 = np.zeros((10, 512), dtype=np.float64)
    vr_s512 = np.zeros((10, 4), dtype=np.float64)
    tail_vr = 512 + 16
    for chi, arr_c in enumerate((h, ah_vr)):
        tl = arr_c[-min(nh, tail_vr) :]
        lt = tl.size
        raw_t = tl[-min(lt, 16) :]
        vr_raw16[chi, : raw_t.size] = raw_t  # stored oldest..newest when <16, circular thereafter
        for v in tl:
            _vr_win_push_nb(vr_w128, 128, vr_s128, 5 * chi + 0, float(v))
            _vr_win_push_nb(vr_w512, 512, vr_s512, 5 * chi + 0, float(v))
        cs_t = np.cumsum(np.r_[0.0, tl])
        for qi, q in enumerate((2, 4, 8, 16)):
            if lt >= q:
                sq_t = cs_t[q:] - cs_t[:-q]
                for sv in sq_t:
                    _vr_win_push_nb(vr_w128, 128, vr_s128, 5 * chi + 1 + qi, float(sv))
                    _vr_win_push_nb(vr_w512, 512, vr_s512, 5 * chi + 1 + qi, float(sv))
            vr_qs8[4 * chi + qi] = float(raw_t[-min(raw_t.size, q) :].sum())
    vr_raw_len = min(min(nh, tail_vr), 16)

    # 8. Evolved8 + Fligner6 + SelfCal5
    evo_ring, evo_ref, evo_phi5, evo_zbuf5, evo_meta = _init_evolved8_and_selfcal_py(h, vr_mean_h, std_h_plain + 1e-12, cfg_x[0])

    hf_flig = h[-min(nh, 2000) :]
    fl_p, fl_ic, fl_co4, _ = _fit_ar_ic_nb(hf_flig, 4, False)
    if fl_p > 0:
        hr_fl = np.empty(hf_flig.size - fl_p, dtype=np.float64)
        for t in range(fl_p, hf_flig.size):
            pred = fl_ic
            for j in range(fl_p):
                pred += fl_co4[j] * hf_flig[t - 1 - j]
            hr_fl[t - fl_p] = hf_flig[t] - pred
    else:
        hr_fl = hf_flig - fl_ic
    fl_valid = 1 if hr_fl.size >= 32 else 0
    fl_med = float(np.median(hr_fl)) if fl_valid else 0.0
    fl_ref = np.sort(np.abs(hr_fl - fl_med)) if fl_valid else np.zeros(1, dtype=np.float64)
    fl_lags4 = np.zeros(4, dtype=np.float64)
    for i in range(fl_p):
        fl_lags4[i] = h[nh - 1 - i]
    fl_ring128 = np.zeros(128, dtype=np.float64)
    fl_pre64 = np.zeros(64, dtype=np.float64)

    # Pack clean scalar state vectors `sc_f64` and `sc_i64`
    sc_f64 = np.zeros(140, dtype=np.float64)
    sc_i64 = np.zeros(40, dtype=np.int64)

    # Innov + GStd scalars [0..19]
    sc_f64[0] = cfg_x[0]  # h_med
    sc_f64[1] = u_scale
    sc_f64[2] = u_lo
    sc_f64[3] = u_hi
    sc_f64[4] = 1.0 / ins_sigma
    sc_f64[5] = gs_om
    sc_f64[6] = gs_al
    sc_f64[7] = gs_be
    sc_f64[8] = g_cur
    sc_f64[9] = prev_e2
    # Deep8 [10..20] -> rmean, rM2, sv_p, sv_n, ku_p, ku_n, sk_p, sk_n, max64, abs64, tail64
    # EWMAVol7 [21..30] -> best_lam, ew_s2, cp, cn, cp2, cn2, s1, s2s, logvar, ks
    sc_f64[21] = best_lam
    sc_f64[22] = ew_s2
    # EV8 [31..46] -> ev_ic, ev_s2, ev_s0, sum_abs, max_abs, s1, s2m, s3, s4
    sc_f64[31] = ev_ic
    sc_f64[32] = ev_s2
    sc_f64[33] = ev_s0
    # GLRVar6 [40..47] -> glr_ic, glr_s0, S[0..4]
    sc_f64[40] = glr_ic
    sc_f64[41] = glr_s0
    # GARCHVar6 [48..58] -> ev_ic, ga_om, ga_al, ga_be, ga_gv, ga_prev_e2, S[0..4]
    sc_f64[48] = ev_ic
    sc_f64[49] = ga_om
    sc_f64[50] = ga_al
    sc_f64[51] = ga_be
    sc_f64[52] = ga_gv
    sc_f64[53] = ga_prev_e2
    # TrimGap x & u [60..69] -> sc_x, hg_x, sum_x, gsum_x, sc_u, hg_u, sum_u, gsum_u
    sc_f64[60] = tg_sc_x
    sc_f64[61] = tg_hg_x
    sc_f64[64] = tg_sc_u
    sc_f64[65] = tg_hg_u
    # MAC + MBD + TP + IDR + BinMode [70..99]
    sc_f64[70] = mac_total
    sc_f64[71] = mbd_band
    sc_f64[72] = mbd_h_mean_run
    sc_f64[73] = mbd_h_entry
    sc_f64[74] = 0.0  # mbd_comp_sum
    sc_f64[75] = tp_dens_vel_h
    sc_f64[76] = tp_dens_acc_h
    sc_f64[77] = tp_last_x
    sc_f64[78] = tp_prev_dx
    sc_f64[79] = tp_prev_vs
    sc_f64[80] = 0.0  # tp_prev_as
    sc_f64[81] = 0.0  # tp_vel_cnt
    sc_f64[82] = 0.0  # tp_acc_cnt
    sc_f64[83] = idr_hratio
    sc_f64[84] = 0.0  # idr_mean
    sc_f64[85] = 0.0  # idr_m2
    sc_f64[86] = bm_h_base
    sc_f64[87] = 0.0  # bm_run_sum
    sc_f64[88] = vr_mean_h
    # Fligner [90..99] -> fl_ic, fl_med, sum_score, raw_cs, raw_max, dc_cs, dc_max, drift
    sc_f64[90] = fl_ic
    sc_f64[91] = fl_med

    sc_i64[0] = 0  # t_on (0-indexed step counter incremented inside step)
    sc_i64[1] = nh
    sc_i64[2] = ins_p
    sc_i64[3] = gs_ok
    sc_i64[4] = n_ref_x
    sc_i64[5] = n_habs_x
    sc_i64[6] = n_ref_u
    sc_i64[7] = n_habs_u
    sc_i64[8] = n_ref_v
    sc_i64[9] = ev_p
    sc_i64[10] = glr_p
    sc_i64[11] = mac_n_pref  # number of valid prefixes in mac_ring65 (<=65)
    sc_i64[12] = mac_n_pref % 65  # mac write ptr
    sc_i64[13] = n_lo
    sc_i64[14] = n_hi
    sc_i64[15] = mbd_cur_run
    sc_i64[16] = 0  # mbd_comp_cnt
    sc_i64[17] = 0  # mbd_entries
    sc_i64[18] = 0  # tp_has_prev_a (0 initially, set to 1 after first step)
    sc_i64[19] = 0  # p2_lo_cnt
    sc_i64[20] = 0  # p2_hi_cnt
    sc_i64[21] = bm_active
    sc_i64[22] = bm_nb
    sc_i64[23] = bm_mode
    sc_i64[24] = bm_prev_dist
    sc_i64[25] = 0  # bm_run_len
    sc_i64[26] = 0  # bm_run_cnt
    sc_i64[27] = vr_raw_len
    sc_i64[28] = vr_raw_len % 16  # vr_raw write ptr
    sc_i64[29] = fl_valid
    sc_i64[30] = fl_p
    sc_i64[31] = int(fl_ref.size)

    # Pack small coefficient/lag arrays cleanly
    ar_mat = np.zeros((8, 10), dtype=np.float64)
    ar_mat[0, :] = ins_phi10
    ar_mat[1, :] = ins_lags10
    ar_mat[2, :4] = ev_co4
    ar_mat[3, :4] = ev_lags4
    ar_mat[4, :] = glr_co10
    ar_mat[5, :] = glr_lags10
    ar_mat[6, :4] = ga_lags4
    ar_mat[7, :4] = fl_co4
    fl_lags_arr = fl_lags4.copy()

    return (
        sc_f64,
        sc_i64,
        cfg_x,
        st_rv_x,
        ring64_x,
        win33_x,
        sh_x,
        ref_sx,
        habs_sx,
        edges11_x,
        hpr10_x,
        cfg_u,
        st_rv_u,
        ring64_u,
        win33_u,
        ref_su,
        habs_su,
        edges11_u,
        hpr10_u,
        ring64_e,
        ring64_v,
        ref_sv,
        ring50_ev,
        ar_mat,
        tg_in_x,
        tg_bc_x,
        tg_bs_x,
        tg_ring_x,
        tg_in_u,
        tg_bc_u,
        tg_bs_u,
        tg_ring_u,
        mac_hrates,
        mac_psigns,
        mac_ring65,
        mac_cross4,
        heap_lo,
        heap_hi,
        p2_lo,
        p2_hi,
        bm_edges10,
        bm_counts11,
        vr_lh8,
        vr_raw16,
        vr_qs8,
        vr_w128,
        vr_s128,
        vr_w512,
        vr_s512,
        evo_ring,
        evo_ref,
        evo_phi5,
        evo_zbuf5,
        evo_meta,
        fl_ref,
        fl_lags_arr,
        fl_ring128,
        fl_pre64,
    )


@njit(cache=True)
def _init_mbd_heaps_nb(h: np.ndarray, band: float, heap_lo: np.ndarray, heap_hi: np.ndarray):
    nh = h.shape[0]
    n_lo = 0
    n_hi = 0
    cur = 0
    r_sum = 0.0
    r_cnt = 0
    for i in range(nh):
        v = h[i]
        med, n_lo, n_hi = _median_stream_push_nb(heap_lo, n_lo, heap_hi, n_hi, v)
        if abs(v - med) <= band:
            cur += 1
        else:
            if cur > 0:
                r_sum += float(cur)
                r_cnt += 1
            cur = 0
    tot_runs = r_cnt + (1 if cur > 0 else 0)
    tot_sum = r_sum + float(cur)
    mean_r = max(tot_sum / float(tot_runs) if tot_runs > 0 else 1.0, 1e-3)
    entry_r = float(tot_runs) / float(max(nh, 1))
    return n_lo, n_hi, cur, mean_r, entry_r


@njit(cache=True)
def _init_binmode_nb(h: np.ndarray, edges10: np.ndarray, nb: int, counts11: np.ndarray):
    nh = h.shape[0]
    ned = nb - 1
    for i in range(nh):
        b = _searchsorted_right(edges10, ned, h[i])
        counts11[b] += 1.0
    rmode = 0
    best_c = counts11[0]
    for b in range(1, nb):
        if counts11[b] > best_c:
            best_c = counts11[b]
            rmode = b

    hc = np.zeros(11, dtype=np.float64)
    pb = _searchsorted_right(edges10, ned, h[0])
    hc[pb] += 1.0
    hm = pb
    pdist = 0
    rlen = 0
    rsum = 0.0
    rcnt = 0
    for i in range(1, nh):
        cb = _searchsorted_right(edges10, ned, h[i])
        dist = abs(cb - hm)
        if dist < pdist:
            rlen += 1
        else:
            if rlen > 0:
                rsum += float(rlen)
                rcnt += 1
            rlen = 0
        pdist = dist
        hc[cb] += 1.0
        bm = 0
        bc_v = hc[0]
        for b in range(1, nb):
            if hc[b] > bc_v:
                bc_v = hc[b]
                bm = b
        hm = bm
    if rlen > 0:
        rsum += float(rlen)
        rcnt += 1
    hbase = rsum / float(rcnt) if rcnt > 0 else 0.0
    last_b = _searchsorted_right(edges10, ned, h[nh - 1])
    return hbase, rmode, abs(last_b - rmode)


def _init_evolved8_and_selfcal_py(h: np.ndarray, m_h: float, sd_h: float, med_h: float):
    """
    Initializes history references & tail ring buffers for the 8 Evolved genes + SelfCal5:
      0: ['innov', 'kurt', 0, 1024, 'sr']
      1: ['innov', 'var',  0, 1024, 'diff']
      2: ['sign',  'vr',   8,  512, 'logratio']
      3: ['diff',  'vr',   8,  128, 'logratio']
      4: ['sign',  'vr',  32, 1024, 'z']
      5: ['innov', 'qhi',  0,  512, 'logratio']
      6: ['sq',    'qhi',  0,  256, 'logratio']
      7: ['innov', 'kurt', 0,  128, 'cusum_up']
    """
    nh = h.size
    # AR(5) on h - m_h for 'innov' base
    evo_phi5 = np.zeros(5, dtype=np.float64)
    evo_zbuf5 = np.zeros(5, dtype=np.float64)
    hh = h - m_h
    if nh > 10:
        X5 = np.column_stack([hh[5 - k - 1 : nh - k - 1] for k in range(5)])
        try:
            phi5, *_ = np.linalg.lstsq(X5, hh[5:], rcond=None)
            if np.isfinite(phi5).all() and np.max(np.abs(phi5)) < 1.5:
                evo_phi5[:] = phi5
        except Exception:
            pass
    for k in range(min(5, nh)):
        evo_zbuf5[k] = hh[nh - 1 - k]  # lag-1 at index 0

    # Construct historical base series: 0=innov, 1=sign, 2=diff, 3=sq, 4=raw_x
    a_innov = np.zeros(nh, dtype=np.float64)
    for t in range(nh):
        pred = 0.0
        for k in range(5):
            if t - 1 - k >= 0:
                pred += evo_phi5[k] * hh[t - 1 - k]
        a_innov[t] = (hh[t] - pred) / sd_h
    a_sign = np.sign(h - med_h)
    a_diff = np.zeros(nh, dtype=np.float64)
    if nh >= 2:
        a_diff[1:] = np.diff(h) / sd_h
    a_sq = (hh / sd_h) ** 2

    ref_n = min(nh, 512)
    th_innov_qhi = float(np.percentile(a_innov[:ref_n], 90.0)) if ref_n >= 5 else 1.28
    th_sq_qhi = float(np.percentile(a_sq[:ref_n], 90.0)) if ref_n >= 5 else 2.70

    def _roll_var(u: np.ndarray, w: int) -> np.ndarray:
        if u.size < w:
            return np.array([float(u.var()) if u.size else 0.0])
        c1 = np.r_[0.0, np.cumsum(u)]
        c2 = np.r_[0.0, np.cumsum(u * u)]
        m = (c1[w:] - c1[:-w]) / float(w)
        return np.maximum((c2[w:] - c2[:-w]) / float(w) - m * m, 0.0)

    def _roll_kurt(u: np.ndarray, w: int) -> np.ndarray:
        if u.size < w:
            return np.array([0.0])
        c1 = np.r_[0.0, np.cumsum(u)]
        u2 = u * u
        c2 = np.r_[0.0, np.cumsum(u2)]
        c3 = np.r_[0.0, np.cumsum(u2 * u)]
        c4 = np.r_[0.0, np.cumsum(u2 * u2)]
        m1 = (c1[w:] - c1[:-w]) / float(w)
        m2 = (c2[w:] - c2[:-w]) / float(w)
        m3 = (c3[w:] - c3[:-w]) / float(w)
        m4 = (c4[w:] - c4[:-w]) / float(w)
        v = np.maximum(m2 - m1 * m1, 1e-18)
        k = (m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * (m1 ** 4)) / (v * v) - 3.0
        return np.clip(k, -50.0, 50.0)

    def _roll_vr(u: np.ndarray, p: int, w: int) -> np.ndarray:
        if u.size < w + p:
            return np.array([1.0])
        cs = np.r_[0.0, np.cumsum(u)]
        sq = cs[p:] - cs[:-p]  # length n - p + 1
        v_sq = _roll_var(sq, w)  # length n - p - w + 2
        v_u = _roll_var(u[p - 1 :], w)  # aligned ending positions
        m_len = min(v_sq.size, v_u.size)
        return v_sq[-m_len:] / (float(p) * v_u[-m_len:] + 1e-12)

    def _roll_qhi(u: np.ndarray, w: int, th: float) -> np.ndarray:
        ind = (u > th).astype(np.float64)
        if ind.size < w:
            return np.array([float(ind.mean()) if ind.size else 0.1])
        c = np.r_[0.0, np.cumsum(ind)]
        return (c[w:] - c[:-w]) / float(w)

    specs = [
        _roll_kurt(a_innov, 1024),
        _roll_var(a_innov, 1024),
        _roll_vr(a_sign, 8, 512),
        _roll_vr(a_diff, 8, 128),
        _roll_vr(a_sign, 32, 1024),
        _roll_qhi(a_innov, 512, th_innov_qhi),
        _roll_qhi(a_sq, 256, th_sq_qhi),
        _roll_kurt(a_innov, 128),
    ]
    # evo_ref[8, 4]: [ref_med, ref_mean, ref_sd, acc]
    evo_ref = np.zeros((8, 4), dtype=np.float64)
    for gi, arr_s in enumerate(specs):
        fin = arr_s[np.isfinite(arr_s)]
        if fin.size == 0:
            fin = np.array([0.0])
        evo_ref[gi, 0] = float(np.median(fin))
        evo_ref[gi, 1] = float(fin.mean())
        evo_ref[gi, 2] = float(fin.std())

    # Ring buffer of size 1060 per channel (5 channels: 0=innov, 1=sign, 2=diff, 3=sq, 4=raw_x)
    CAP_EVO = 1060
    evo_ring = np.zeros((5, CAP_EVO), dtype=np.float64)
    n_tail = min(nh, CAP_EVO)
    for ci, src in enumerate((a_innov, a_sign, a_diff, a_sq, h)):
        evo_ring[ci, :n_tail] = src[-n_tail:]

    # evo_meta[24]:
    # [0]=n_tail, [1]=ptr (n_tail % CAP_EVO), [2]=prev_x, [3]=th_innov_qhi, [4]=th_sq_qhi, [5]=sd_h
    # [6..15]=SelfCal5 (mu_W, sd_W) for W in (16, 32, 64, 128, 256)
    evo_meta = np.zeros(24, dtype=np.float64)
    evo_meta[0] = float(n_tail)
    evo_meta[1] = float(n_tail % CAP_EVO)
    evo_meta[2] = float(h[-1])
    evo_meta[3] = th_innov_qhi
    evo_meta[4] = th_sq_qhi
    evo_meta[5] = sd_h
    for wi, W in enumerate((16, 32, 64, 128, 256)):
        nw = nh // W
        if nw >= 4:
            lv = np.log(np.array([h[i * W : (i + 1) * W].var() for i in range(nw)]) + 1e-9)
            evo_meta[6 + 2 * wi] = float(lv.mean())
            evo_meta[6 + 2 * wi + 1] = float(lv.std() + 1e-3)
        else:
            evo_meta[6 + 2 * wi] = 0.0
            evo_meta[6 + 2 * wi + 1] = 1.0

    return evo_ring, evo_ref, evo_phi5, evo_zbuf5, evo_meta


@njit(cache=True)
def _evo_tail_var_nb(ring: np.ndarray, ch: int, cap: int, ptr: int, ln: int, w: int) -> float:
    use = w if ln >= w else ln
    if use <= 1:
        return 0.0
    s1 = 0.0
    s2 = 0.0
    start = ptr - use
    if start < 0:
        start += cap
    idx = start
    for _ in range(use):
        v = ring[ch, idx]
        s1 += v
        s2 += v * v
        idx += 1
        if idx == cap:
            idx = 0
    m = s1 / float(use)
    vv = s2 / float(use) - m * m
    return vv if vv > 0.0 else 0.0


@njit(cache=True)
def _evo_tail_kurt_nb(ring: np.ndarray, ch: int, cap: int, ptr: int, ln: int, w: int) -> float:
    use = w if ln >= w else ln
    if use <= 3:
        return 0.0
    s1 = s2 = s3 = s4 = 0.0
    start = ptr - use
    if start < 0:
        start += cap
    idx = start
    for _ in range(use):
        v = ring[ch, idx]
        v2 = v * v
        s1 += v
        s2 += v2
        s3 += v2 * v
        s4 += v2 * v2
        idx += 1
        if idx == cap:
            idx = 0
    inv = 1.0 / float(use)
    m1 = s1 * inv
    m2 = s2 * inv
    m3 = s3 * inv
    m4 = s4 * inv
    vv = m2 - m1 * m1
    if vv < 1e-18:
        vv = 1e-18
    k = (m4 - 4.0 * m1 * m3 + 6.0 * m1 * m1 * m2 - 3.0 * m1 * m1 * m1 * m1) / (vv * vv) - 3.0
    if k < -50.0:
        k = -50.0
    elif k > 50.0:
        k = 50.0
    return k


@njit(cache=True)
def _evo_tail_vr_nb(ring: np.ndarray, ch: int, cap: int, ptr: int, ln: int, p: int, w: int) -> float:
    need = w + p - 1
    use = need if ln >= need else ln
    if use <= p + 1:
        return 1.0
    # Reconstruct contiguous tail `use` floats (<= 1055 -> ~0.4 us in @njit!)
    start = ptr - use
    if start < 0:
        start += cap
    idx = start
    qsum = 0.0
    for i in range(p):
        qsum += ring[ch, idx]
        idx += 1
        if idx == cap:
            idx = 0
    n_sq = use - p + 1
    s1_q = qsum
    s2_q = qsum * qsum
    drop_idx = start
    for _ in range(1, n_sq):
        qsum += ring[ch, idx] - ring[ch, drop_idx]
        s1_q += qsum
        s2_q += qsum * qsum
        idx += 1
        if idx == cap:
            idx = 0
        drop_idx += 1
        if drop_idx == cap:
            drop_idx = 0
    mq = s1_q / float(n_sq)
    vq = max(s2_q / float(n_sq) - mq * mq, 0.0)
    vu = _evo_tail_var_nb(ring, ch, cap, ptr, ln, w if ln >= w else ln)
    return vq / (float(p) * vu + 1e-12)


@njit(cache=True)
def _evo_tail_qhi_nb(ring: np.ndarray, ch: int, cap: int, ptr: int, ln: int, w: int, th: float) -> float:
    use = w if ln >= w else ln
    if use <= 0:
        return 0.0
    cnt = 0
    start = ptr - use
    if start < 0:
        start += cap
    idx = start
    for _ in range(use):
        if ring[ch, idx] > th:
            cnt += 1
        idx += 1
        if idx == cap:
            idx = 0
    return float(cnt) / float(use)


@njit(cache=True)
def _evo_contrast_nb(val: float, evo_ref: np.ndarray, gi: int, mode: int) -> float:
    """mode: 0=logratio, 1=z, 2=diff, 3=sr, 4=cusum_up."""
    if mode == 0:
        out = math.log(abs(val) + 1e-9) - math.log(abs(evo_ref[gi, 0]) + 1e-9)
    elif mode == 1:
        out = (val - evo_ref[gi, 1]) / (evo_ref[gi, 2] + 1e-9)
    elif mode == 2:
        out = val - evo_ref[gi, 0]
    else:
        z = (val - evo_ref[gi, 1]) / (evo_ref[gi, 2] + 1e-9)
        if not math.isfinite(z):
            z = 0.0
        elif z > 10.0:
            z = 10.0
        elif z < -10.0:
            z = -10.0
        acc = evo_ref[gi, 3]
        if mode == 3:
            # logaddexp(0.0, acc) + (z - 0.5)
            mx = acc if acc > 0.0 else 0.0
            mn = 0.0 if acc > 0.0 else acc
            acc = mx + math.log1p(math.exp(mn - mx)) + (z - 0.5)
        else:
            acc = acc + z - 0.5
            if acc < 0.0:
                acc = 0.0
        evo_ref[gi, 3] = acc
        out = acc
    return out if math.isfinite(out) else 0.0


@njit(cache=True)
def step_v4001_ortho_numba(
    point: float,
    sc_f64: np.ndarray,
    sc_i64: np.ndarray,
    cfg_x: np.ndarray,
    st_rv_x: np.ndarray,
    ring64_x: np.ndarray,
    win33_x: np.ndarray,
    sh_x: np.ndarray,
    ref_sx: np.ndarray,
    habs_sx: np.ndarray,
    edges11_x: np.ndarray,
    hpr10_x: np.ndarray,
    cfg_u: np.ndarray,
    st_rv_u: np.ndarray,
    ring64_u: np.ndarray,
    win33_u: np.ndarray,
    ref_su: np.ndarray,
    habs_su: np.ndarray,
    edges11_u: np.ndarray,
    hpr10_u: np.ndarray,
    ring64_e: np.ndarray,
    ring64_v: np.ndarray,
    ref_sv: np.ndarray,
    ring50_ev: np.ndarray,
    ar_mat: np.ndarray,
    tg_in_x: np.ndarray,
    tg_bc_x: np.ndarray,
    tg_bs_x: np.ndarray,
    tg_ring_x: np.ndarray,
    tg_in_u: np.ndarray,
    tg_bc_u: np.ndarray,
    tg_bs_u: np.ndarray,
    tg_ring_u: np.ndarray,
    mac_hrates: np.ndarray,
    mac_psigns: np.ndarray,
    mac_ring65: np.ndarray,
    mac_cross4: np.ndarray,
    heap_lo: np.ndarray,
    heap_hi: np.ndarray,
    p2_lo: np.ndarray,
    p2_hi: np.ndarray,
    bm_edges10: np.ndarray,
    bm_counts11: np.ndarray,
    vr_lh8: np.ndarray,
    vr_raw16: np.ndarray,
    vr_qs8: np.ndarray,
    vr_w128: np.ndarray,
    vr_s128: np.ndarray,
    vr_w512: np.ndarray,
    vr_s512: np.ndarray,
    evo_ring: np.ndarray,
    evo_ref: np.ndarray,
    evo_phi5: np.ndarray,
    evo_zbuf5: np.ndarray,
    evo_meta: np.ndarray,
    fl_ref: np.ndarray,
    fl_lags_arr: np.ndarray,
    fl_ring128: np.ndarray,
    fl_pre64: np.ndarray,
    dft_cos: np.ndarray,
    dft_sin: np.ndarray,
    out_row_180: np.ndarray,
):
    """Single-tick `@njit` update populating `out_row_180[0..179]` (`float32`)."""
    t0_idx = int(sc_i64[0])  # 0-indexed online step
    sc_i64[0] = t0_idx + 1
    n_on = t0_idx + 1
    nh = int(sc_i64[1])
    h_med = sc_f64[0]
    xv = point if math.isfinite(point) else h_med

    # ---- [0..42] Block A: RichV4(raw x_t) ----
    _update_rich_v4_nb(
        xv, cfg_x, st_rv_x, ring64_x, ref_sx, int(sc_i64[4]), habs_sx, int(sc_i64[5]),
        edges11_x, hpr10_x, win33_x, dft_cos, dft_sin, out_row_180, 0,
    )

    # ---- InnovStream -> e_t -> GStdStream -> u_t ----
    rk_pit = _searchsorted_right(sh_x, nh, xv)
    uu_pit = float(rk_pit) * sc_f64[1]
    if uu_pit < sc_f64[2]:
        uu_pit = sc_f64[2]
    elif uu_pit > sc_f64[3]:
        uu_pit = sc_f64[3]
    z_pit = _ndtri(uu_pit)
    ins_p = int(sc_i64[2])
    if ins_p > 0:
        pred_z = 0.0
        for j in range(ins_p):
            pred_z += ar_mat[0, j] * ar_mat[1, j]
        resid_z = z_pit - pred_z
        for j in range(ins_p - 1, 0, -1):
            ar_mat[1, j] = ar_mat[1, j - 1]
        ar_mat[1, 0] = z_pit
    else:
        resid_z = z_pit
    et = resid_z * sc_f64[4]
    if not math.isfinite(et):
        et = 0.0

    if int(sc_i64[3]) == 1:
        g_cur = sc_f64[5] + sc_f64[6] * sc_f64[9] + sc_f64[7] * sc_f64[8]
        sc_f64[8] = g_cur
        sc_f64[9] = et * et
        ut = et / math.sqrt(g_cur if g_cur > 1e-12 else 1e-12)
        if not math.isfinite(ut):
            ut = 0.0
    else:
        ut = et

    # ---- [43..85] Block B: RichV4(u_t) ----
    _update_rich_v4_nb(
        ut, cfg_u, st_rv_u, ring64_u, ref_su, int(sc_i64[6]), habs_su, int(sc_i64[7]),
        edges11_u, hpr10_u, win33_u, dft_cos, dft_sin, out_row_180, 43,
    )

    # ---- [86..93] Deep8(e_t) ----
    et2 = et * et
    u2_d = et2 - 1.0
    u3_d = et2 * et
    u4_d = et2 * et2 - 3.0
    sc_f64[12] = max(0.0, sc_f64[12] + u2_d - 0.25)
    sc_f64[13] = max(0.0, sc_f64[13] - u2_d - 0.25)
    sc_f64[14] = max(0.0, sc_f64[14] + u4_d - 2.0)
    sc_f64[15] = max(0.0, sc_f64[15] - u4_d - 2.0)
    sc_f64[16] = max(0.0, sc_f64[16] + u3_d - 1.0)
    sc_f64[17] = max(0.0, sc_f64[17] - u3_d - 1.0)

    del_e = et - sc_f64[10]
    sc_f64[10] += del_e / float(n_on)
    sc_f64[11] += del_e * (et - sc_f64[10])
    e_mean_all = sc_f64[10] * math.sqrt(float(n_on))
    e_var_all = (sc_f64[11] / float(n_on - 1) - 1.0) * math.sqrt(float(n_on)) if n_on >= 2 else 0.0

    ring64_e[t0_idx & 63] = et
    lw_e = n_on if n_on < 64 else 64
    if (n_on <= 8 or (n_on & 3) == 0) and lw_e >= 2:
        mx_a = 0.0
        sm_a = 0.0
        tl_c = 0
        for i in range(lw_e):
            av = abs(ring64_e[(n_on - lw_e + i) & 63])
            sm_a += av
            if av > mx_a:
                mx_a = av
            if av > 2.5:
                tl_c += 1
        sc_f64[18] = mx_a
        sc_f64[19] = sm_a / float(lw_e) - _SQRT_2_OVER_PI
        sc_f64[20] = float(tl_c) / float(lw_e) - _TAIL_25

    out_row_180[86] = np.float32(e_var_all)
    out_row_180[87] = np.float32(e_mean_all)
    out_row_180[88] = np.float32(max(sc_f64[12], sc_f64[13]))
    out_row_180[89] = np.float32(max(sc_f64[14], sc_f64[15]))
    out_row_180[90] = np.float32(max(sc_f64[16], sc_f64[17]))
    out_row_180[91] = np.float32(sc_f64[18])
    out_row_180[92] = np.float32(sc_f64[19])
    out_row_180[93] = np.float32(sc_f64[20])

    # ---- [94..100] EWMAVol7(e_t) ----
    lam_ew = sc_f64[21]
    sig_ew = math.sqrt(sc_f64[22] + 1e-12)
    vt_ew = et / sig_ew
    sc_f64[22] = lam_ew * sc_f64[22] + (1.0 - lam_ew) * et2
    uv2 = vt_ew * vt_ew - 1.0
    sc_f64[23] = max(0.0, sc_f64[23] + uv2 - 0.5)
    sc_f64[24] = max(0.0, sc_f64[24] - uv2 - 0.5)
    sc_f64[25] = max(0.0, sc_f64[25] + uv2 - 0.25)
    sc_f64[26] = max(0.0, sc_f64[26] - uv2 - 0.25)
    sc_f64[27] += vt_ew
    sc_f64[28] += vt_ew * vt_ew
    mv_ew = sc_f64[27] / float(n_on)
    v_var_all = (sc_f64[28] / float(n_on) - mv_ew * mv_ew - 1.0) * math.sqrt(float(n_on)) if n_on >= 2 else 0.0
    ring64_v[t0_idx & 63] = vt_ew
    if (n_on <= 8 or (n_on & 3) == 0) and lw_e >= 2:
        sv1 = 0.0
        sv2 = 0.0
        for i in range(lw_e):
            vv = ring64_v[(n_on - lw_e + i) & 63]
            sv1 += vv
            sv2 += vv * vv
        mv_w = sv1 / float(lw_e)
        sc_f64[29] = math.log(max(sv2 / float(lw_e) - mv_w * mv_w, 0.0) + 1e-12)
    if (n_on & 7) == 0 and lw_e >= 8:
        wv_tmp = np.empty(64, dtype=np.float64)
        wv_s = np.empty(64, dtype=np.float64)
        for i in range(lw_e):
            wv_tmp[i] = ring64_v[(n_on - lw_e + i) & 63]
        _insertion_sort_copy(wv_tmp, lw_e, wv_s)
        sc_f64[30] = _fast_ks_only_sorted_nb(wv_s, lw_e, ref_sv, int(sc_i64[8]))

    out_row_180[94] = np.float32(max(sc_f64[23], sc_f64[24]))
    out_row_180[95] = np.float32(max(sc_f64[25], sc_f64[26]))
    out_row_180[96] = np.float32(v_var_all)
    out_row_180[97] = np.float32(sc_f64[29])
    out_row_180[98] = np.float32(sc_f64[30])
    out_row_180[99] = np.float32(sig_ew)
    out_row_180[100] = np.float32(lam_ew)

    # ---- [101..108] ExtremeValue8(x_t, W=50) ----
    ev_x = point if math.isfinite(point) else 0.0
    ev_p = int(sc_i64[9])
    pred_ev = sc_f64[31]
    for j in range(ev_p):
        pred_ev += ar_mat[2, j] * ar_mat[3, j]
    e_ev = ev_x - pred_ev
    if ev_p > 0:
        for j in range(ev_p - 1, 0, -1):
            ar_mat[3, j] = ar_mat[3, j - 1]
        ar_mat[3, 0] = ev_x
    ae_ev = abs(e_ev)
    sc_f64[34] += ae_ev
    if ae_ev > sc_f64[35]:
        sc_f64[35] = ae_ev
    e_ev2 = e_ev * e_ev
    sc_f64[36] += e_ev
    sc_f64[37] += e_ev2
    sc_f64[38] += e_ev2 * e_ev
    sc_f64[39] += e_ev2 * e_ev2
    ring50_ev[t0_idx % 50] = e_ev
    lw50 = n_on if n_on < 50 else 50
    ev_s0 = sc_f64[33]
    inv_n = 1.0 / float(n_on)
    me_ev = sc_f64[36] * inv_n
    m2_ev = max(sc_f64[37] * inv_n - me_ev * me_ev, 1e-12)
    m4_ev = (
        sc_f64[39] * inv_n
        - 4.0 * me_ev * (sc_f64[38] * inv_n)
        + 6.0 * me_ev * me_ev * (sc_f64[37] * inv_n)
        - 3.0 * me_ev * me_ev * me_ev * me_ev
    )
    kurt_ev = (m4_ev / (m2_ev * m2_ev) - 3.0) if n_on > 4 else 0.0
    s1_50 = 0.0
    s2_50 = 0.0
    mn_50 = 1e30
    mx_50 = -1e30
    amx_50 = 0.0
    tl_50 = 0
    for i in range(lw50):
        vv = ring50_ev[(n_on - lw50 + i) % 50]
        av = abs(vv)
        s1_50 += vv
        s2_50 += vv * vv
        if vv < mn_50:
            mn_50 = vv
        if vv > mx_50:
            mx_50 = vv
        if av > amx_50:
            amx_50 = av
        if av > 2.5:
            tl_50 += 1
    m50 = s1_50 / float(lw50)
    wvar50 = max(s2_50 / float(lw50) - m50 * m50, 0.0) if lw50 > 1 else 0.0
    out_row_180[101] = np.float32(sc_f64[35] / ev_s0)
    out_row_180[102] = np.float32((sc_f64[34] * inv_n) / ev_s0)
    out_row_180[103] = np.float32(min(max(kurt_ev, -1e4), 1e4))
    out_row_180[104] = np.float32((math.sqrt(wvar50) / ev_s0) if lw50 > 2 else 0.0)
    out_row_180[105] = np.float32(amx_50 / ev_s0)
    out_row_180[106] = np.float32(((mx_50 - mn_50) / ev_s0) if lw50 > 1 else 0.0)
    out_row_180[107] = np.float32(math.log(wvar50 / sc_f64[32] + 1e-6) if lw50 > 2 else 0.0)
    out_row_180[108] = np.float32(float(tl_50) / float(lw50))

    # ---- [109..114] GLRVar6(x_t) & [115..120] GARCHVar6(x_t) ----
    glr_p = int(sc_i64[10])
    pred_glr = sc_f64[40]
    for j in range(glr_p):
        pred_glr += ar_mat[4, j] * ar_mat[5, j]
    u_glr = (xv - pred_glr) / sc_f64[41]
    if glr_p > 0:
        for j in range(glr_p - 1, 0, -1):
            ar_mat[5, j] = ar_mat[5, j - 1]
        ar_mat[5, 0] = xv
    u_glr2 = u_glr * u_glr
    r_grid = (0.5, 0.7, 1.5, 2.0, 3.0)
    mx_glr = 0.0
    for ri in range(5):
        rv = r_grid[ri]
        cv = -0.5 * math.log(rv) + 0.5 * (1.0 - 1.0 / rv) * u_glr2
        sv = sc_f64[42 + ri] + cv
        if sv < 0.0:
            sv = 0.0
        sc_f64[42 + ri] = sv
        if sv > mx_glr:
            mx_glr = sv
        out_row_180[109 + ri] = np.float32(math.log1p(sv))
    out_row_180[114] = np.float32(math.log1p(mx_glr))

    pred_ga = sc_f64[48]
    for j in range(ev_p):
        pred_ga += ar_mat[2, j] * ar_mat[6, j]
    e_ga = xv - pred_ga
    if ev_p > 0:
        for j in range(ev_p - 1, 0, -1):
            ar_mat[6, j] = ar_mat[6, j - 1]
        ar_mat[6, 0] = xv
    gv_ga = sc_f64[49] + sc_f64[50] * sc_f64[53] + sc_f64[51] * sc_f64[52]
    sc_f64[52] = gv_ga
    sc_f64[53] = e_ga * e_ga
    u_ga = e_ga / math.sqrt(gv_ga if gv_ga > 1e-9 else 1e-9)
    u_ga2 = u_ga * u_ga
    mx_ga = 0.0
    for ri in range(5):
        rv = r_grid[ri]
        cv = -0.5 * math.log(rv) + 0.5 * (1.0 - 1.0 / rv) * u_ga2
        sv = sc_f64[54 + ri] + cv
        if sv < 0.0:
            sv = 0.0
        sc_f64[54 + ri] = sv
        if sv > mx_ga:
            mx_ga = sv
        out_row_180[115 + ri] = np.float32(math.log1p(sv))
    out_row_180[120] = np.float32(math.log1p(mx_ga))

    # ---- [121..124] TrimGap4(x_t) & [165..168] TrimGap4(u_t) ----
    tf = float(n_on)
    # x TrimGap
    xv_tg = point if math.isfinite(point) else 0.0
    sc_f64[62] += xv_tg
    cm_x = sc_f64[62] / tf
    bx_tg = _searchsorted_right(tg_in_x, 15, xv_tg)
    tg_bc_x[bx_tg] += 1.0
    tg_bs_x[bx_tg] += xv_tg
    gap_m_x = cm_x - _trim_mean_bins_nb(tg_bc_x, tg_bs_x, tf, 0.2)
    gap_d_x = cm_x - _trim_mean_bins_nb(tg_bc_x, tg_bs_x, tf, 0.5)
    sc_f64[63] += gap_m_x
    tg_ring_x[t0_idx & 63] = gap_m_x
    nwin_tg = n_on if n_on < 64 else 64
    sm_tgx = 0.0
    for i in range(nwin_tg):
        sm_tgx += tg_ring_x[i]
    gr_x = sm_tgx / float(nwin_tg) - sc_f64[63] / tf
    sx_tg = sc_f64[60]
    if n_on >= 8:
        out_row_180[121] = np.float32(min(max((gap_m_x - sc_f64[61]) / sx_tg, -20.0), 20.0))
        out_row_180[122] = np.float32(min(max(gap_d_x / sx_tg, -20.0), 20.0))
        out_row_180[123] = np.float32(min(max(gap_m_x / sx_tg, -20.0), 20.0))
        out_row_180[124] = np.float32(min(max(gr_x / sx_tg, -20.0), 20.0) if n_on >= 64 else 0.0)
    else:
        out_row_180[121] = out_row_180[122] = out_row_180[123] = out_row_180[124] = 0.0

    # u TrimGap
    sc_f64[66] += ut
    cm_u = sc_f64[66] / tf
    bu_tg = _searchsorted_right(tg_in_u, 15, ut)
    tg_bc_u[bu_tg] += 1.0
    tg_bs_u[bu_tg] += ut
    gap_m_u = cm_u - _trim_mean_bins_nb(tg_bc_u, tg_bs_u, tf, 0.2)
    gap_d_u = cm_u - _trim_mean_bins_nb(tg_bc_u, tg_bs_u, tf, 0.5)
    sc_f64[67] += gap_m_u
    tg_ring_u[t0_idx & 63] = gap_m_u
    sm_tgu = 0.0
    for i in range(nwin_tg):
        sm_tgu += tg_ring_u[i]
    gr_u = sm_tgu / float(nwin_tg) - sc_f64[67] / tf
    su_tg = sc_f64[64]
    if n_on >= 8:
        out_row_180[165] = np.float32(min(max((gap_m_u - sc_f64[65]) / su_tg, -20.0), 20.0))
        out_row_180[166] = np.float32(min(max(gap_d_u / su_tg, -20.0), 20.0))
        out_row_180[167] = np.float32(min(max(gap_m_u / su_tg, -20.0), 20.0))
        out_row_180[168] = np.float32(min(max(gr_u / su_tg, -20.0), 20.0) if n_on >= 64 else 0.0)
    else:
        out_row_180[165] = out_row_180[166] = out_row_180[167] = out_row_180[168] = 0.0

    # ---- [125..140] Compound16 ----
    # MACXRate4 [125..128]
    n_tot_mac = nh + n_on
    sc_f64[70] += xv
    mac_tot = sc_f64[70]
    m_ptr = int(sc_i64[12])
    m_npref = int(sc_i64[11])
    mac_ring65[m_ptr] = mac_tot
    last_p = m_ptr
    m_ptr += 1
    if m_ptr == 65:
        m_ptr = 0
    if m_npref < 65:
        m_npref += 1
    sc_i64[11] = m_npref
    sc_i64[12] = m_ptr
    avail_mac = m_npref - 1
    first_p = m_ptr if m_npref == 65 else 0
    mac_ws = (4, 8, 16, 32, 64)
    mac_means = np.empty(5, dtype=np.float64)
    for wi in range(5):
        wm = mac_ws[wi]
        cnt_m = wm if wm < n_tot_mac else n_tot_mac
        if cnt_m <= avail_mac:
            p_back = last_p - cnt_m
            if p_back < 0:
                p_back += 65
            rsum = mac_tot - mac_ring65[p_back]
        else:
            rsum = mac_tot - mac_ring65[first_p]
        mac_means[wi] = rsum / float(cnt_m)
    for ci in range(4):
        diff_m = mac_means[ci] - mac_means[ci + 1]
        sg = 1.0 if diff_m > 0.0 else (-1.0 if diff_m < 0.0 else 0.0)
        if sg * mac_psigns[ci] < 0.0:
            mac_cross4[ci] += 1.0
        mac_psigns[ci] = sg
        orate = mac_cross4[ci] / tf
        contr = (orate - mac_hrates[ci]) if n_on >= mac_ws[ci] else 0.0
        out_row_180[125 + ci] = np.float32(math.tanh(contr * 6.0) * 3.0)

    # MBDDwell3 [129..131]
    med_mbd, n_lo_n, n_hi_n = _median_stream_push_nb(heap_lo, int(sc_i64[13]), heap_hi, int(sc_i64[14]), xv)
    sc_i64[13] = n_lo_n
    sc_i64[14] = n_hi_n
    c_run = int(sc_i64[15])
    c_cnt = int(sc_i64[16])
    c_ent = int(sc_i64[17])
    if abs(xv - med_mbd) <= sc_f64[71]:
        c_run += 1
    else:
        if c_run > 0:
            sc_f64[74] += float(c_run)
            c_cnt += 1
            c_ent += 1
        c_run = 0
    sc_i64[15] = c_run
    sc_i64[16] = c_cnt
    sc_i64[17] = c_ent
    if t0_idx >= 5:
        omean_r = (sc_f64[74] / float(c_cnt)) if c_cnt > 0 else (float(c_run) if c_run > 0 else 1.0)
        if omean_r < 1e-3:
            omean_r = 1e-3
        hm_r = sc_f64[72]
        out_row_180[129] = np.float32(min(max(omean_r / hm_r, 0.0), 20.0))
        out_row_180[130] = np.float32(min(max(float(c_run) / hm_r, 0.0), 20.0))
        out_row_180[131] = np.float32(min(max((float(c_ent) / tf) / max(sc_f64[73], 1e-6), 0.0), 20.0))
    else:
        out_row_180[129] = out_row_180[130] = out_row_180[131] = 0.0

    # TPOrderDensity2 [132..133] (gated t0_idx >= 64)
    dx_tp = xv - sc_f64[77]
    vs_tp = 1.0 if dx_tp > 0.0 else (-1.0 if dx_tp < 0.0 else 0.0)
    if vs_tp != sc_f64[79] and vs_tp != 0.0 and sc_f64[79] != 0.0:
        sc_f64[81] += 1.0
    ddx_tp = dx_tp - sc_f64[78]
    as_tp = 1.0 if ddx_tp > 0.0 else (-1.0 if ddx_tp < 0.0 else 0.0)
    if int(sc_i64[18]) == 1 and as_tp != sc_f64[80] and as_tp != 0.0 and sc_f64[80] != 0.0:
        sc_f64[82] += 1.0
    sc_f64[77] = xv
    sc_f64[78] = dx_tp
    sc_f64[79] = vs_tp
    sc_f64[80] = as_tp
    sc_i64[18] = 1
    if t0_idx >= 64:
        dvo = sc_f64[81] / tf
        dao = sc_f64[82] / float(max(t0_idx, 1))
        ca_tp = math.log((dvo + 1e-6) / (sc_f64[75] + 1e-6))
        cb_tp = math.log((dao + 1e-6) / (sc_f64[76] + 1e-6))
        out_row_180[132] = np.float32(min(max(ca_tp, -20.0), 20.0))
        out_row_180[133] = np.float32(min(max(cb_tp, -20.0), 20.0))
    else:
        out_row_180[132] = out_row_180[133] = 0.0

    # IDRStdRatioP2_3 [134..136] (gated n_on > 64)
    sc_i64[19] = _p2_update_nb(p2_lo, int(sc_i64[19]), xv_tg)
    sc_i64[20] = _p2_update_nb(p2_hi, int(sc_i64[20]), xv_tg)
    del_idr = xv_tg - sc_f64[84]
    sc_f64[84] += del_idr / tf
    sc_f64[85] += del_idr * (xv_tg - sc_f64[84])
    if n_on > 64:
        sd_idr = math.sqrt(max(sc_f64[85] / tf, 0.0))
        q10_i = _p2_quantile_nb(p2_lo, int(sc_i64[19]))
        q90_i = _p2_quantile_nb(p2_hi, int(sc_i64[20]))
        orat = min(max((q90_i - q10_i) / (sd_idr + 1e-8), 0.0), 10.0)
        hrat = sc_f64[83]
        out_row_180[134] = np.float32(orat)
        out_row_180[135] = np.float32(min(max(orat - hrat, -10.0), 10.0))
        out_row_180[136] = np.float32(min(max(math.log((orat + 1e-8) / (hrat + 1e-8)), -5.0, 5.0), 5.0))
    else:
        out_row_180[134] = out_row_180[135] = out_row_180[136] = 0.0

    # BinModeConvStreak4 [137..140]
    if int(sc_i64[21]) == 1:
        bm_nb = int(sc_i64[22])
        cb_bm = _searchsorted_right(bm_edges10, bm_nb - 1, xv)
        dist_bm = abs(cb_bm - int(sc_i64[23]))
        rlen_bm = int(sc_i64[25])
        rcnt_bm = int(sc_i64[26])
        if dist_bm < int(sc_i64[24]):
            rlen_bm += 1
        else:
            if rlen_bm > 0:
                sc_f64[87] += float(rlen_bm)
                rcnt_bm += 1
            rlen_bm = 0
        sc_i64[24] = dist_bm
        sc_i64[25] = rlen_bm
        sc_i64[26] = rcnt_bm
        bm_counts11[cb_bm] += 1.0
        best_b = 0
        best_cv = bm_counts11[0]
        for b in range(1, bm_nb):
            if bm_counts11[b] > best_cv:
                best_cv = bm_counts11[b]
                best_b = b
        sc_i64[23] = best_b
        den_bm = rcnt_bm + (1 if rlen_bm > 0 else 0)
        mrun_bm = (sc_f64[87] + float(rlen_bm)) / float(den_bm) if den_bm > 0 else 0.0
        hb_bm = sc_f64[86]
        out_row_180[137] = np.float32(min(max(mrun_bm, 0.0), 20.0))
        out_row_180[138] = np.float32(min(max(float(rlen_bm), 0.0), 20.0))
        out_row_180[139] = np.float32(min(max(mrun_bm - hb_bm, -20.0), 20.0))
        out_row_180[140] = np.float32(min(max(mrun_bm / (hb_bm + 1e-6), 0.0), 20.0))
    else:
        out_row_180[137] = out_row_180[138] = out_row_180[139] = out_row_180[140] = 0.0

    # ---- [141..156] VrStream16(x_t and |x_t - mean_h|) ----
    vr_len = int(sc_i64[27])
    vr_ptr = int(sc_i64[28])
    v_ch0 = xv
    v_ch1 = abs(xv - sc_f64[88])
    qs_tup = (2, 4, 8, 16)
    for chi in range(2):
        vc = v_ch0 if chi == 0 else v_ch1
        for qi in range(4):
            q = qs_tup[qi]
            if vr_len >= q:
                # newest is at (vr_ptr - 1) & 15, k-th back is (vr_ptr - q) & 15
                drop_p = (vr_ptr - q) & 15 if vr_len == 16 else (vr_len - q)
                drop_v = vr_raw16[chi, drop_p]
            else:
                drop_v = 0.0
            vr_qs8[4 * chi + qi] += vc - drop_v
        vr_raw16[chi, vr_ptr] = vc
        _vr_win_push_nb(vr_w128, 128, vr_s128, 5 * chi + 0, vc)
        _vr_win_push_nb(vr_w512, 512, vr_s512, 5 * chi + 0, vc)
        for qi in range(4):
            qsv = vr_qs8[4 * chi + qi]
            _vr_win_push_nb(vr_w128, 128, vr_s128, 5 * chi + 1 + qi, qsv)
            _vr_win_push_nb(vr_w512, 512, vr_s512, 5 * chi + 1 + qi, qsv)
    if vr_len < 16:
        vr_len += 1
    vr_ptr = (vr_ptr + 1) & 15
    sc_i64[27] = vr_len
    sc_i64[28] = vr_ptr

    if (n_on & 2047) == 0:
        for chi in range(2):
            for qi in range(4):
                q = qs_tup[qi]
                sm_q = 0.0
                for k in range(1, q + 1):
                    if vr_len >= k:
                        p_k = (vr_ptr - k) & 15 if vr_len == 16 else (vr_len - k)
                        sm_q += vr_raw16[chi, p_k]
                vr_qs8[4 * chi + qi] = sm_q
        for r in range(10):
            _vr_win_resync_nb(vr_w128, vr_s128, r)
            _vr_win_resync_nb(vr_w512, vr_s512, r)

    out_k = 141
    for chi in range(2):
        v1_128 = _vr_win_var_nb(vr_s128, 5 * chi + 0)
        v1_512 = _vr_win_var_nb(vr_s512, 5 * chi + 0)
        for qi in range(4):
            qf = float(qs_tup[qi])
            lh_v = vr_lh8[4 * chi + qi]
            vq_128 = _vr_win_var_nb(vr_s128, 5 * chi + 1 + qi)
            vq_512 = _vr_win_var_nb(vr_s512, 5 * chi + 1 + qi)
            out_row_180[out_k] = np.float32(math.log(vq_128 / (qf * v1_128 + 1e-12) + 1e-9) - lh_v)
            out_row_180[out_k + 1] = np.float32(math.log(vq_512 / (qf * v1_512 + 1e-12) + 1e-9) - lh_v)
            out_k += 2

    # ---- [157..164] Evolved8 + [175..179] SelfCal5 ----
    CAP_EVO = 1060
    sd_evo = evo_meta[5]
    z_evo = xv - sc_f64[88]
    pred_evo = 0.0
    for k in range(5):
        pred_evo += evo_phi5[k] * evo_zbuf5[k]
    for k in range(4, 0, -1):
        evo_zbuf5[k] = evo_zbuf5[k - 1]
    evo_zbuf5[0] = z_evo
    b_innov = (z_evo - pred_evo) / sd_evo
    b_sign = 1.0 if (xv - h_med) > 0.0 else (-1.0 if (xv - h_med) < 0.0 else 0.0)
    b_diff = (xv - evo_meta[2]) / sd_evo
    evo_meta[2] = xv
    b_sq = (z_evo / sd_evo) ** 2

    e_ln = int(evo_meta[0])
    e_ptr = int(evo_meta[1])
    evo_ring[0, e_ptr] = b_innov
    evo_ring[1, e_ptr] = b_sign
    evo_ring[2, e_ptr] = b_diff
    evo_ring[3, e_ptr] = b_sq
    evo_ring[4, e_ptr] = xv
    e_ptr += 1
    if e_ptr == CAP_EVO:
        e_ptr = 0
    if e_ln < CAP_EVO:
        e_ln += 1
    evo_meta[0] = float(e_ln)
    evo_meta[1] = float(e_ptr)

    v_g0 = _evo_tail_kurt_nb(evo_ring, 0, CAP_EVO, e_ptr, e_ln, 1024)
    v_g1 = _evo_tail_var_nb(evo_ring, 0, CAP_EVO, e_ptr, e_ln, 1024)
    v_g2 = _evo_tail_vr_nb(evo_ring, 1, CAP_EVO, e_ptr, e_ln, 8, 512)
    v_g3 = _evo_tail_vr_nb(evo_ring, 2, CAP_EVO, e_ptr, e_ln, 8, 128)
    v_g4 = _evo_tail_vr_nb(evo_ring, 1, CAP_EVO, e_ptr, e_ln, 32, 1024)
    v_g5 = _evo_tail_qhi_nb(evo_ring, 0, CAP_EVO, e_ptr, e_ln, 512, evo_meta[3])
    v_g6 = _evo_tail_qhi_nb(evo_ring, 3, CAP_EVO, e_ptr, e_ln, 256, evo_meta[4])
    v_g7 = _evo_tail_kurt_nb(evo_ring, 0, CAP_EVO, e_ptr, e_ln, 128)

    out_row_180[157] = np.float32(_evo_contrast_nb(v_g0, evo_ref, 0, 3))  # sr
    out_row_180[158] = np.float32(_evo_contrast_nb(v_g1, evo_ref, 1, 2))  # diff
    out_row_180[159] = np.float32(_evo_contrast_nb(v_g2, evo_ref, 2, 0))  # logratio
    out_row_180[160] = np.float32(_evo_contrast_nb(v_g3, evo_ref, 3, 0))  # logratio
    out_row_180[161] = np.float32(_evo_contrast_nb(v_g4, evo_ref, 4, 1))  # z
    out_row_180[162] = np.float32(_evo_contrast_nb(v_g5, evo_ref, 5, 0))  # logratio
    out_row_180[163] = np.float32(_evo_contrast_nb(v_g6, evo_ref, 6, 0))  # logratio
    out_row_180[164] = np.float32(_evo_contrast_nb(v_g7, evo_ref, 7, 4))  # cusum_up

    sc_ws = (16, 32, 64, 128, 256)
    for wi in range(5):
        vw = _evo_tail_var_nb(evo_ring, 4, CAP_EVO, e_ptr, e_ln, sc_ws[wi])
        zw = (math.log(vw + 1e-9) - evo_meta[6 + 2 * wi]) / evo_meta[6 + 2 * wi + 1]
        out_row_180[175 + wi] = np.float32(min(max(zw, -8.0), 8.0))

    # ---- [169..174] Fligner6(x_t) ----
    if int(sc_i64[29]) == 1:
        fl_p = int(sc_i64[30])
        pred_fl = sc_f64[90]
        for j in range(fl_p):
            pred_fl += ar_mat[7, j] * fl_lags_arr[j]
        if fl_p > 0:
            for j in range(fl_p - 1, 0, -1):
                fl_lags_arr[j] = fl_lags_arr[j - 1]
            fl_lags_arr[0] = xv
        d_fl = abs(xv - pred_fl - sc_f64[91])
        nfl = int(sc_i64[31])
        q_fl = float(_searchsorted_right(fl_ref, nfl, d_fl)) / float(nfl + 1)
        if q_fl < 1e-6:
            q_fl = 1e-6
        elif q_fl > 1.0 - 1e-6:
            q_fl = 1.0 - 1e-6
        a_fl = (_ndtri(0.5 + 0.5 * q_fl) - _FLIG_A0_MU) / _FLIG_A0_SD
        sc_f64[92] += a_fl
        fl_ring128[t0_idx & 127] = a_fl
        lw_fl = n_on if n_on < 128 else 128
        sm_flw = 0.0
        for i in range(lw_fl):
            sm_flw += fl_ring128[i]
        z_fl = sc_f64[92] / math.sqrt(tf)
        zw_fl = sm_flw / math.sqrt(float(lw_fl))
        sc_f64[93] = max(0.0, sc_f64[93] + a_fl)
        if sc_f64[93] > sc_f64[94]:
            sc_f64[94] = sc_f64[93]

        if n_on <= 64:
            fl_pre64[n_on - 1] = a_fl
            sm_p = 0.0
            for i in range(n_on):
                sm_p += fl_pre64[i]
            dr_fl = sm_p / tf
            cs_fl = 0.0
            mx_fl = 0.0
            for i in range(n_on):
                cs_fl = max(0.0, cs_fl + fl_pre64[i] - dr_fl)
                if cs_fl > mx_fl:
                    mx_fl = cs_fl
            sc_f64[95] = cs_fl
            sc_f64[96] = mx_fl
            if n_on == 64:
                sc_f64[97] = dr_fl
        else:
            sc_f64[95] = max(0.0, sc_f64[95] + a_fl - sc_f64[97])
            if sc_f64[95] > sc_f64[96]:
                sc_f64[96] = sc_f64[95]

        out_row_180[169] = np.float32(z_fl)
        out_row_180[170] = np.float32(zw_fl)
        out_row_180[171] = np.float32(math.log1p(sc_f64[93]))
        out_row_180[172] = np.float32(math.log1p(sc_f64[94]))
        out_row_180[173] = np.float32(math.log1p(sc_f64[95]))
        out_row_180[174] = np.float32(math.log1p(sc_f64[96]))
    else:
        for j in range(6):
            out_row_180[169 + j] = 0.0

    # Final safety guard: ensure 100% finite float32 output
    for j in range(N_ORTHO_COLS):
        if not math.isfinite(out_row_180[j]):
            out_row_180[j] = 0.0


@njit(cache=True)
def _loop_extract_series_180_nb(
    xo: np.ndarray,
    sc_f64: np.ndarray,
    sc_i64: np.ndarray,
    cfg_x: np.ndarray,
    st_rv_x: np.ndarray,
    ring64_x: np.ndarray,
    win33_x: np.ndarray,
    sh_x: np.ndarray,
    ref_sx: np.ndarray,
    habs_sx: np.ndarray,
    edges11_x: np.ndarray,
    hpr10_x: np.ndarray,
    cfg_u: np.ndarray,
    st_rv_u: np.ndarray,
    ring64_u: np.ndarray,
    win33_u: np.ndarray,
    ref_su: np.ndarray,
    habs_su: np.ndarray,
    edges11_u: np.ndarray,
    hpr10_u: np.ndarray,
    ring64_e: np.ndarray,
    ring64_v: np.ndarray,
    ref_sv: np.ndarray,
    ring50_ev: np.ndarray,
    ar_mat: np.ndarray,
    tg_in_x: np.ndarray,
    tg_bc_x: np.ndarray,
    tg_bs_x: np.ndarray,
    tg_ring_x: np.ndarray,
    tg_in_u: np.ndarray,
    tg_bc_u: np.ndarray,
    tg_bs_u: np.ndarray,
    tg_ring_u: np.ndarray,
    mac_hrates: np.ndarray,
    mac_psigns: np.ndarray,
    mac_ring65: np.ndarray,
    mac_cross4: np.ndarray,
    heap_lo: np.ndarray,
    heap_hi: np.ndarray,
    p2_lo: np.ndarray,
    p2_hi: np.ndarray,
    bm_edges10: np.ndarray,
    bm_counts11: np.ndarray,
    vr_lh8: np.ndarray,
    vr_raw16: np.ndarray,
    vr_qs8: np.ndarray,
    vr_w128: np.ndarray,
    vr_s128: np.ndarray,
    vr_w512: np.ndarray,
    vr_s512: np.ndarray,
    evo_ring: np.ndarray,
    evo_ref: np.ndarray,
    evo_phi5: np.ndarray,
    evo_zbuf5: np.ndarray,
    evo_meta: np.ndarray,
    fl_ref: np.ndarray,
    fl_lags_arr: np.ndarray,
    fl_ring128: np.ndarray,
    fl_pre64: np.ndarray,
    dft_cos: np.ndarray,
    dft_sin: np.ndarray,
    out_mat: np.ndarray,
):
    L = xo.shape[0]
    for t in range(L):
        step_v4001_ortho_numba(
            xo[t],
            sc_f64, sc_i64,
            cfg_x, st_rv_x, ring64_x, win33_x, sh_x, ref_sx, habs_sx, edges11_x, hpr10_x,
            cfg_u, st_rv_u, ring64_u, win33_u, ref_su, habs_su, edges11_u, hpr10_u,
            ring64_e, ring64_v, ref_sv, ring50_ev, ar_mat,
            tg_in_x, tg_bc_x, tg_bs_x, tg_ring_x,
            tg_in_u, tg_bc_u, tg_bs_u, tg_ring_u,
            mac_hrates, mac_psigns, mac_ring65, mac_cross4,
            heap_lo, heap_hi, p2_lo, p2_hi, bm_edges10, bm_counts11,
            vr_lh8, vr_raw16, vr_qs8, vr_w128, vr_s128, vr_w512, vr_s512,
            evo_ring, evo_ref, evo_phi5, evo_zbuf5, evo_meta,
            fl_ref, fl_lags_arr, fl_ring128, fl_pre64,
            dft_cos, dft_sin, out_mat[t],
        )


def extract_series_ortho_180(x_historical, x_online) -> np.ndarray:
    """
    Batch extractor returning `(L, 180)` `float32` matrix that is 100.000000% bit-identical
    to `V4001OrthoStream(x_historical).step(v)` at every tick `t = 0..L-1`.
    """
    xo = np.asarray(x_online, dtype=np.float64).ravel()
    L = int(xo.size)
    if L == 0:
        return np.zeros((0, N_ORTHO_COLS), dtype=np.float32)
    st = init_v4001_ortho_state(x_historical, expected_online_cap=L + 32)
    out = np.empty((L, N_ORTHO_COLS), dtype=np.float32)
    _loop_extract_series_180_nb(xo, *st, _DFT_COS, _DFT_SIN, out)
    return out


class V4001OrthoStream:
    """
    Single-tick streaming wrapper around `step_v4001_ortho_numba` with automatic heap capacity doubling
    so arbitrarily long online streams (`L > 50,000`) never exceed heap bounds.
    """

    __slots__ = ("_st", "row_180", "histcal_9")

    def __init__(self, x_historical):
        h_arr = np.asarray(x_historical, dtype=np.float64).ravel()
        h_fin = h_arr[np.isfinite(h_arr)]
        self.histcal_9 = compute_histcal9_nb(h_fin if h_fin.size >= 4 else np.zeros(8, dtype=np.float64))
        self._st = list(init_v4001_ortho_state(x_historical, expected_online_cap=4096))
        self.row_180 = np.zeros(N_ORTHO_COLS, dtype=np.float32)

    def step(self, point: float) -> np.ndarray:
        sc_i64 = self._st[1]
        heap_lo = self._st[36]
        if int(sc_i64[13]) + int(sc_i64[14]) + 4 >= heap_lo.shape[0]:
            new_cap = heap_lo.shape[0] * 2
            new_lo = np.empty(new_cap, dtype=np.float64)
            new_hi = np.empty(new_cap, dtype=np.float64)
            new_lo[: heap_lo.shape[0]] = heap_lo
            new_hi[: self._st[37].shape[0]] = self._st[37]
            self._st[36] = new_lo
            self._st[37] = new_hi
        step_v4001_ortho_numba(float(point), *self._st, _DFT_COS, _DFT_SIN, self.row_180)
        return self.row_180


# Clean aliases matching Section 4.2 notation
N_QP_CHANNELS = N_ORTHO_COLS
extract_series_qp_180 = extract_series_ortho_180
