"""
Stochastic-Process Structural-Causal Prior Generator for `BreakPFN`
(`scratch/breakpfn/synth_prior.py`):
  Generates diverse synthetic streams `(xh, xo, tau, dgp_family)` matching the sub-asymptotic SNR
  regime of real-world structural breaks (`50%` null `tau = -1`, `50%` break `tau >= 0`):
    - Family 0: Sub-asymptotic `AR(2)` Mean / Scale shift (`|d_mu| in [0.08, 0.65]`, `|log(s1/s0)| in [0.08, 0.55]`).
    - Family 1: `GARCH(1, 1)` Volatility-clustering / persistence regime shift.
    - Family 2: Iso-Moment (`mean=0, var=1` preserved!) Spectral / Autocorrelation root flip.
    - Family 3: Iso-Moment Heavy-Tailed (`Student-t` / Asymmetric bimodal mixture) tail-copula shift.
    - Family 4: Multi-Modal **Hard-Negative Nulls** (`2-state Markov regime-switching` & quasi-periodic streams
                present in BOTH `xh` and `xo` with `tau = -1`, training `BreakPFN`'s 16-prototype memory bank
                to suppress multi-regime false alarms!).
    - Family 5: Gradual Drift / Ramp structural breaks (`20..120` tick transition width).
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit


@njit(cache=True)
def _sim_ar2_segment_nb(eps: np.ndarray, a1: float, a2: float, mu: float, scale: float) -> np.ndarray:
    n = eps.shape[0]
    y = np.empty(n, dtype=np.float64)
    # Approximate stationary variance normalization for AR(2)
    denom = (1.0 + a2) * ((1.0 - a2) ** 2 - a1 * a1)
    var_ar = (1.0 - a2) / max(denom, 0.08) if denom > 0.05 else 1.0
    s_eff = scale / math.sqrt(max(var_ar, 0.1))
    y0 = 0.0
    y1 = 0.0
    for i in range(n):
        yt = a1 * y1 + a2 * y0 + s_eff * eps[i]
        if yt > 25.0:
            yt = 25.0
        elif yt < -25.0:
            yt = -25.0
        y[i] = mu + yt
        y0 = y1
        y1 = yt
    return y


@njit(cache=True)
def _sim_garch11_nb(z: np.ndarray, omega0: float, al0: float, be0: float, omega1: float, al1: float, be1: float, brk_idx: int) -> np.ndarray:
    n = z.shape[0]
    y = np.empty(n, dtype=np.float64)
    h = omega0 / max(1.0 - al0 - be0, 0.05)
    prev_y = 0.0
    for i in range(n):
        if i < brk_idx:
            h = omega0 + al0 * (prev_y * prev_y) + be0 * h
        else:
            h = omega1 + al1 * (prev_y * prev_y) + be1 * h
        h = min(max(h, 1e-4), 25.0)
        yt = math.sqrt(h) * z[i]
        y[i] = yt
        prev_y = yt
    return y


@njit(cache=True)
def _sim_markov2_null_nb(z: np.ndarray, u_sw: np.ndarray, p01: float, p10: float, mu1: float, s1: float, a_r0: float, a_r1: float) -> np.ndarray:
    """Stationary 2-state Markov-switching AR(1) NULL (`tau = -1`): switches regimes throughout history AND online!"""
    n = z.shape[0]
    y = np.empty(n, dtype=np.float64)
    st = 0
    prev = 0.0
    for i in range(n):
        if st == 0:
            if u_sw[i] < p01:
                st = 1
        else:
            if u_sw[i] < p10:
                st = 0
        if st == 0:
            cur = a_r0 * prev + z[i]
            y[i] = cur
        else:
            cur = a_r1 * prev + s1 * z[i]
            y[i] = mu1 + cur
        prev = min(max(cur, -20.0), 20.0)
    return y


def generate_single_pfn_prior_series(seed: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Generates one synthetic `(xh, xo, tau, fam)` sample deterministically from `seed`."""
    rng = np.random.default_rng(seed)
    H = int(rng.integers(600, 2600))
    L = int(rng.integers(220, 780))
    burn = 128
    tot = burn + H + L

    is_break = bool((seed & 1) == 1)
    fam = int(rng.integers(0, 6))
    if fam == 4:
        # Family 4 is specifically enriched with multi-regime hard-negative nulls (75% null, 25% break)
        is_break = bool(rng.random() < 0.25)

    tau = int(rng.integers(4, max(L - 12, 8))) if is_break else -1
    brk_g = (burn + H + tau) if tau >= 0 else (tot + 100)

    if fam == 0:
        # Sub-asymptotic AR(2) mean / scale shift (heavy-tail Student-t or Gaussian innovations)
        a1 = float(rng.uniform(-0.75, 0.85))
        a2 = float(rng.uniform(-0.35, min(0.35, 0.92 - abs(a1))))
        if rng.random() < 0.45:
            df = float(rng.uniform(3.0, 9.0))
            eps = rng.standard_t(df, size=tot) / math.sqrt(df / (df - 2.0))
        else:
            eps = rng.standard_normal(tot)
        y_pre = _sim_ar2_segment_nb(eps, a1, a2, 0.0, 1.0)
        if tau >= 0:
            sgn = -1.0 if rng.random() < 0.5 else 1.0
            d_mu = sgn * float(rng.uniform(0.08, 0.65)) if rng.random() < 0.65 else 0.0
            d_sc = math.exp(float(rng.uniform(-0.55, 0.55))) if (d_mu == 0.0 or rng.random() < 0.5) else 1.0
            y_post = _sim_ar2_segment_nb(eps, a1, a2, d_mu, d_sc)
            y = np.concatenate([y_pre[:brk_g], y_post[brk_g:]])
        else:
            y = y_pre

    elif fam == 1:
        # GARCH(1,1) volatility clustering / persistence shift
        z = rng.standard_normal(tot)
        al0 = float(rng.uniform(0.04, 0.18))
        be0 = float(rng.uniform(0.65, 0.94 - al0))
        om0 = 1.0 - al0 - be0
        if tau >= 0:
            al1 = float(np.clip(al0 + rng.uniform(-0.10, 0.16), 0.02, 0.32))
            be1 = float(np.clip(be0 + rng.uniform(-0.18, 0.12), 0.45, 0.97 - al1))
            v_target = math.exp(float(rng.uniform(-0.55, 0.60)))
            om1 = v_target * (1.0 - al1 - be1)
        else:
            om1, al1, be1 = om0, al0, be0
        y = _sim_garch11_nb(z, om0, al0, be0, om1, al1, be1, brk_g)

    elif fam == 2:
        # Pure Iso-Moment (mean=0, var=1!) Spectral / AR-root shift
        eps = rng.standard_normal(tot)
        a1_0 = float(rng.uniform(-0.75, 0.75))
        a2_0 = float(rng.uniform(-0.35, min(0.35, 0.90 - abs(a1_0))))
        y0 = _sim_ar2_segment_nb(eps, a1_0, a2_0, 0.0, 1.0)
        if tau >= 0:
            shift = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.22, 0.65))
            a1_1 = float(np.clip(a1_0 + shift, -0.82, 0.82))
            a2_1 = float(np.clip(-a2_0, -0.35, 0.90 - abs(a1_1)))
            y1 = _sim_ar2_segment_nb(eps, a1_1, a2_1, 0.0, 1.0)
            y = np.concatenate([y0[:brk_g], y1[brk_g:]])
        else:
            y = y0

    elif fam == 3:
        # Pure Iso-Moment Tail / Bimodality / Skewness shift (mean=0, var=1 preserved!)
        z0 = rng.standard_normal(tot)
        if tau >= 0:
            n_post = tot - brk_g
            if rng.random() < 0.5:
                df = float(rng.uniform(2.3, 4.5))
                zp = rng.standard_t(df, size=n_post) / math.sqrt(df / (df - 2.0))
            else:
                # Symmetric bimodal +/- m with unit total variance (m^2 + s^2 = 1)
                m_bi = float(rng.uniform(0.65, 0.90))
                s_bi = math.sqrt(1.0 - m_bi * m_bi)
                sgns = np.where(rng.random(n_post) < 0.5, -1.0, 1.0)
                zp = sgns * m_bi + s_bi * rng.standard_normal(n_post)
            z0[brk_g:] = zp
        a1 = float(rng.uniform(-0.5, 0.6))
        y = _sim_ar2_segment_nb(z0, a1, 0.0, 0.0, 1.0)

    elif fam == 4:
        # Multi-modal 2-state Markov regime-switching (mostly HARD-NEGATIVE NULLS!)
        z = rng.standard_normal(tot)
        u_sw = rng.random(tot)
        p01 = float(rng.uniform(0.008, 0.04))
        p10 = float(rng.uniform(0.015, 0.06))
        mu1 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.6, 1.8))
        s1 = float(rng.uniform(0.5, 2.0))
        ar0 = float(rng.uniform(-0.4, 0.6))
        ar1 = float(rng.uniform(-0.5, 0.5))
        y = _sim_markov2_null_nb(z, u_sw, p01, p10, mu1, s1, ar0, ar1)
        if tau >= 0:
            # True break OUTSIDE both historical regimes!
            y[brk_g:] = y[brk_g:] * float(rng.uniform(1.25, 1.8)) + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.2))

    else:
        # Family 5: Gradual ramp / drift break over width 25..120 ticks
        a1 = float(rng.uniform(-0.6, 0.75))
        y = _sim_ar2_segment_nb(rng.standard_normal(tot), a1, 0.0, 0.0, 1.0)
        if tau >= 0:
            n_post = tot - brk_g
            w_ramp = float(rng.uniform(25.0, 120.0))
            ramp = np.minimum(np.arange(n_post, dtype=np.float64) / w_ramp, 1.0)
            sgn = -1.0 if rng.random() < 0.5 else 1.0
            d_mu = sgn * float(rng.uniform(0.18, 0.75))
            d_sc = 1.0 + ramp * float(rng.uniform(-0.35, 0.60))
            y[brk_g:] = y[brk_g:] * d_sc + ramp * d_mu

    y_vis = y[burn:]
    xh = y_vis[:H]
    xo = y_vis[H:]
    # Standardize using historical mean/std (matching ADIA dataset convention!)
    mh = float(xh.mean())
    sh = float(xh.std())
    if sh > 1e-8:
        xh = (xh - mh) / sh
        xo = (xo - mh) / sh
    return xh, xo, tau, fam
