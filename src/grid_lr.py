"""
Closed-Form IEEE-754 `float32` Lattice Detector and Online Bernoulli Shiryaev-Roberts Filter (`Grid-LR`, Appendix B.2).

Self-contained NumPy + Numba implementation of:
  1. Coarse/fine spacing comb scans and Lenstra-Lenstra-Lovasz (LLL, delta=0.75) simultaneous Diophantine
     approximation on the pre-break history `x_{i,-H_i:-1}` alone (`detect_grid`).
  2. Online O(1) Bernoulli Shiryaev-Roberts recursion `R_{i,t} = min(10^30, (1 + R_{i,t-1}) * ell_{i,t})`
     (`GridSR`, `series_logR`).
"""
import math

import numpy as np
import numba as nb

GRID_W = 0.5
GRID_B = 12.0

# Umbral de lift para rejillas 'extra' (solo cribado LLL). La cascada usa los umbrales
# originales: 0.5 (fine/ufine) y 0.7 (tiny).
LIFT_THR = 0.7
# Lift mínimo del cribado LLL para lanzar la cascada cara (no-rejillas: lift < ~0.6).
SCREEN_THR = 0.3
# Incluir por defecto las rejillas que solo ve el cribado (validadas online: ~100% en
# rejilla antes de tau, nivel de azar después).
INCLUDE_EXTRA = True
G_MIN, G_MAX = 5e-9, 1e-4
# Niveles del cribado (zmax, E, m, n_trials, min_valores): del más barato al más fino.
LEVELS = (
    (1.0, 3e-8, 6, 3, 14),
    (1 / 4, 8e-9, 8, 3, 16),
    (1 / 16, 4e-9, 14, 6, 22),
    (1 / 32, 2.4e-9, 12, 6, 13),
    (1 / 64, 1.2e-9, 8, 6, 10),
)


# ---------------------------------------------------------------------------
# Utilidades float32 (copiadas de grid_detect2)
# ---------------------------------------------------------------------------
def f32(x):
    return np.asarray(x, dtype=np.float32).astype(np.float64)


def ulp(x):
    return np.spacing(np.abs(x).astype(np.float32)).astype(np.float64)


# ---------------------------------------------------------------------------
# LLL (delta=0.75) en numba. Base en float64 con enteros exactos (< 2^53).
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _lll(B, delta):
    n, dim = B.shape
    mu = np.zeros((n, n))
    Bn = np.zeros(n)
    for t in range(dim):
        Bn[0] += B[0, t] * B[0, t]
    k = 1
    it = 0
    while k < n and it < 200000:
        it += 1
        # Gram-Schmidt de la fila k a partir de la base exacta
        for j in range(k):
            s = 0.0
            for t in range(dim):
                s += B[k, t] * B[j, t]
            for l in range(j):
                s -= mu[j, l] * mu[k, l] * Bn[l]
            mu[k, j] = s / Bn[j]
        # reducción de tamaño
        for j in range(k - 1, -1, -1):
            q = np.floor(mu[k, j] + 0.5)
            if q != 0.0:
                for t in range(dim):
                    B[k, t] -= q * B[j, t]
                for l in range(j):
                    mu[k, l] -= q * mu[j, l]
                mu[k, j] -= q
        s = 0.0
        for t in range(dim):
            s += B[k, t] * B[k, t]
        for l in range(k):
            s -= mu[k, l] * mu[k, l] * Bn[l]
        Bn[k] = s
        if Bn[k] >= (delta - mu[k, k - 1] ** 2) * Bn[k - 1]:
            k += 1
        else:
            for t in range(dim):
                tmp = B[k, t]
                B[k, t] = B[k - 1, t]
                B[k - 1, t] = tmp
            if k > 1:
                k -= 1
            else:
                Bn[0] = 0.0
                for t in range(dim):
                    Bn[0] += B[0, t] * B[0, t]
    return B


@nb.njit(cache=True)
def _sda_k0(d, E, n_vec):
    """Retículo SDA [[1, X1..Xm], [0,-X0,0..], ...]; devuelve |k0| de los n_vec primeros vectores."""
    m1 = d.shape[0]
    B = np.zeros((m1, m1))
    X0 = np.floor(d[0] / E + 0.5)
    B[0, 0] = 1.0
    for i in range(1, m1):
        B[0, i] = np.floor(d[i] / E + 0.5)
        B[i, i] = -X0
    B = _lll(B, 0.75)
    out = np.zeros(min(n_vec, m1))
    for r in range(out.shape[0]):
        out[r] = abs(B[r, 0])
    return out


# ---------------------------------------------------------------------------
# Refinado LSQ y puntuación
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _refine_cumsum(v, g, iters):
    """LSQ de (c, g) con k = cumsum(round(diff(v)/g)), v ordenado (== refine_tiny)."""
    n = v.shape[0]
    c = 0.0
    for _ in range(iters):
        sk = 0.0; sx = 0.0; skk = 0.0; skx = 0.0
        k = 0.0
        for i in range(n):
            if i > 0:
                k += np.round((v[i] - v[i - 1]) / g)
            sk += k; sx += v[i]; skk += k * k; skx += k * v[i]
        den = n * skk - sk * sk
        if den <= 0.0:
            return -1.0, 0.0
        g = (n * skx - sk * sx) / den
        c = (sx - g * sk) / n
        if not np.isfinite(g) or g <= 0.0:
            return -1.0, 0.0
    return g, c


@nb.njit(cache=True)
def _score(u, sp, g, c, min_n):
    """Lift del detector tiny: (lift, base, n_inf)."""
    n_inf = 0
    nh = 0
    bsum = 0.0
    for i in range(u.shape[0]):
        if sp[i] < g / 4:
            n_inf += 1
            r = (u[i] - c) / g
            res = abs(r - np.round(r)) * g
            tol = max(0.75 * sp[i], 2e-3 * g) + 4e-10
            if res < tol:
                nh += 1
            bsum += min(1.0, 2 * tol / g)
    if n_inf < min_n:
        return 0.0, 0.0, n_inf
    base = bsum / n_inf
    fr = nh / n_inf
    return (fr - base) / (1 - base + 1e-12), base, n_inf


@nb.njit(cache=True)
def _refine_inf(u, sp, g, c, iters):
    """LSQ final con k = round((x-c)/g) sobre los valores informativos (ulp < g/4) en rejilla."""
    for _ in range(iters):
        n = 0; sk = 0.0; sx = 0.0; skk = 0.0; skx = 0.0
        for i in range(u.shape[0]):
            if sp[i] < g / 4:
                r = (u[i] - c) / g
                k = np.round(r)
                tol = max(0.75 * sp[i], 2e-3 * g) + 4e-10
                if abs(r - k) * g < tol:
                    n += 1; sk += k; sx += u[i]; skk += k * k; skx += k * u[i]
        den = n * skk - sk * sk
        if n < 3 or den <= 0.0:
            return g, c
        g2 = (n * skx - sk * sx) / den
        c2 = (sx - g2 * sk) / n
        if not np.isfinite(g2) or g2 <= 0.0:
            return g, c
        g, c = g2, c2
    return g, c


def _canonical(u, sp_u, g, c, tol_lift=0.15):
    """Elige, entre múltiplos/divisores racionales de g, la rejilla MÁS GRUESA cuyo lift
    está a <= tol_lift del máximo. Una sub-rejilla g/j también contiene todos los puntos
    (lift ~1) pero es menos informativa; un múltiplo j*g solo acierta ~1/j salvo que
    todos los k compartan residuo (entonces la rejilla verdadera es j*g)."""
    ratios = [(1, j) for j in range(1, 17)] + [(j, 1) for j in range(2, 9)]
    ratios += [(2, 3), (3, 2), (3, 4), (4, 3), (2, 5), (5, 2), (3, 5), (5, 3)]
    res = []
    for a, b in ratios:
        gg = g * a / b
        if not (G_MIN < gg < G_MAX):
            continue
        for i in range(a):          # desplazamientos: c + i*g sigue en la rejilla original
            cc = c + i * g
            lift, _, n_inf = _score(u, sp_u, gg, cc, 30)
            res.append((lift, gg, cc))
    m = max(r[0] for r in res)
    ok = [r for r in res if r[0] >= m - tol_lift]
    lift, gg, cc = max(ok, key=lambda r: r[1])
    return gg, cc


def _identity_err(h32, g, c):
    k = np.round((h32 - c) / g)
    return abs(g * np.std(k) - 1.0)


# ---------------------------------------------------------------------------
# Réplica exacta de las pasadas de investigación (grid_fine / grid_ufine / grid_tiny).
# Solo se ejecutan en las series que superan el cribado LLL (~3%).
# ---------------------------------------------------------------------------
@nb.njit(cache=True)
def _comb_scan(d, gmin, gmax, dmax):
    best_g, best_s = 0.0, 0.0
    g = gmax
    n = len(d)
    first_g = 0.0
    while g > gmin:
        cr, ci = 0.0, 0.0
        for j in range(n):
            ph = 2.0 * np.pi * d[j] / g
            cr += np.cos(ph)
            ci += np.sin(ph)
        s = np.sqrt(cr * cr + ci * ci) / n
        if s > best_s:
            best_s, best_g = s, g
        if first_g == 0.0 and s > 0.85:
            first_g = g
        g = g / (1.0 + 0.04 * g / dmax)
    return first_g, best_g, best_s


def _refine_lstsq(u, g, iters=3):
    """== grid_detect2.refine"""
    for _ in range(iters):
        k = np.concatenate([[0], np.cumsum(np.round(np.diff(u) / g))])
        A = np.c_[np.ones_like(k), k]
        (c, g), *_ = np.linalg.lstsq(A, u, rcond=None)
        if not np.isfinite(g) or g <= 0:
            return None, None
    return g, c


def _score_fit(u, g, c, div, min_n):
    """== grid_fine.score_fit (div=5, min_n=100) / grid_ufine.score_fit (div=4, min_n=60)"""
    sp = ulp(u)
    m = sp < g / div
    if m.sum() < min_n:
        return 0.0, 0.0
    x = u[m]
    r = (x - c) / g
    res = np.abs(r - np.round(r)) * g
    tol = np.maximum(0.75 * sp[m], 1e-3 * g)
    base = np.minimum(1.0, 2 * tol / g).mean()
    fr = (res < tol).mean()
    return (fr - base) / (1 - base + 1e-12), base


def _detect_comb(u, zmax, dmax, nmin, gmin, gmax, div, min_n):
    """== grid_fine.detect_fine (zmax=1) / grid_ufine.detect_ufine (zmax=0.5)"""
    us = u[np.abs(u) < zmax]
    d = np.diff(us)
    d = d[(d > 0) & (d < dmax)]
    if len(d) < nmin:
        return 0.0, 0.0, 0.0
    first_g, best_g, _ = _comb_scan(d, gmin, gmax, dmax)
    best = (0.0, 0.0, 0.0)
    for g0 in {first_g, best_g}:     # mismo orden de iteración (set) que el original
        if g0 <= 0:
            continue
        g, c = _refine_lstsq(us, g0)
        if g is None:
            continue
        lift, base = _score_fit(u, g, c, div, min_n)
        if lift > best[0]:
            best = (lift, g, c)
    return best


def _refine_tiny(v, g, iters=4):
    """== grid_tiny.refine_tiny"""
    v = np.sort(v)
    for _ in range(iters):
        k = np.concatenate([[0], np.cumsum(np.round(np.diff(v) / g))])
        A = np.c_[np.ones_like(k), k]
        (c, g), *_ = np.linalg.lstsq(A, v, rcond=None)
        if not np.isfinite(g) or g <= 0:
            return None, None
    return g, c


def _detect_tiny(u, sp_u, rng):
    """== grid_tiny.detect_tiny con el LLL numba (picks aleatorios propios)."""
    best = (0.0, 0.0, 0.0)
    for zmax, E, m in ((1 / 16, 4e-9, 14), (1 / 64, 1.2e-9, 10)):
        v = u[np.abs(u) < zmax]
        if len(v) < m + 8:
            continue
        for _ in range(4):
            pick = rng.choice(len(v), size=m + 1, replace=False)
            d = v[pick[1:]] - v[pick[0]]
            d = d[np.argsort(-np.abs(d))]
            for k0 in _sda_k0(d, E, 4):
                if k0 <= 0:
                    continue
                g0 = abs(d[0]) / k0
                if not (5e-9 < g0 < 3e-7):
                    continue
                g, c = _refine_tiny(v, g0)
                if g is None or not (5e-9 < g < 3e-7):
                    continue
                lift, base, n_inf = _score(u, sp_u, g, c, 30)
                if lift > best[0]:
                    best = (lift, g, c)
    return best


# ---------------------------------------------------------------------------
# Cribado rápido con LLL multinivel
# ---------------------------------------------------------------------------
def _screen(u, sp_u, rng, early=0.9):
    best = (0.0, 0.0, 0.0)
    au = np.abs(u)
    for zmax, E, m, ntr, min_v in LEVELS:
        v = u[au < zmax]
        if len(v) < min_v:
            continue
        for _ in range(ntr):
            pick = rng.choice(len(v), size=m + 1, replace=False)
            d = v[pick[1:]] - v[pick[0]]
            d = d[np.argsort(-np.abs(d))]
            for k0 in _sda_k0(d, E, 4):
                if k0 <= 0:
                    continue
                g0 = abs(d[0]) / k0
                if not (G_MIN < g0 < G_MAX):
                    continue
                g, c = _refine_cumsum(v, g0, 4)
                if not (G_MIN < g < G_MAX):
                    continue
                lift, base, n_inf = _score(u, sp_u, g, c, 30)
                if lift > best[0]:
                    best = (lift, g, c)
            if best[0] > early:
                return best
    return best


def detect_grid_full(h, seed=12345):
    """Devuelve (lift, g, c, source, id_err).

    source: 0 = sin rejilla, 1 = fine, 2 = ufine, 3 = tiny (cascada de la tabla),
            4 = solo cribado LLL (rejilla real que la cascada no encuentra).
    """
    h32 = f32(h)
    u = np.unique(h32)
    sp_u = ulp(u)
    rng = np.random.default_rng(seed)
    lift, g, c = _screen(u, sp_u, rng)
    if lift <= SCREEN_THR:
        return lift, g, c, 0, 1.0
    # cascada de la tabla de investigación (mismo orden y umbrales)
    src = 0
    r = _detect_comb(u, 1.0, 2e-4, 15, 2.5e-7, 2.5e-5, 5, 100)
    if r[0] > 0.5:
        src = 1
    else:
        r = _detect_comb(u, 0.5, 1e-4, 10, 8e-8, 3e-7, 4, 60)
        if r[0] > 0.5:
            src = 2
        else:
            r = _detect_tiny(u, sp_u, rng)
            if r[0] > 0.7:
                src = 3
    if src:
        lift, g, c = r
    else:
        # rejilla vista por el cribado pero no por la cascada: forma canónica
        g, c = _refine_inf(u, sp_u, g, c, 2)
        g, c = _canonical(u, sp_u, g, c)
        g, c = _refine_inf(u, sp_u, g, c, 2)
        lift, _, _ = _score(u, sp_u, g, c, 30)
        src = 4 if lift > LIFT_THR else 0
    return lift, g, c, src, _identity_err(h32, g, c)


def detect_grid(h, include_extra=INCLUDE_EXTRA):
    """(is_grid, g, c) a partir del histórico.

    include_extra=False -> solo series que la cascada de la tabla detecta (fine/ufine/tiny).
    """
    lift, g, c, src, id_err = detect_grid_full(h)
    ok = src in (1, 2, 3) or (include_extra and src == 4)
    ok = ok and (id_err < 1e-6)
    return bool(ok), float(g), float(c)

# ---------------------------------------------------------------------------
# Shiryaev-Roberts por tick (réplica de grid_shift.series_logR)
# ---------------------------------------------------------------------------
def tick_hits(x, g, c):
    x = f32(x)
    sp = ulp(x)
    info = sp < g / 4
    r = (x - c) / g
    res = np.abs(r - np.round(r)) * g
    tol = np.maximum(0.75 * sp, 2e-3 * g) + 4e-10
    hit = res < tol
    base = np.minimum(1.0, 2 * tol / g)
    return hit, info, base


def series_logR(h, o, g, c):
    """Versión por lotes (idéntica a grid_shift.series_logR), para validación."""
    hh, hinfo, _ = tick_hits(h, g, c)
    n_inf = hinfo.sum()
    p0 = (hh[hinfo].sum() + 1.0) / (n_inf + 2.0)
    p0 = min(p0, 0.998)
    hit, info, base = tick_hits(o, g, c)
    lr = np.ones(len(o))
    lr[info & hit] = base[info & hit] / p0
    lr[info & ~hit] = (1 - base[info & ~hit]) / (1 - p0)
    R = 0.0
    out = np.empty(len(o))
    for t in range(len(o)):
        R = (1.0 + R) * lr[t]
        R = min(R, 1e30)
        out[t] = np.log(R + 1e-300)
    return out


_TINY32 = 2.0 ** -126


def _ulp32_scalar(a):
    """np.spacing(float32(|a|)) para a = float32 ya convertido (a >= 0)."""
    if a < _TINY32:
        return 2.0 ** -149
    _, e = math.frexp(a)          # a = m * 2^e, m in [0.5, 1)
    return math.ldexp(1.0, e - 24)


class GridSR:
    """Estado SR por serie. step(x) devuelve log R_t (escalar, O(1), sin arrays)."""

    __slots__ = ("g", "c", "p0", "R", "_qm", "_g4", "_g2e3")

    def __init__(self, h, g, c):
        self.g = float(g)
        self.c = float(c)
        hh, hinfo, _ = tick_hits(h, self.g, self.c)
        n_inf = hinfo.sum()
        p0 = (hh[hinfo].sum() + 1.0) / (n_inf + 2.0)
        self.p0 = float(min(p0, 0.998))
        self.R = 0.0
        self._qm = 1.0 - self.p0
        self._g4 = self.g / 4
        self._g2e3 = 2e-3 * self.g

    def step(self, x):
        g = self.g
        x = float(np.float32(x))
        sp = _ulp32_scalar(abs(x))
        lr = 1.0
        if sp < self._g4:
            r = (x - self.c) / g
            res = abs(r - round(r)) * g
            tol = max(0.75 * sp, self._g2e3) + 4e-10
            base = min(1.0, 2 * tol / g)
            if res < tol:
                lr = base / self.p0
            else:
                lr = (1 - base) / self._qm
        R = (1.0 + self.R) * lr
        if R > 1e30:
            R = 1e30
        self.R = R
        return math.log(R + 1e-300)
