"""Optimization model: report Eqs. (3)-(14).

All functions take a dose vector ``d`` (shape (N,), Gy) and, where needed,
a ``TumourCase``. Everything is vectorized NumPy.
"""
import numpy as np

from .params import N, AB_T, AB_O, ALPHA_T, GAMMA, C, D_MAX, X_INF, TumourCase


# ---------------------------------------------------------------- BED (Eqs. 3-4)
def bed_tumour(d):
    """Per-day tumour BED, Eq. (3)."""
    return d * (1.0 + d / AB_T)


def bed_oar(d):
    """Per-day organ-at-risk BED, Eq. (4)."""
    return GAMMA * d * (1.0 + GAMMA * d / AB_O)


# ---------------------------------------------------------------- objective (Eq. 7)
def weights(case: TumourCase):
    """w_k = exp[-b (N-1-k)], k = 0..N-1."""
    k = np.arange(N)
    return np.exp(-case.b * (N - 1 - k))


def lnx_untreated(case: TumourCase):
    """ln x(N-1): untreated Gompertz size at t = N-1 (Eq. 6). A constant."""
    e = np.exp(-case.b * (N - 1))
    return e * np.log(case.X0) + (1.0 - e) * np.log(X_INF)


def Y(d, case: TumourCase):
    """Objective Eq. (7): scaled log of surviving tumour cells (minimize)."""
    return lnx_untreated(case) / ALPHA_T - weights(case) @ bed_tumour(d)


def grad_Y(d, case: TumourCase):
    """dY/dd_k = -w_k (1 + 2 d_k / [a/b]_T), Eq. (11)."""
    return -weights(case) * (1.0 + 2.0 * d / AB_T)


# ---------------------------------------------------------------- constraint (Eq. 8)
def oar_bed(d):
    """Total organ-at-risk BED, left side of Eq. (8)."""
    return np.sum(bed_oar(d))


def grad_oar(d):
    """d(sum BED_O)/dd_k = gamma (1 + 2 gamma d_k / [a/b]_O), Eq. (11)."""
    return GAMMA * (1.0 + 2.0 * GAMMA * d / AB_O)


def constraint_g(d):
    """SLSQP form g(d) = c - sum BED_O(d) >= 0."""
    return C - oar_bed(d)


def grad_constraint_g(d):
    return -grad_oar(d)


# ---------------------------------------------------------------- rescaling (Eq. 14)
def rescale_to_budget(s, budget=C):
    """Scale shape s >= 0 to d = t s with sum BED_O(d) = budget exactly (Eq. 14).

    Returns the zero schedule when s is all zeros (B = 0, no valid t).
    """
    s = np.asarray(s, dtype=float)
    A = np.sum(GAMMA**2 * s**2 / AB_O)
    B = np.sum(GAMMA * s)
    if B <= 0.0:
        return np.zeros_like(s)
    # Numerically stable positive root of A t^2 + B t - c = 0:
    # t = (-B + sqrt(B^2 + 4Ac)) / (2A) = 2c / (B + sqrt(B^2 + 4Ac)).
    t = 2.0 * budget / (B + np.sqrt(B**2 + 4.0 * A * budget))
    return t * s


def rescale_capped(s):
    """Rescale shape s >= 0 to use budget c exactly while respecting d_k <= D_MAX.

    Days that Eq. 14 would push above D_MAX are set to D_MAX, and the rest of the
    shape is rescaled to the remaining budget, repeating until no day exceeds the cap.
    Identical to rescale_to_budget whenever no day exceeds D_MAX. The result is
    always feasible; it uses less than c only if s has too few non-zero days to
    hold the whole budget at <= D_MAX each (about 6 days or fewer).
    """
    s = np.asarray(s, dtype=float)
    capped = np.zeros(s.shape, dtype=bool)
    while True:
        d = np.where(capped, D_MAX, 0.0)
        free = np.where(capped, 0.0, s)
        d += rescale_to_budget(free, C - oar_bed(d))
        over = d > D_MAX
        if not over.any():
            return d
        capped |= over


# ---------------------------------------------------------------- u-space (Eqs. 12-13)
def u_from_d(d):
    """u_k = BED_O(d_k): organ budget used on day k."""
    return bed_oar(d)


def d_from_u(u):
    """Inverse of u_from_d, Eq. (13)."""
    return AB_O / (2.0 * GAMMA) * (np.sqrt(1.0 + 4.0 * u / AB_O) - 1.0)


def Y_u(u, case: TumourCase):
    """Objective as a function of u (convex in u, report App. B)."""
    return Y(d_from_u(u), case)
