"""Acceptance tests (spec Section 4). Must pass before running experiments."""
import numpy as np
import pytest

from src import model
from src.params import N, C, FAST, SLOW
from src.sqp import run_sqp, make_starts

STD = np.full(N, 2.0)  # standard schedule: 2 Gy x 30
rng = np.random.default_rng(123)


def test_standard_Y_fast():
    assert model.Y(STD, FAST) == pytest.approx(26.029, abs=1e-3)


def test_standard_Y_slow():
    assert model.Y(STD, SLOW) == pytest.approx(-18.984, abs=1e-3)


def test_standard_uses_exact_budget():
    assert model.oar_bed(STD) == pytest.approx(61.6, abs=1e-9)


def _fd_grad(f, d, h=1e-6):
    """Central finite differences."""
    g = np.zeros_like(d)
    for k in range(d.size):
        e = np.zeros_like(d); e[k] = h
        g[k] = (f(d + e) - f(d - e)) / (2 * h)
    return g


@pytest.mark.parametrize("case", [FAST, SLOW])
def test_grad_Y_matches_fd(case):
    d = rng.uniform(0, 4, N)
    fd = _fd_grad(lambda x: model.Y(x, case), d)
    an = model.grad_Y(d, case)
    assert np.max(np.abs(an - fd)) / np.max(np.abs(an)) < 1e-6


def test_grad_oar_matches_fd():
    d = rng.uniform(0, 4, N)
    fd = _fd_grad(model.oar_bed, d)
    an = model.grad_oar(d)
    assert np.max(np.abs(an - fd)) / np.max(np.abs(an)) < 1e-6


def test_rescale_hits_budget():
    for _ in range(100):
        s = rng.uniform(0, 1, N) * (rng.uniform(size=N) < 0.7)
        d = model.rescale_to_budget(s)
        if s.sum() == 0:
            continue
        assert model.oar_bed(d) == pytest.approx(C, abs=1e-9)
        assert d.min() >= 0


def test_rescale_zero_guard():
    assert np.all(model.rescale_to_budget(np.zeros(N)) == 0)


def test_u_round_trip():
    d = rng.uniform(0, 10, N)
    assert np.max(np.abs(model.d_from_u(model.u_from_d(d)) - d)) < 1e-10


@pytest.mark.parametrize("case, Y_star, d_first, d_last", [
    (FAST, 25.411, 1.12, 3.03),
    (SLOW, -19.000, 1.86, 2.15),
])
def test_sqp_optimum(case, Y_star, d_first, d_last):
    r = run_sqp(case, np.full(N, 2.0), "flat")
    d = np.array(r["d"])
    assert r["Y"] == pytest.approx(Y_star, abs=1e-3)
    assert model.oar_bed(d) == pytest.approx(C, abs=1e-6)        # constraint active (Lemma 5)
    assert d[0] == pytest.approx(d_first, abs=0.01)
    assert d[-1] == pytest.approx(d_last, abs=0.01)
    assert np.all(np.diff(d) > 0)                                   # doses rise over time


def test_starts_are_feasible():
    for name, d0 in make_starts().items():
        assert model.oar_bed(d0) == pytest.approx(C, abs=1e-9), name
