"""Method 1: SQP via scipy.optimize.minimize(method="SLSQP") with analytic gradients."""
import time

import numpy as np
from scipy.optimize import minimize

from . import model
from .params import N, D_MAX, TumourCase


def make_starts():
    """Five very different starting schedules (report Sec. 4.1), each rescaled to use budget c."""
    rng = np.random.default_rng(0)
    k = np.arange(N)
    spike = np.full(N, 0.01)
    spike[15] = 1.0
    shapes = {
        "flat": np.ones(N),                    # = 2 Gy x 30 after rescaling
        "rising": 1.0 + k,                     # linear, low -> high
        "falling": float(N) - k,               # linear, high -> low
        "random": rng.uniform(0.0, 1.0, N),    # seed 0
        "spike": spike,                        # dose concentrated on day 16 (capped at D_MAX)
    }
    return {name: model.rescale_capped(s) for name, s in shapes.items()}


def run_sqp(case: TumourCase, d0, name=""):
    """Run SLSQP from d0. Returns a dict with the final schedule and per-iteration history."""
    d0 = np.asarray(d0, dtype=float)
    hist = {"Y": [model.Y(d0, case)], "g": [model.oar_bed(d0) - model.C], "step": [0.0]}
    prev = [d0.copy()]

    def callback(xk):
        hist["Y"].append(model.Y(xk, case))
        hist["g"].append(model.oar_bed(xk) - model.C)
        hist["step"].append(float(np.max(np.abs(xk - prev[0]))))
        prev[0] = xk.copy()

    t0 = time.perf_counter()
    res = minimize(
        model.Y, d0, args=(case,), jac=model.grad_Y, method="SLSQP",
        bounds=[(0.0, D_MAX)] * N,
        constraints=[{"type": "ineq", "fun": model.constraint_g, "jac": model.grad_constraint_g}],
        options={"ftol": 1e-12, "maxiter": 500},
        callback=callback,
    )
    elapsed = time.perf_counter() - t0
    d = res.x
    return {
        "method": "SQP", "case": case.name, "start": name,
        "d": d.tolist(), "Y": float(model.Y(d, case)), "Y0": float(model.Y(d0, case)),
        "oar_bed": float(model.oar_bed(d)), "min_d": float(d.min()),
        "nit": int(res.nit), "nfev": int(res.nfev), "njev": int(res.njev),
        "time_s": elapsed, "success": bool(res.success), "message": str(res.message),
        "history": {k: [float(v) for v in vals] for k, vals in hist.items()},
    }
