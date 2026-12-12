"""Generate a nine-line odd Witsenhausen controller from scratch.

Run python -B compact.py. The only dependencies are NumPy and SciPy.
Inputs are the problem parameters and a geometric initialization. No
published controller, evaluator or optimizer is read by this program.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.optimize import root
from scipy.special import roots_legendre


SIGMA = 5.0
K = 0.1
X_LIMIT = 48.0
Y_LIMIT = 60.0


def phi(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def seed():
    """Place levels roughly 1.5 source standard deviations apart."""
    j = np.arange(5)
    levels = 7.25 * j + 0.12 * j**2
    jumps = (levels[:-1] + levels[1:]) / 2
    half_widths = np.diff(np.r_[0.0, jumps, X_LIMIT]) / 2
    half_widths[0] *= 2
    return np.r_[jumps, levels[1:], K**2 * half_widths]


def unpack(q):
    """Use one origin-preserving line and four midpoint/half-rise pairs."""
    jumps = q[:4]
    levels = np.r_[0., q[4:8]]
    rise = q[8:]
    edges = np.r_[0., jumps, X_LIMIT]
    mid = (edges[:-1] + edges[1:]) / 2
    radius = np.diff(edges) / 2
    mid[0], radius[0] = 0., jumps[0]
    slope = rise / radius
    return edges, levels - slope * mid, slope


class Equations:
    def __init__(self, nx=22, dy=0.06):
        t, w = roots_legendre(nx)
        self.frac = (t + 1) / 2
        self.weights = w / 2
        self.dy = dy
        self.y = np.arange(dy / 2, Y_LIMIT, dy)

    def evaluate(self, q, score=False):
        edges, a, b = unpack(q)
        width = np.diff(edges)[:, None]
        x = edges[:-1, None] + width * self.frac
        p = width * self.weights * phi(x / SIGMA) / SIGMA
        f = a[:, None] + b[:, None] * x

        # Posterior from a quadrature over positive x and its reflection.
        u = f.ravel()
        mass = p.ravel()
        right = phi(self.y - u[:, None])
        left = phi(self.y + u[:, None])
        g = ((mass * u) @ (right - left)) / (mass @ (right + left))

        # Evaluate r(u) and r'(u) for all quadrature nodes and both sides of
        # every jump. Hold g fixed by the envelope theorem.
        cuts = edges[1:-1]
        lo = a[:-1] + b[:-1] * cuts
        hi = a[1:] + b[1:] * cuts
        values = np.r_[u, lo, hi][:, None]
        innovation = np.r_[-self.y[::-1], self.y] - values
        residual = values - np.r_[-g[::-1], g]
        weight = self.dy * phi(innovation)
        risk = (weight * residual**2).sum(axis=1)
        if score:
            stage1 = 2 * K**2 * np.sum(p * (f - x)**2)
            mmse = 2 * np.dot(mass, risk[:u.size])
            return float(stage1 + mmse), float(stage1), float(mmse)

        derivative = (weight * residual * (2 + innovation * residual)).sum(axis=1)
        local = K**2 * (f - x) + 0.5 * derivative[:u.size].reshape(x.shape)
        # Zero mean and zero first moment in each cell. Scaling by cell mass
        # lets even the outermost line participate in the same root solve.
        normalized = p / p.sum(axis=1, keepdims=True)
        force = normalized * local
        mean = force.sum(axis=1)
        slope = force @ (2*self.frac - 1)
        slope[0] = force[0] @ self.frac
        # A movable jump balances the two one-sided conditional losses.
        jump = K**2 * ((lo - cuts)**2 - (hi - cuts)**2)
        jump += risk[u.size:u.size+4] - risk[u.size+4:]
        return np.r_[jump, mean[1:], slope]


def main():
    eq = Equations()
    sol = root(eq.evaluate, seed(), method="hybr", options={"xtol": 2e-12, "eps": 1e-14})
    q = sol.x
    check = Equations(nx=30, dy=0.04)
    resid = float(np.max(np.abs(check.evaluate(q))))
    if not np.isfinite(resid) or resid > 1e-10:
        raise RuntimeError(f"Stationarity check failed with residual {resid}")
    edges, a, b = unpack(q)
    if np.any(np.diff(edges) <= 0) or np.any(b <= 0):
        raise RuntimeError("Unexpected cell order or slope")
    print("Stationarity residual", resid)
    print("Local quadrature J, control and MMSE", check.evaluate(q, score=True))
    controller = {
        "type": "odd_piecewise_affine",
        "breakpoints": edges[1:-1].round(10).tolist(),
        "intercepts": a.round(10).tolist(),
        "slopes": b.round(10).tolist(),
    }
    path = Path(__file__).with_name("compact.json")
    path.write_text(json.dumps(controller, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
