"""Refine a weighted linear projection of a smooth stationary controller."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve_banded
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "k30"))
from fit import Rule, cells, allocate
from solve import K, SIG, phi

GL_X, GL_W = roots_legendre(20)
RIGHT = (GL_X + 1) / 2
LEFT = 1 - RIGHT


class Branch:
    def __init__(self, curve, grid, anchored):
        self.curve = curve
        self.derivative = curve.deriv()
        self.grid = grid
        self.anchored = anchored
        density = (self.weight(grid) * curve.deriv(2)(grid)**2)**.2
        self.mass = np.r_[0., np.cumsum((density[:-1] + density[1:]) * np.diff(grid) / 2)]

    def weight(self, x):
        # At stationarity half the pointwise second variation is K / f'(x).
        return 2 * phi(x/SIG) / SIG * K / self.derivative(x)

    def project(self, x):
        # Work about the chord to avoid losing small corrections to cancellation.
        y = self.curve(x)
        if self.anchored:
            y[0] = 0.
        h = np.diff(x)
        z = x[:-1, None] * LEFT + x[1:, None] * RIGHT
        w = (GL_W / 2) * h[:, None] * self.weight(z)
        target = self.curve(z) - (y[:-1, None] * LEFT + y[1:, None] * RIGHT)
        a, b, c = w @ (LEFT**2), w @ (LEFT * RIGHT), w @ (RIGHT**2)
        d, e = (w * target) @ LEFT, (w * target) @ RIGHT
        det = a*c - b*b
        aa, ab, bb = c/det, -b/det, a/det
        if self.anchored:
            aa[0] = ab[0] = 0.
            bb[0] = 1/c[0]
        l = aa*d + ab*e
        r = ab*d + bb*e
        m = (np.diff(y) + (r-l)) / h
        # Adjacent line fits should agree at their shared knot. The derivative
        # of a projection with respect to a bound is a rank-one endpoint term.
        f = r[:-1] - l[1:]
        w0 = self.weight(x)
        dl, dr = -w0[:-1]*l, -w0[1:]*r
        diag = (m[:-1] - m[1:]) + dr[:-1]*bb[:-1] + dl[1:]*aa[1:]
        upper = -dr[1:-1]*ab[1:-1]
        lower = -dl[1:-1]*ab[1:-1]
        band = np.vstack([np.r_[0., upper], diag, np.r_[lower, 0.]]) if f.size else None
        loss = np.sum(w * (target - l[:, None]*LEFT - r[:, None]*RIGHT)**2)
        knots = y + np.r_[l[0], (r[:-1]+l[1:])/2, r[-1]]
        return f, band, loss, knots

    def fit(self, count):
        x = np.interp(np.linspace(0., self.mass[-1], count+1), self.mass, self.grid)
        if count > 1:
            for _ in range(15):
                f, band, _, _ = self.project(x)
                if max(abs(f)) < 2.e-14:
                    break
                step = solve_banded((1, 1), band, f)
                x[1:-1] -= step
                if np.any(np.diff(x) <= 0):
                    raise ArithmeticError("Invalid knot order")
        f, _, loss, knots = self.project(x)
        if np.max(abs(f), initial=0.) > 1.e-13 or np.min(np.diff(knots)) <= 0:
            raise ArithmeticError("The line fits did not join")
        return loss, x, knots


def build(order=22, dy=.0625, xmax=42.):
    rule = Rule(n=order, dy=dy, xmax=xmax)
    t, cost, residual = rule.solve(rule.seed())
    # Tighten the final stationarity residual including the low-mass tail.
    r, jac = rule.evaluate(t)
    t -= np.linalg.solve(jac, r)
    r, cost, _ = rule.evaluate(t, False)
    if np.max(abs(r)) > 1.e-11:
        raise ArithmeticError("Large collocation residual")
    print(f"Collocation diagnostic {cost:.17g}  residual {np.max(abs(r)):.3g}")
    return [Branch(c, x, i == 0) for i, (c, x, _) in enumerate(cells(rule, t))]


def compress(branches, budget):
    counts = allocate([(b.mass,) for b in branches], budget)
    cache = {}

    def triplet(i, n):
        if (i,n) not in cache:
            cache[i,n] = branches[i].fit(n)
        return cache[i,n]

    # Refine the continuous allocation by the measured weighted projection error.
    for _ in range(20):
        decreases, increases = [], []
        for i, n in enumerate(counts):
            val = triplet(i,n)[0]
            decreases.append(val - triplet(i,n+1)[0])
            increases.append(triplet(i,n-1)[0] - val if n > 1 else np.inf)
        src, dst = np.argmin(increases), np.argmax(decreases)
        if src == dst or decreases[dst] <= increases[src]:
            break
        counts[src] -= 1
        counts[dst] += 1

    cuts, slopes, intercepts = [], [], []
    total = 0.
    for i, n in enumerate(counts):
        loss, x, y = triplet(i,n)
        total += loss
        m = np.diff(y)/np.diff(x)
        cuts.extend(x[:-1].tolist())
        slopes.extend(m.tolist())
        intercepts.extend((y[:-1] - m*x[:-1]).tolist())
    print(f"{2*budget-1} pieces  {counts}  weighted loss {total:.5g}")
    if np.min(np.diff(intercepts) + np.diff(slopes)*cuts[1:]) < -2.e-14:
        raise ArithmeticError("Downward jump")
    return dict(type="odd_piecewise_affine", breakpoints=cuts[1:],
                slopes=slopes, intercepts=intercepts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--budget", type=int, default=160)
    p.add_argument("--out", type=Path, default=HERE / "controller.json")
    args = p.parse_args()
    controller = compress(build(), args.budget)
    args.out.write_text(json.dumps(controller, indent=2) + "\n", encoding="utf-8", newline="\n")
