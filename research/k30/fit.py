"""Compress a collocated odd encoder into a monotone piecewise-affine file."""
import json
from pathlib import Path
from argparse import ArgumentParser

import numpy as np
from numpy.polynomial import Legendre
from numpy.polynomial.legendre import leggauss

from solve import Rule, SIG, phi


def cells(rule, t):
    x, width = rule.nodes(t[rule.size:])
    V = t[:rule.size].reshape(rule.count, rule.n)
    for i in range(rule.count):
        x0 = x[rule.n*i]
        xs = x0+width[i]*rule.u
        offs = float(V[i].mean())
        curve = Legendre.fit(xs, V[i]-offs, rule.n-1) + offs
        grid = np.linspace(xs[0], xs[-1], 1201)
        # Local integrated squared error scales as h^5 times curvature squared.
        dens = (phi(grid/SIG)*curve.deriv(2)(grid)**2)**.2
        cum = np.r_[0, np.cumsum(.5*(dens[1:]+dens[:-1])*np.diff(grid))]
        yield curve, grid, cum


def allocate(cells, budget):
    masses = np.array([c[-1][-1] for c in cells])
    counts = np.ones(len(masses), dtype=int)
    # The drop in the predicted error is largest for this cell.
    for _ in range(budget - len(masses)):
        gain = masses**5 * (counts.astype(float)**-4 - (counts+1.)**-4)
        counts[np.argmax(gain)] += 1
    return counts


def fit_one(curve, knots, anchor=False):
    # L2 projection into continuous hat functions within a single cell.
    z, w = leggauss(16)
    h = np.diff(knots)
    a = (1-z)/2
    b = (1+z)/2
    xx = knots[:-1, None]+h[:, None]*b
    weight = phi(xx/SIG)*h[:, None]*w
    vals = curve(xx)
    diagonal = np.r_[weight@(a*a), 0.] + np.r_[0., weight@(b*b)]
    off = weight@(a*b)
    rhs = np.r_[(weight*vals)@a, 0.] + np.r_[0., (weight*vals)@b]
    lhs = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
    if anchor:
        return np.r_[0., np.linalg.solve(lhs[1:, 1:], rhs[1:])]
    return np.linalg.solve(lhs, rhs)


def compress(rule, t, budget):
    parts = list(cells(rule, t))
    counts = allocate(parts, budget)
    cuts, intercepts, slopes = [], [], []
    for i, (count, (curve, grid, cum)) in enumerate(zip(counts, parts)):
        knots = np.interp(np.linspace(0, cum[-1], count+1), cum, grid)
        v = fit_one(curve, knots, i == 0)
        m = np.diff(v)/np.diff(knots)
        a = v[:-1] - m*knots[:-1]
        assert m.min() > 0
        cuts.extend(knots[:-1].tolist())
        slopes.extend(m.tolist())
        intercepts.extend(a.tolist())
    spec = dict(type='odd_piecewise_affine', breakpoints=cuts[1:],
                slopes=slopes, intercepts=intercepts)
    return spec, counts


if __name__ == '__main__':
    ap = ArgumentParser()
    ap.add_argument('--budget', type=int, default=65)
    ap.add_argument('--out', type=Path, default=Path('controller.json'))
    args = ap.parse_args()
    rule = Rule(n=18, dy=.08)
    t, cost, err = rule.solve(rule.seed())
    print('collocation', cost, 'residual', err)
    spec, counts = compress(rule, t, args.budget)
    print('cell allocation', counts)
    args.out.write_text(json.dumps(spec, indent=2)+'\n', encoding='utf8')
