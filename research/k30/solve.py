"""Simultaneous collocation of the encoder and its switch locations.

Only numpy and scipy are used for the optimization. No fitted initial data.
"""
from __future__ import annotations

from math import pi, sqrt

import numpy as np
from scipy.optimize import root
from scipy.special import roots_jacobi, eval_legendre

K = 0.30 ** 2
SIG = 5.


def phi(z):
    return np.exp(-0.5*z*z) / sqrt(2*pi)


class Rule:
    def __init__(self, count=7, n=12, xmax=38., dy=.1):
        self.count = count
        self.n = n
        self.xmax = xmax
        self.dy = dy
        self.y = dy*np.arange(-round(50/dy), round(50/dy)+1)
        # Gauss-Lobatto nodes include the one-sided cut limits.
        z = np.r_[-1., roots_jacobi(n-2, 1, 1)[0], 1.]
        self.u = (1+z)/2
        self.weight = 1/(n*(n-1)*eval_legendre(n-1, z)**2)
        self.size = n*count
        self.le = np.arange(n-1, self.size-1, n)
        self.ri = self.le+1
        # Gradients w.r.t. the interior cuts.
        ident = np.eye(count+1)[:, 1:-1]
        self.dw = ident[1:] - ident[:-1]
        self.dx = (ident[:-1, None] + self.u[None, :, None] *
                   self.dw[:, None]).reshape(self.size, -1)

    def nodes(self, cuts):
        edges = np.r_[0., cuts, self.xmax]
        widths = np.diff(edges)
        x = edges[:-1, None] + widths[:, None]*self.u
        return x.ravel(), widths

    def seed(self, step=5.8, phase=0., slope=.08):
        c = step * (np.arange(self.count) + phase)
        cuts = .5*(c[1:]+c[:-1])
        x, _ = self.nodes(cuts)
        return np.r_[np.repeat(c, self.n)*(1-slope)+x*slope, cuts]

    def evaluate(self, t, jac=True):
        """Half-gradient at the nodes and half cost differences at the cuts."""
        v, cuts = t[:self.size], t[self.size:]
        x, widths = self.nodes(cuts)
        p = (widths[:, None]*self.weight).ravel()*phi(x/SIG)/SIG
        d = self.y-v[:, None]
        q = phi(d)
        density = p@q
        first = (p*v)@q
        density = density + density[::-1]
        g = (first-first[::-1])/density
        u = v[:, None] - g
        b = self.dy*q*u
        loss = K*(v-x)**2 + (b*u).sum(axis=1)
        slope = K*(v-x)+(b*(1+0.5*u*d)).sum(axis=1)
        r = np.r_[slope, .5*(loss[self.le]-loss[self.ri])]
        if not jac:
            return r, 2*p@loss, g
        # Posterior derivatives in both parameters, including moving mass.
        a = self.dy*q*(1+u*d)
        dp = self.dw.repeat(self.n, axis=0)/widths.repeat(self.n)[:, None]
        dp = p[:, None]*(dp - (x/SIG**2)[:, None]*self.dx)
        moments = np.vstack([p[:, None]*a, dp.T@b])
        dg = (moments-moments[:, ::-1])/(self.dy*density)
        curvature = K + self.dy*(q*(1+2*u*d+0.5*u**2*(d**2-1))).sum(axis=1)
        J = -np.vstack([a, b[self.le]-b[self.ri]])@dg.T
        row = np.arange(self.size)
        J[row, row] += curvature
        J[:self.size, self.size:] -= K*self.dx
        tail = self.size+np.arange(self.count-1)
        J[tail, self.le] += slope[self.le]
        J[tail, self.ri] -= slope[self.ri]
        J[tail, tail] -= K*(v[self.le]-v[self.ri])
        return r, J

    def solve(self, seed):
        result = root(self.evaluate, seed, jac=True, options={'xtol': 2e-11})
        r, cost, _ = self.evaluate(result.x, False)
        err = np.max(abs(r))
        _, widths = self.nodes(result.x[self.size:])
        if not (err <= 1e-8 and widths.min() > 0 and np.isfinite(cost)):
            raise ArithmeticError((err, cost, widths, result.message))
        return result.x, cost, err


if __name__ == '__main__':
    for phase in [0, .5]:
        grid = Rule(count=7 if phase==0 else 6)
        for step in [5.8, 5.5, 6.1]:
            try:
                t, cost, err = grid.solve(grid.seed(step, phase))
            except ArithmeticError as exc:
                print(phase, step, exc)
                continue
            print(phase, step, cost, err, t[grid.size:], flush=True)
            print(t[:grid.size].reshape(grid.count, -1)[:, [0, -1]])
