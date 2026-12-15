"""Solve odd Witsenhausen encoders by moving-switch Newton and free-knot projection.

A geometric seed is the only input. No reference controller, fitted jump or
leaderboard file enters the optimization. See README.md for the equations.
The fixed-x Newton strategy follows ../k20/stationary.py and the asymptotic
allocation follows ../k30/fit.py, both earlier work in this research tree.
This version folds the response over positive observations and uses an
inverse-slope metric with free interior knots.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
from numpy.polynomial import Legendre
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent
SIG = 5.


def phi(x):
    return np.exp(-0.5*x*x) / np.sqrt(2*np.pi)


def cubature(n):
    z, w = roots_legendre(n)
    return np.r_[0., (z+1)*.5, 1.], np.r_[0., w*.5, 0.]


def nodes(edges, u):
    return edges[:-1, None] + np.diff(edges)[:, None]*u


def stationary(k=.4, phase=.5, levels=7, order=18, dy=.075, xmax=45.):
    """Euler equations on branches and loss matching at their moving endpoints."""
    K = k*k
    u, w = cubature(order)
    y = (np.arange(round(56/dy))+.5)*dy
    le = np.arange(len(u)-1, len(u)*levels-1, len(u))
    ri = le+1
    j = np.arange(levels)+phase
    step = 5.65-3.6*(k-.4)
    scale = .113+.65*(k-.4)
    def grid(t):
        return step*t + .025*t**3
    edges = np.r_[0., grid(j[:-1]+.5), xmax]
    f = ((1-scale)*grid(j[:,None]) + scale*nodes(edges,u)).ravel()
    for iteration in range(26):
        x = nodes(edges, u).ravel()
        p = (np.diff(edges)[:,None]*w).ravel()*phi(x/SIG)/SIG
        v = f[:,None]
        pos, neg = y-v, -y-v
        qp, qn = phi(pos), phi(neg)
        den = p @ (qp+qn)
        g = (p*f) @ (qp-qn) / den

        # Half gradient and curvature with the estimate g fixed.
        dp, dn = v-g, v+g
        ep, en = qp*dp, qn*dn
        loss = K*(f-x)**2 + dy*np.sum(ep*dp + en*dn, axis=1)
        slope = K*(f-x) + dy*np.sum(ep*(1+.5*dp*pos) + en*(1+.5*dn*neg), axis=1)
        curvature = K + dy*np.sum(
            qp*(1 + 2*dp*pos + .5*dp**2*(pos**2-1)) +
            qn*(1 + 2*dn*neg + .5*dn**2*(neg**2-1)), axis=1)
        residual = np.r_[slope, .5*(loss[le]-loss[ri])]
        err = np.max(abs(residual))
        if err < 2e-13:
            break

        # Linear response of the Bayes decoder to independent vertical
        # displacements (fixed x) and transport across moving switches.
        A = qp*(1+dp*pos) - qn*(1+dn*neg)
        B = ep-en
        C = np.vstack((A, B[le]-B[ri]))
        mass = np.r_[p, phi(edges[1:-1]/SIG)/SIG]
        D = np.r_[curvature, K*(f[ri]-f[le])]
        J = np.diag(D) - dy*((C / den) @ C.T)*mass
        change = np.linalg.solve(J, -residual)
        de = np.r_[0., change[f.size:], 0.]
        # Transport the samples with the new mesh, using f' = K/curvature.
        df = change[:f.size] + K*nodes(de,u).ravel()/curvature
        rate = min(1., .5/max(1e-12, np.max(abs(de)), np.max(abs(df))))
        edges += rate*de
        f += rate*df
    if not (err < 1e-11 and np.min(curvature)>0 and np.min(np.diff(edges))>0):
        raise ArithmeticError((err, np.min(curvature), edges))
    score = 2*np.dot(p, loss)
    branches = []
    for xx, ff in zip(nodes(edges,u), f.reshape(-1,len(u))):
        mean = float(ff.mean())
        branches.append(Legendre.fit(xx, ff-mean, len(u)-1) + mean)
    return branches, float(score), float(err)


class Projector:
    """Weighted independent line fits, joined by a moving-knot Newton solve."""
    gauss, weight = roots_legendre(16)
    hi = (gauss+1)/2
    lo = 1-hi

    def __init__(self, f, k):
        self.f = f
        self.deriv = f.deriv()
        self.K = k*k
        x = self.x = np.linspace(*f.domain, 6001)
        h = f.deriv(2)(x)
        rho = (self.metric(x)*h**2/720.)**.2
        self.cum = np.r_[0., np.cumsum(.5*np.diff(x)*(rho[1:]+rho[:-1]))]
        self.mass = self.cum[-1]
        changes = np.where(h[:-1]*h[1:] < 0)[0]
        self.bends = self.cum[changes]/self.mass

    def metric(self, x):
        return 2*phi(x/SIG)/SIG * self.K / self.deriv(x)

    def start(self, n):
        # Place an inflection within a panel, not on its boundary.
        mid = np.clip(np.floor(n*self.bends)+.5, .5, n-.5)
        u = np.interp(np.arange(n+1), np.r_[0.,mid,n], np.r_[0.,self.bends,1.])
        return np.interp(u*self.mass, self.cum, self.x)

    def project(self, t):
        # Centering every least-squares problem on its secant removes the
        # dominant affine component before fitting the tiny curvature term.
        h = np.diff(t)
        x = nodes(t, self.hi)
        value = self.f(t)
        r = self.f(x) - (value[:-1,None]*self.lo + value[1:,None]*self.hi)
        w = self.metric(x)*self.weight*(h/2)[:,None]
        g00, g01, g11 = w@(self.lo**2), w@(self.lo*self.hi), w@(self.hi**2)
        det = g00*g11 - g01*g01
        l, b, d = g11/det, -g01/det, g00/det
        c0, c1 = (w*r)@self.lo, (w*r)@self.hi
        dl, dr = l*c0+b*c1, b*c0+d*c1
        gradient = (np.diff(value)+dr-dl)/h
        gap = dr[:-1]-dl[1:]
        # Leibniz rule on the normal equations. A moving endpoint only
        # changes its own panel and its neighbor, hence a tridiagonal Jacobian.
        W = self.metric(t)
        left, right = W[:-1]*dl, -W[1:]*dr
        diag = (gradient+d*right)[:-1] - (gradient+l*left)[1:]
        low = (b*left)[1:-1]
        high = -(b*right)[1:-1]
        jac = np.diag(diag)+np.diag(low,-1)+np.diag(high,1) if len(gap) else None
        return gap, jac, value + np.r_[dl[0], (dr[:-1]+dl[1:])/2, dr[-1]]

    def fit(self, n):
        t = self.start(n)
        for _ in range(18):
            gap, jac, y = self.project(t)
            if not len(gap) or max(abs(gap))<3e-14:
                break
            change = np.r_[0., np.linalg.solve(jac, -gap), 0.]
            scale = min(1., .5/max(1e-15, -np.min(np.diff(change)/np.diff(t))))
            t += scale*change
        else:
            raise ArithmeticError((self.f.domain, max(abs(gap))))
        slope = np.diff(y)/np.diff(t)
        if np.min(slope)<=0:
            raise ArithmeticError('monotonicity lost')
        dist = self.f(nodes(t,self.hi)) - (y[:-1,None]*self.lo+y[1:,None]*self.hi)
        loss = np.sum((self.metric(nodes(t,self.hi))*dist**2)@self.weight*np.diff(t)/2)
        return t, y, float(loss)


def encode(k, branches, budget):
    fitters = [Projector(f,k) for f in branches]
    if budget < len(fitters):
        raise ValueError('at least one panel per branch required')
    mass = np.array([p.mass for p in fitters])
    counts = np.ones_like(mass, dtype=int)
    for _ in range(budget-len(counts)):
        gain = mass**5*(counts.astype(float)**-4-(counts+1.)**-4)
        counts[np.argmax(gain)] += 1
    cuts, slopes, offsets, loss = [], [], [], 0.
    for p,n in zip(fitters,counts):
        t,y,cost = p.fit(int(n))
        b = np.diff(y)/np.diff(t)
        cuts.extend(t[:-1].tolist())
        slopes.extend(b.tolist())
        offsets.extend((y[:-1]-b*t[:-1]).tolist())
        loss += cost
    return dict(type='odd_piecewise_affine',breakpoints=cuts[1:],intercepts=offsets,slopes=slopes), counts.tolist(), loss


def build(k, budget):
    branches, cost, err = stationary(k)
    spec, counts, loss = encode(k, branches, budget)
    print(f'k={k:.2f} branch score {cost:.17g} residual {err:.2g}')
    print(f'positive counts {counts}  projected cost increase {loss:.4g}')
    return spec


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--k', required=True, type=float, choices=[.4, .5])
    ap.add_argument('--budget', type=int, help='Total affine panels on x >= 0')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    code = int(round(100*args.k))
    budget = args.budget or {40: 216, 50: 300}[code]
    out = args.out or HERE/f'k{code}.json'
    out.write_text(json.dumps(build(args.k, budget), indent=1)+'\n', encoding='utf8')
