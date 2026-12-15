"""Small odd piecewise affine controllers, Witsenhausen k=.10 sigma=5.

Run python -B solve.py [positive-side budget].  Requires NumPy and SciPy.
No leaderboard files, previous controllers, evaluator or internet needed.
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

from pathlib import Path
import sys
import json
import numpy as np
from numpy.polynomial import Chebyshev
from scipy.optimize import root
from scipy.special import roots_legendre

K2, SIGMA = 0.01, 5.0
LIMIT = 48.0
N = 6
D = 4


def phi(x):
    return np.exp(-0.5*x*x) / np.sqrt(2*np.pi)


class Galerkin:
    """Stationarity of the first controller with the optimal decoder."""
    def __init__(self, nx=22, dy=.06):
        t, w = roots_legendre(nx)
        self.u, self.w = (t+1)/2, w/2
        self.dy = dy
        self.y = np.arange(dy/2, 64, dy)
        self.v = np.tile(np.polynomial.chebyshev.chebvander(t, D), (N,1,1))
        self.v[0] = np.polynomial.chebyshev.chebvander(self.u, 2*D+1)[:,1::2]

    def residual(self, q):
        e = np.r_[0., q[:N-1], LIMIT]
        c = q[N-1:].reshape(N, D+1)
        x = e[:-1,None] + np.diff(e)[:,None]*self.u
        p = self.w * np.diff(e)[:,None] * phi(x/SIGMA) / SIGMA
        f = (self.v @ c[:,:,None])[:,:,0]
        z, m = f.ravel(), p.ravel()
        right, left = phi(self.y-z[:,None]), phi(self.y+z[:,None])
        g = ((m*z) @ (right-left)) / (m @ (right+left))

        # Hold the conditional mean fixed when varying the optimized loss.
        high = c[:-1].sum(axis=1)
        low = c[1:] @ (-1.)**np.arange(D+1)
        u = np.r_[z, high, low][:,None]
        v = u - np.r_[-g[::-1],g]
        a = np.r_[-self.y[::-1],self.y] - u
        w = self.dy * phi(a)
        d = (w*v*(1+.5*a*v)).sum(axis=1)
        h = K2*(f-x) + d[:z.size].reshape(x.shape)
        moments = np.einsum("ij,ijd->id", h*p/p.sum(axis=1,keepdims=True), self.v)
        cuts = e[1:-1]
        loss = (w*v*v).sum(axis=1)[z.size:]
        jumps = K2*((high-cuts)**2-(low-cuts)**2) + loss[:N-1]-loss[N-1:]
        return np.r_[jumps,moments.ravel()]


def curves():
    j = np.arange(N)
    levels = 7.3*j + .11*j*j
    cuts = (levels[:-1]+levels[1:])/2
    c = np.zeros((N, D+1))
    c[:,0] = levels
    c[:,1] = .0095*np.diff(np.r_[0.,cuts,LIMIT])/2
    c[0,:2] = [.0095*cuts[0], 0.]
    start = np.r_[cuts,c.ravel()]
    fit = root(Galerkin().residual,start,options={"eps":1e-14,"xtol":1e-12})
    q = fit.x
    check = np.max(np.abs(Galerkin(32,.04).residual(q)))
    if not check < 1e-10:
        raise RuntimeError(f"Unresolved smooth equations: {check}")
    print("Smooth residual",check)
    e = np.r_[0., q[:N-1], LIMIT]
    c = q[N-1:].reshape(N, D+1)
    for i, (l,r) in enumerate(zip(e[:-1],e[1:])):
        if i == 0:
            poly = np.zeros(2*D+2)
            poly[1::2] = c[0]
            yield Chebyshev(poly, domain=[-r,r])
        else:
            yield Chebyshev(c[i], domain=[l,r])


def fit_cell(curve, count, central):
    """Give each interval its own L2 line, then move knots until lines meet."""
    lo, hi = curve.domain
    if central:
        lo = 0.
    # Subtract the main affine trend to keep tiny residuals well resolved.
    affine = Chebyshev(curve.coef[:2], domain=curve.domain)
    target = curve - affine
    t, w = roots_legendre(24)

    def lines(free):
        edges = np.r_[lo,free,hi]
        half = np.diff(edges)[:,None]/2
        mid = edges[:-1,None] + half
        x = mid + half*t
        wt = half*w*phi(x/SIGMA)
        y = target(x)
        w0, w1, w2 = wt.sum(1), wt@t, wt@(t*t)
        y0, y1 = (wt*y).sum(1), (wt*y)@t
        b = (y1*w0-y0*w1)/(w0*w2-w1*w1)
        a = (y0-b*w1)/w0
        if central:
            a[0] = b[0] = (y0[0]+y1[0])/(w0[0]+2*w1[0]+w2[0])
        loss = (2/SIGMA)*np.sum(wt*(y-a[:,None]-b[:,None]*t)**2)
        return a,b,loss

    def gaps(free):
        a,b,_ = lines(free)
        return (a[:-1]+b[:-1])-(a[1:]-b[1:])

    grid = np.linspace(lo,hi,1001)
    density = (phi(grid/SIGMA)*target.deriv(2)(grid)**2)**.2
    area = np.r_[0.,np.cumsum(density[:-1]+density[1:])]
    free = np.interp(np.arange(1,count)*area[-1]/count,area,grid)
    if count > 1:
        free = root(gaps,free,options={"xtol":1e-12}).x
        assert np.max(np.abs(gaps(free))) < 1e-14
    knots = np.r_[lo,free,hi]
    assert np.all(np.diff(knots)>0)
    a,b,loss = lines(free)
    slope = 2*b/np.diff(knots) + affine.deriv()(lo)
    intercept = affine(knots[:-1]) + (a-b) - slope*knots[:-1]
    if central:
        intercept[0] = 0.
    return loss, (knots[:-1],intercept,slope)


def compress(budget):
    pieces = list(curves())
    counts = np.ones(N,dtype=int)
    now = [fit_cell(curve,1,i==0) for i,curve in enumerate(pieces)]
    more = [fit_cell(curve,2,i==0) for i,curve in enumerate(pieces)]
    for _ in range(budget-N):
        gain = [cur[0]-nxt[0] for cur,nxt in zip(now,more)]
        i = int(np.argmax(gain))
        counts[i] += 1
        now[i] = more[i]
        more[i] = fit_cell(pieces[i],counts[i]+1,i==0)
    print("Positive counts",counts,"L2 proxy",sum(pair[0] for pair in now))
    starts,a,b = np.hstack([np.vstack(pair[1]) for pair in now])
    assert np.all(np.diff(starts)>0) and np.all(b>0)
    return {"type":"odd_piecewise_affine", "breakpoints":starts[1:].tolist(),
            "intercepts":a.tolist(),"slopes":b.tolist()}


if __name__ == "__main__":
    budget = int(sys.argv[1]) if len(sys.argv)>1 else 17
    ctrl = compress(budget)
    out = Path(__file__).with_name("controller.json")
    out.write_text(json.dumps(ctrl,indent=2,allow_nan=False)+"\n", encoding="utf8")
