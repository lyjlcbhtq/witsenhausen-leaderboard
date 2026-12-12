"""Mass-scaled joint optimization of affine control nodes and discontinuities.

The warm start is the public reference-curved-steps by H. Munif.
Only its large jumps define branches. All other knots are discarded.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_legendre

HOME = Path(__file__).resolve().parents[1]
REPO = HOME/"upstream" if (HOME/"upstream").is_dir() else HOME
sys.path.insert(0, str(REPO))
from witsenhausen import evaluate, controller_from_spec


def gaussian(x):
    return np.exp(-.5*x*x) / math.sqrt(2*math.pi)


class Steps:
    def __init__(self, k, divisions, stride=.18, order=5, initial=None):
        self.k, self.n = k, divisions
        self.k2 = k*k
        if initial is None:
            base = REPO/"submissions"/f"k{k:.2f}_s5"/"reference-curved-steps.json"
            initial = json.loads(base.read_text("utf-8"))["controller"]
        t, a, b = (np.array(initial[x]) for x in ("breakpoints", "intercepts", "slopes"))
        self.edges = t[np.abs(np.diff(a)+t*np.diff(b)) > 1.]
        self.nb = len(self.edges)+1
        self.length = 41.
        self.seam = np.r_[0., self.edges, self.length]
        self.widths = np.diff(self.seam)
        self.knots = np.linspace(0., 1., divisions+1)
        x = self.seam[:-1,None] + self.widths[:,None]*self.knots
        p = np.searchsorted(t, x.clip(self.seam[:-1,None]+1e-9, self.seam[1:,None]-1e-9))
        self.out = a[p] + b[p]*x
        self.out[0,0] = 0.
        self.scale = np.sqrt(np.maximum(1e-10, 2*gaussian(x/5)/5 * self.widths[:,None]/divisions))
        self.scale[:, [0,-1]] *= .72
        self.jump_scale = np.sqrt(np.maximum(1e-9, 2*gaussian(self.edges/5)/5))
        self.scale[0,0] = 1.
        q, w = roots_legendre(order)
        self.r = (q + 1)/2
        self.u = (np.arange(divisions)[:,None]+self.r)/divisions
        self.w = w/(2*divisions)
        self.stride = stride
        self.y = np.arange(stride*.5, 50., stride)[None,:]

    def point(self, z):
        m = self.nb-1
        jumps = self.edges + z[:m]/self.jump_scale
        h = self.out + z[m:].reshape(self.out.shape)/self.scale
        return np.r_[0., jumps, self.length], h

    def evaluate(self, z):
        edges, h = self.point(z)
        span = np.diff(edges)[:,None,None]
        x = edges[:-1,None,None] + span*self.u
        f = h[:,:-1,None]*(1-self.r) + h[:,1:,None]*self.r
        mass = self.w * span * (2./5)*gaussian(x/5)
        col = f.reshape(-1,1)
        m = mass.reshape(-1)
        # Pair positive and negative controls. Integrating against both
        # likelihoods on the positive observation axis exploits odd symmetry.
        v = self.y-col
        r = self.y+col
        plus = gaussian(v)
        minus = gaussian(r)
        g = ((m*col[:,0]) @ (plus-minus)) / np.maximum(1e-280,m @ (plus+minus))
        cp = col-g
        cm = col+g
        pp = plus*cp
        pm = minus*cm
        # Conditional-mean orthogonality cancels all derivatives of g itself.
        risk = self.stride*np.sum(pp*cp+pm*cm,axis=1).reshape(f.shape)
        d = self.stride*np.sum(pp*(2.+v*cp)+pm*(2.-r*cm),axis=1).reshape(f.shape)
        loss = self.k2*(f-x)**2 + risk
        value = np.sum(mass*loss)
        dy = mass*(2*self.k2*(f-x)+d)
        dh = np.zeros_like(h)
        dh[:,1:] = np.sum(self.r*dy,axis=2)
        dh[:,:-1] += np.sum((1-self.r)*dy,axis=2)
        # The input abscissa and the mass both move with each jump.
        dx = mass*(2*self.k2*(x-f)-x/25*loss)
        norm = mass*loss/span
        right = np.sum(dx*self.u + norm,axis=(1,2))
        left = np.sum(dx*(1.-self.u) - norm,axis=(1,2))
        djump = (right[:-1]+left[1:])/self.jump_scale
        return value, np.r_[djump,(dh/self.scale).ravel()]

    def fit(self):
        z0 = np.zeros(self.out.size+self.nb-1)
        limits = np.r_[.6*self.jump_scale,(.65*self.scale).ravel()]
        limits[self.nb-1] = 0.
        diff = np.cos(np.arange(len(z0)))*limits
        delta = 1e-5
        v, g = self.evaluate(z0)
        fd = (self.evaluate(delta*diff)[0]-self.evaluate(-delta*diff)[0])/(2*delta)
        assert abs(fd-g@diff) < 1e-8, (fd,g@diff)
        opt = minimize(self.evaluate,z0,method="L-BFGS-B",jac=True,
                       bounds=list(zip(-limits, limits)),
                       options=dict(maxiter=240,ftol=1e-15,gtol=5e-11,maxcor=22))
        print("k, divisions, iterations, approximate objective, gradient",
              self.k,self.n,opt.nit,opt.fun,np.max(np.abs(opt.jac)),flush=True)
        edges, h = self.point(opt.x)
        xp = edges[:-1,None]+self.knots*np.diff(edges)[:,None]
        b = np.diff(h)/np.diff(xp)
        a = h[:,:-1]-b*xp[:,:-1]
        return {"type":"odd_piecewise_affine","breakpoints":xp[:,:-1].ravel()[1:].tolist(),
                "intercepts":a.ravel().tolist(),"slopes":b.ravel().tolist()}


def solve(code, divisions):
    k = code/100
    output = HOME/"research"/f"k{code}"
    output.mkdir(exist_ok=True)
    controller = None
    for n in divisions:
        controller = Steps(k,n,initial=controller).fit()
        result = evaluate(controller_from_spec(controller), k, 5.)
        print("official",code,n,result.cost,result.error_estimate,flush=True)
        (output/f"fit-{n}.json").write_text(json.dumps(controller,indent=1)+"\n",encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("setting",type=int)
    parser.add_argument("divisions",nargs="+",type=int)
    args = parser.parse_args()
    solve(args.setting, args.divisions)
