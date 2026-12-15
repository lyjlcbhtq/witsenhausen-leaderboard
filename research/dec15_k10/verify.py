"""Check controller.json by integrated squared residuals and, optionally, the judge."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import json
from math import fsum, pi, sqrt
from pathlib import Path
import sys
import numpy as np
from numpy.polynomial.legendre import leggauss


def density(x):
    return np.exp(-.5*x*x)/sqrt(2*pi)


def direct(ctrl, nx, xmax, ny):
    """Gauss-Legendre on source intervals and unit-width observation panels."""
    assert ctrl["type"] == "odd_piecewise_affine"
    t, w = leggauss(nx)
    edges = np.r_[0., ctrl["breakpoints"], xmax]
    h = np.diff(edges)[:,None] / 2
    assert np.all(h>0)
    x = edges[:-1,None] + h*(1+t)
    m = h*w*density(x/5)/5
    a = np.array(ctrl["intercepts"])[:,None]
    b = np.array(ctrl["slopes"])[:,None]
    f = a+b*x
    control = .02 * fsum((m*(f-x)**2).ravel())
    p = np.r_[m.ravel(),m.ravel()]
    u = np.r_[-f.ravel(),f.ravel()]
    assert abs(fsum(p)-1)<3e-14

    # For y>0, integrate the error with all source nodes. Double by symmetry.
    t, w = leggauss(ny)
    y = (np.arange(64)[:,None] + (1+t)/2).ravel()
    weights = np.tile(w,64)
    residuals = np.empty_like(y)
    for j in range(0,len(y),64):
        block = slice(j,j+64)
        mass = density(y[block,None]-u)*p
        g = (mass@u)/mass.sum(axis=1)
        residuals[block] = np.sum(mass*(u-g[:,None])**2,axis=1)
    mmse = fsum(weights*residuals)
    return control, mmse, control+mmse


if __name__ == "__main__":
    ctrl = json.loads(Path(__file__).with_name("controller.json").read_text(encoding="utf8"))
    scores = []
    for settings in [(20,48,20),(32,52,24),(48,54,32)]:
        stage1, mmse, score = direct(ctrl,*settings)
        print(settings, "control",stage1,"mmse",mmse,"total",score)
        scores.append(score)
    if len(sys.argv)>1:
        sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
        from witsenhausen.controllers import controller_from_spec
        from witsenhausen.evaluator import evaluate
        result = evaluate(controller_from_spec(ctrl), k=.1, sigma=5.)
        print(result)
        scores.append(result.cost)
    spread = max(scores)-min(scores)
    print("Numerical spread",spread)
    if not spread < 2.e-15:
        raise RuntimeError("Independent checks differ by at least 2e-15")
