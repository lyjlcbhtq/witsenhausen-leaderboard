"""Independent direct integration, without invoking the leaderboard evaluator."""
import json
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent


def phi(x):
    return np.exp(-.5*x*x) / np.sqrt(2*np.pi)


def cost(k, controller, order, step):
    """Gauss-Legendre in X, then integrate conditional variance on a symmetric Y grid."""
    knots = np.r_[0., controller["breakpoints"], 46.]
    widths = np.diff(knots)
    assert np.all(widths>0)
    a, b = [np.array(controller[name])[:,None] for name in ("intercepts","slopes")]
    assert a[0,0] == 0
    assert controller["type"] == "odd_piecewise_affine"
    # Split long tail intervals as well as the five wide k=.1 cells.
    count = np.maximum(1,np.ceil(widths/1.8).astype(int))
    x0 = np.concatenate([np.linspace(lo,hi,n,endpoint=False)
                         for lo,hi,n in zip(knots,knots[1:],count)])
    h = np.repeat(widths/count,count)[:,None]*.5
    t,w = roots_legendre(order)
    x = x0[:,None] + h*(1+t)
    wt = (2*h*w*phi(x/5)/5).ravel()
    f = (np.repeat(a,count,axis=0)+np.repeat(b,count,axis=0)*x).ravel()
    stage1 = k*k*np.dot(wt,(x.ravel()-f)**2)
    y = step*np.arange(-round(54/step),round(54/step)+1)
    # Block the observations so intermediate arrays stay small.
    mmse = 0.
    for split in np.array_split(y,len(y)//48+1):
        hi = phi(split[:,None]-f)
        lo = phi(split[:,None]+f)
        g = ((hi-lo)@(f*wt))/((hi+lo)@wt)
        mmse += (.5*step)*np.sum((hi*(g[:,None]-f)**2+lo*(g[:,None]+f)**2)@wt)
    return float(stage1+mmse)


if __name__ == "__main__":
    for p in [10,30,40,50]:
        name = {10:"compact.json",30:"controller.json"}.get(p,"fit-28.json")
        spec = json.loads((HERE/f"k{p}"/name).read_text(encoding="utf-8"))
        a = cost(p/100,spec,10,.0625)
        b = cost(p/100,spec,12,.03125)
        assert abs(a-b)<5e-12
        print(f"{p/100:.2f}   {a:.16f}   {b:.16f}   gap {abs(a-b):.2e}")
