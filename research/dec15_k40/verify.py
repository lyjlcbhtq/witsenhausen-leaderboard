"""Re-score the exported JSON with v1.1.0 and direct independent quadrature."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np
from scipy.special import roots_legendre

HERE = Path(__file__).resolve().parent
JUDGE = HERE.parents[1]
REF = {40:(.47767095473165827, 4.559155438203729e-14),
       50:(.6409911853409428, 6.116075951754204e-14)}


def normal(u):
    return np.exp(-.5*u*u)/np.sqrt(2*np.pi)


def direct(spec, k, order, dy):
    # Integrate the two nonnegative losses themselves, independently of the
    # judge's closed-form truncated normals and posterior variance integral.
    assert spec['type']=='odd_piecewise_affine'
    cuts, a, b = (np.array(spec[key]) for key in ('breakpoints', 'intercepts', 'slopes'))
    grid = np.unique(np.r_[0.,cuts,np.arange(1.,53.)])
    z, w = roots_legendre(order)
    h = np.diff(grid)*.5
    x = (grid[:-1,None]+h[:,None]*(z+1.)).ravel()
    p = (h[:,None]*w).ravel()*normal(x/5.)/5.
    i = np.searchsorted(cuts,x)
    v = a[i]+b[i]*x
    energy = k*k*2*np.dot(p,(v-x)**2)
    costs = []
    y = (np.arange(round(60./dy))+.5)*dy
    for j in range(0,len(y),40):
        yi = y[None,j:j+40]
        f = v[:,None]
        q, m = normal(yi-f), normal(yi+f)
        g = ((p*v)@(q-m))/(p@(q+m))
        costs.extend((p@(q*(f-g)**2+m*(f+g)**2)).tolist())
    return float(energy+2*dy*math.fsum(costs))


def check(code, path, judge=JUDGE):
    sys.path.insert(0, str(judge))
    from witsenhausen import evaluate, controller_from_spec
    data = path.read_bytes()
    spec = json.loads(data)
    k = code/100.
    f = controller_from_spec(spec)
    tiny = np.nextafter(f.breakpoints, -np.inf)
    assert np.all(f.slopes>0) and np.min(f(f.breakpoints)-f(tiny))>=-1e-12
    independent = [direct(spec,k,8,.065), direct(spec,k,12,.043)]
    r = evaluate(f,k,5.)
    assert r.evaluator_version=='1.1.0'
    assert max(abs(i-r.cost) for i in independent) < 3e-15
    best, prior_error = REF[code]
    margin = 1e-13 + prior_error + r.error_estimate
    diff = r.cost - best
    out = dict(filename=path.name,sha256=hashlib.sha256(data).hexdigest(),
               official=r.to_dict(), direct=independent, reference=best,
               prior_pieces=720, prior_error=prior_error, margin=margin,
               difference=diff, tie_slack=margin-abs(diff))
    return out


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--k', required=True, type=float, choices=[.4,.5])
    ap.add_argument('--input', type=Path)
    ap.add_argument('--judge', type=Path, default=JUDGE)
    ap.add_argument('--report', type=Path)
    args = ap.parse_args()
    code = round(args.k*100)
    src = args.input or HERE/f'k{code}.json'
    result = json.dumps(check(code,src,args.judge), indent=2)
    if args.report:
        args.report.write_text(result+'\n',encoding='utf8')
    print(result)
    report = json.loads(result)
    assert report['tie_slack'] > 0 and report['official']['n_pieces'] < report['prior_pieces']
