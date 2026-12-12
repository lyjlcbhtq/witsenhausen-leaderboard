"""Independent numerical sanity checks, without importing the official scorer.

This diagnostic integrates the squared estimation loss directly. The
leaderboard evaluator remains authoritative for costs and error estimates.
"""
import json
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss

from solve import Rule, phi


def check_jacobian():
    rule = Rule(n=9, dy=.125)
    point = rule.seed()
    _, jac = rule.evaluate(point)
    rng = np.random.default_rng(123)
    err = 0
    for _ in range(4):
        direction = rng.normal(size=point.size)
        direction /= np.linalg.norm(direction)
        h = 2e-5
        plus = rule.evaluate(point+h*direction, False)[0]
        minus = rule.evaluate(point-h*direction, False)[0]
        err = max(err, np.max(abs((plus-minus)/(2*h)-jac@direction)))
    if err > 1e-8:
        raise ArithmeticError(err)
    print(f'Max Jacobian discrepancy on four test directions {err:.3g}')


def direct(spec, order, dy):
    """Piecewise quadrature in the source and a uniform grid in the observation."""
    edges = np.r_[0., spec['breakpoints'], 45.]
    a = np.asarray(spec['intercepts'])
    b = np.asarray(spec['slopes'])
    if spec['type'] != 'odd_piecewise_affine' or a[0] != 0:
        raise ValueError('Expected the continuous-at-zero odd format')
    if np.any(np.diff(edges) <= 0) or np.any(b < 0):
        raise ValueError('Invalid panel or decreasing slope')
    if np.min(np.diff(a) + np.diff(b)*edges[1:-1]) < -1e-12:
        raise ValueError('Downward jump')
    s, w = leggauss(order)
    half = np.diff(edges)[:, None]/2
    x = edges[:-1, None]+half*(1+s)
    v = a[:, None]+b[:, None]*x
    p = half*w*phi(x/5)/5
    stage1 = 2*.3**2*np.sum(p*(v-x)**2)
    v, p = v.ravel(), p.ravel()
    y = dy*np.arange(-round(54/dy), round(54/dy)+1)
    q = phi(y-v[:, None])
    density = p@q
    moment = (p*v)@q
    g = (moment-moment[::-1])/(density+density[::-1])
    mmse = 2*dy*(p@np.sum(q*(v[:, None]-g)**2, axis=1))
    return float(stage1), float(mmse)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('file', nargs='?', type=Path,
                        default=Path(__file__).with_name('controller.json'))
    args = parser.parse_args()
    check_jacobian()
    spec = json.loads(args.file.read_text(encoding='utf8'))
    for order, dy in [(12, .08), (20, .05)]:
        s, m = direct(spec, order, dy)
        print(f'order {order}, dy {dy:g}: stage1 {s:.16f}, '
              f'mmse {m:.16f}, total {s+m:.16f}')
        if abs((s+m)-.3148453266946901) > 2e-13:
            raise ArithmeticError('Cost differs from the saved evaluator result')
