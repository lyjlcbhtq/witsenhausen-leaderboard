"""Projection derivative checks and a short sweep around the target cost."""
import json
import sys

import numpy as np

from refine import HERE, build, compress

sys.path.insert(0, str(HERE.parent))
from check_costs import cost


def derivative_test(branches):
    errors = []
    for i, branch in enumerate(branches):
        n = 8
        x = np.linspace(branch.grid[0], branch.grid[-1], n+1)
        _, j, _, _ = branch.project(x)
        v = np.random.default_rng(i).normal(size=n-1)
        step = 1.e-4
        dv = np.r_[0., v, 0.]
        plus = branch.project(x+step*dv)[0]
        minus = branch.project(x-step*dv)[0]
        finite = (plus-minus)/(2*step)
        exact = j[1]*v + np.r_[j[0,1:]*v[1:],0.] + np.r_[0.,j[2,:-1]*v[:-1]]
        errors.append(float(np.max(abs(finite - exact))))
    if max(errors) > 5.e-10:
        raise ArithmeticError(errors)
    return max(errors)


if __name__ == "__main__":
    branches = build()
    print("Max directional discrepancy", derivative_test(branches))
    baseline = json.loads((HERE / "baseline.json").read_text(encoding="utf-8"))
    best = min(e["result"]["cost"] for e in baseline["entries"])
    saved = json.loads((HERE / "controller.json").read_text(encoding="utf-8"))
    for budget in [145, 150, 155, 156, 157, 158, 159, 160]:
        spec = compress(branches, budget)
        value = cost(.30, spec, 12, .03125)
        print(f"J {value:.17g}   difference {value-best:.4g}")
        if budget == 160:
            direct_saved = cost(.30, saved, 12, .03125)
            if len(saved["slopes"]) != budget or abs(value-direct_saved) > 2.e-15:
                raise ArithmeticError("Reproduction differs from archived result")
            print("Reproduced exact coefficient list:", spec == saved)
