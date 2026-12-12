# Nine affine cells for Witsenhausen’s counterexample

For **k = 0.1, σ = 5**, an odd controller with nine affine pieces gives a
verified cost of **0.05231961918454**. Each of the nine cells uses one
straight line. There are four jumps on each side of the origin.

## Reproduce

With Python 3.10+, NumPy and SciPy installed, run this in the directory
containing `compact.py`.

```sh
python -B compact.py
```

This writes `compact.json` next to the script. It contains the controller
object that goes inside a leaderboard submission. The program runs
offline. Its only starting data are the problem parameters and a simple
spacing formula. It does not read the reference controller or optimizer.

For a separate check, run the following Python snippet from a local copy
of the [leaderboard repository](https://github.com/hassanmunif/witsenhausen-leaderboard)
with `compact.json` in the working directory.

```python
import json
from pathlib import Path
from witsenhausen.controllers import controller_from_spec
from witsenhausen.evaluator import evaluate

spec = json.loads(Path("compact.json").read_text(encoding="utf8"))
f = controller_from_spec(spec)
print(evaluate(f, k=0.1, sigma=5.0))
```

## Method

The 13 unknowns are four positive jump locations, four outer cell
midpoint values and five line coefficients. The central line passes
through zero. Odd reflection therefore merges the two central half-cells.
The initial positive levels are `7.25 j + 0.12 j²` for `j = 0, …, 4`.
The initial jumps lie midway between levels, with all slopes equal to 0.01.

For a fixed first controller f, write g for the conditional mean of
f(X) given the noisy observation. Let φ be the standard normal density.
For a candidate output u, define

    r(u) = ∫ φ(y − u) [u − g(y)]² dy
    L(x,u) = k²(u − x)² + r(u).

Holding g fixed gives the first variation of the optimized loss because
the conditional mean already minimizes the second-stage loss. Differentiating
the density as well as the squared residual gives

    r′(u) = ∫ φ(y − u) [2(u − g(y)) + (y − u)(u − g(y))²] dy.

Set h(x) = k²(f(x) − x) + r′(f(x))/2. For each outer cell set the
conditional averages of h and of h times the local linear coordinate
to zero. On the central positive half-cell only the slope moment is
needed. Dividing by each cell's own probability keeps the rare outer
cells numerically visible. Each free jump t contributes one more equation,

    L(t, f(t−)) = L(t, f(t+)).

The nine line equations and four jump equations are solved together
using SciPy’s hybrid root finder. The posterior is recomputed at every
iteration. The positive half of the source distribution is integrated
by Gauss–Legendre quadrature within each cell and reflected. A uniform
midpoint grid handles the observation integral. The search uses 22
source nodes per cell and observation spacing 0.06. The residual
check uses 30 nodes and spacing 0.04. The numerical windows end at
|x| = 48 and |y| = 60. The submitted outer lines extend to infinity.

## Verification and interpretation

| Measurement | Value |
| --- | ---: |
| First-stage cost | 0.04498870189376 |
| Estimation error | 0.00733091729079 |
| Total cost, reference evaluator v1.0.0 | 0.05231961918454 |
| Evaluator error estimate | 9.98 × 10⁻¹² |
| Total cost, separate integration of squared residuals | 0.05231961918454 |

The separate integral used two resolutions, 22 source nodes with
observation spacing 0.05 and 32 nodes with spacing 0.025. Both agreed
with the evaluator to within 2 × 10⁻¹⁴. The search residual before
rounding was below 10⁻¹³. This is numerical evidence for a stationary
controller. Global optimality is open.

[H. Munif’s 49-piece reference controller](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/submissions/k0.10_s5/reference-curved-steps.json)
scores about 0.05231961922290. The nine-piece cost is smaller by about
3.84 × 10⁻¹¹. Under the [record rule](https://github.com/hassanmunif/witsenhausen-leaderboard#how-verification-works)
the two results **tie**. The practical advantage is using 40 fewer
affine pieces. The comparison uses Munif’s evaluator. OpenAI Codex
derived and implemented this separate stationarity solver and checked
its numerical results.
