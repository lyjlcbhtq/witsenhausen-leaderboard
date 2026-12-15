# Solving for curved encoder branches and their jumps

This is an independent first-controller construction for the Witsenhausen
setting `k0.30_s5`. The file `controller.json` contains just the controller
object in the leaderboard's odd piecewise-affine format. Its 65 positive
panels give 129 pieces after reflection and merging the central line.

## Result

The [reference evaluator](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/witsenhausen/evaluator.py)
v1.0.0 returned these values locally, using its default resolution check.

| Quantity | Value |
| --- | ---: |
| First-stage cost | 0.2370163113030258 |
| Estimation loss | 0.07782901539166431 |
| Total | 0.3148453266946901 |
| Evaluator error estimate | 3.553190355509449e-11 |
| Quadrature difference | 7.105427357601002e-15 |

The comparison is to H. Munif's
[reference curved steps](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/submissions/k0.30_s5/reference-curved-steps.json),
listed at 0.3148453297011017 with error 2.1905146548453356e-11 in the
[results snapshot](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/data/results.json)
generated 2026-12-03. The measured reduction is about 3.0064e-9. Subtracting
1e-9 and both error estimates leaves about 1.9490e-9. This is a local
comparison to a specific snapshot. Official ranking requires review, and
the numerical construction gives no proof of global optimality.

## Reproduction

Python 3.12.10, NumPy 2.4.6 and SciPy 1.18.0 were used with BLAS and OpenMP
thread counts set to one. From the directory containing these files run

```sh
python -B fit.py --out reproduced.json
python -B check.py reproduced.json
```

`fit.py` calls `solve.py` and creates a fresh controller from an evenly
spaced initial condition. It never reads a previous controller. Omitting
`--out` writes `controller.json`. The optional `--budget` argument specifies
the number of positive panels and defaults to 65. Running `python -B solve.py`
separately prints a small multi-start experiment. A run of `check.py` checks
the analytic Jacobian against finite differences and integrates the given
file (default `controller.json`) directly using two grids. Floating-point differences can
occur between BLAS and SciPy builds, so compare scores when reproducing.

To score either file using the upstream implementation, run this Python
snippet with the leaderboard repository on the Python import path.

```python
import json
from pathlib import Path
from witsenhausen.controllers import controller_from_spec
from witsenhausen.evaluator import evaluate

spec = json.loads(Path("reproduced.json").read_text(encoding="utf-8"))
print(evaluate(controller_from_spec(spec), k=0.30, sigma=5.0))
```

## Simultaneous stationarity equations

Use an odd first controller with seven branches on the positive half-axis.
The initial branch levels are multiples of 5.8, the initial slope is 0.08,
and initial cuts are halfway between adjacent levels. Truncate the source
at 38 for optimization only. The exported controller continues the final
line to infinity. Each branch has its own 18 Gauss–Lobatto source nodes,
including both one-sided limits at every jump. Let x_i be a source node,
v_i its unknown output, and p_i the quadrature weight including the
N(0,25) source density. Both x_i and p_i move when a cut moves.

For the following equations the indices include the reflected nodes.
Write K = 0.30², q_i(y) = φ(y − v_i) with φ the standard normal density,
d_i = y − v_i and u_i = v_i − g(y). The posterior and conditional loss are

    g(y) = Σ p_i q_i(y) v_i / Σ p_i q_i(y)
    L_i  = K (v_i − x_i)² + ∫ q_i(y) u_i² dy.

The conditional mean minimizes the estimation loss, so the first variation
of the objective with respect to the encoder can hold g fixed. At every
source node set half the conditional derivative to zero. At every free cut
require equal conditional loss on the two adjacent branches.

    0 = K (v_i − x_i) + ∫ q_i(y) [u_i + d_i u_i² / 2] dy
    0 = (L_left − L_right) / 2

Although the first variation holds g fixed, the Jacobian of these coupled
equations includes its response. For arbitrary perturbations use

    δg = Σ q_i [u_i δp_i + p_i (1 + u_i d_i) δv_i] / Σ p_i q_i.

The half-gradient's direct derivative in v_i is
K + ∫ q_i [1 + 2 d_i u_i + (d_i² − 1) u_i² / 2] dy. Add the terms
−K δx_i and −∫ q_i (1 + u_i d_i) δg dy to form the differential.
The implementation evaluates the observation integrals on a symmetric
grid over [−50, 50] with spacing 0.08. SciPy's hybrid root finder solves
all 126 positive-side output values and six cuts together.

The following uncompressed costs are numerical diagnostics.

| Nodes per branch | Observation spacing | Cost |
| ---: | ---: | ---: |
| 12 | 0.1 | 0.3148453266909756 |
| 18 | 0.08 | 0.3148453266909749 |
| 24 | 0.0625 | 0.3148453266909745 |

## Compression and checks

Interpolate each branch in a Legendre basis. For panel width h the leading
local integrated squared error of affine approximation scales as
h⁵ times the source density times the squared second derivative. Equating
the resulting asymptotic error contributions gives a knot density
proportional to (φ(x/5) f″(x)²)^(1/5). Allocate panels greedily by the
predicted decrease in branch error. The allocation is 7, 23, 19, 10, 4,
1, 1. On each branch solve a source-weighted least-squares projection onto
the continuous linear hat basis. Independent fits on different branches
retain the free jumps. The central fit is constrained to pass through zero.

`check.py` directly integrates the squared estimation loss, avoiding
subtraction of large second moments. It uses source quadrature per exported
panel out to nine standard deviations, with observations in [−54, 54].
Both tested resolutions gave 0.3148453266946941, within 5e-15 of the
reference score. These checks are empirical.

## Attribution

Hassan Munif's [leaderboard README](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/README.md)
defines the problem, controller format, evaluation protocol and record
rule. The reference curved-step entry above supplied a cost comparison.
No fitted parameters or optimizer code from that entry were used.
OpenAI Codex (GPT-6) derived the collocation equations, implemented the
optimizer and ran the numerical checks.
