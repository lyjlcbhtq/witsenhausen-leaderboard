# Fewer affine panels for two Witsenhausen controllers

At σ = 5, these odd first controllers trade a small increase in cost for a reduction in the number of affine pieces. Both local scores fall within the existing first-place tie margin. Neither score sets a record. The 720-piece comparisons use the [published results](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/data/results.json) and the [record rule](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/data/settings.json) at the same revision as the evaluator.

| k | Controller | Pieces | Local cost | 720-piece cost | Increase | Allowed tie margin |
|---|---|---:|---:|---:|---:|---:|
| 0.40 | [k40.json](k40.json) | 432 | 0.4776709547317348 | 0.47767095473165827 | 7.65e−14 | 1.81e−13 |
| 0.50 | [k50.json](k50.json) | 600 | 0.64099118534103 | 0.6409911853409428 | 8.72e−14 | 2.17e−13 |

The margin equals 1e−13 plus both evaluation errors. Both increases also fit within the fixed 1e−13 term alone. These choices reduce the number of pieces by 40% and 16.7%. The optimizer does not establish minimum panel counts or global optimality.

## Reproduction

Use the root of the [original repository](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/f396dba8eec16b708af7fc7ab18723e5f8560627) with this folder under `research/dec15_k40/`. The scripts require only NumPy and SciPy in addition to the repository's Python package. Tested with Python 3.12.10, NumPy 2.4.6, SciPy 1.18.0 and single-threaded BLAS.

```sh
python research/dec15_k40/verify.py --k .4
python research/dec15_k40/verify.py --k .5
python research/dec15_k40/phase_mesh.py --k .4 --out reproduced40.json
python research/dec15_k40/phase_mesh.py --k .5 --out reproduced50.json
python research/dec15_k40/verify.py --k .4 --input reproduced40.json
python research/dec15_k40/verify.py --k .5 --input reproduced50.json
```

The first two commands check the committed controllers. The last four regenerate and check both files. Floating-point libraries can change the final digits. The optional `--budget` counts panels on the positive half-axis only. The default budgets of 216 and 300 give the full counts above because the encoder jumps at zero. The JSON files describe just the controller object.

## Phase and free switches

The geometric initialization places output levels at a linear plus cubic spacing in the level index. At both settings, a jump at zero gives a lower cost in our calculations than a branch centered at zero. We keep seven positive branches and use 18 interior Gauss–Legendre samples plus both one-sided endpoints per branch. Observation nodes use a uniform midpoint grid on the positive axis and both signs of the likelihood. No fitted controller or published breakpoint is used to initialize this solve.

For a fixed posterior mean g and source coordinate x, write

```text
L(x,v) = k²(v−x)² + ∫ φ(y−v) (v−g(y))² dy.
```

Newton's method solves half the derivative of L with respect to v at each node, plus half the difference of the two one-sided values of L at every moving switch. The decoder is recomputed from the current encoder on each iteration. Its response to a vertical perturbation and to mass moving across a switch is included in the Newton matrix. The samples then move with their intervals, using the local slope f′ = k²/H, where H denotes half the second derivative of L in v at fixed g. Residuals measure this discretized stationary system only.

## Free internal knots

For compression we approximate the local excess loss by a weighted squared error. The weight on the positive half-axis is

```text
W(x) = 2 φ(x/5) H(x)/5 = 2 φ(x/5) k² / (5 f′(x)).
```

This uses the curvature of the frozen-decoder loss. It is a design heuristic. The final score uses the optimal decoder of the exported affine controller. On a short panel of length h, projection of a quadratic onto lines has leading loss W(f″)²h⁵/720. We integrate the fifth root of this coefficient to distribute knots, assign the integer panel counts by marginal loss reduction and place each inflection inside a panel.

Each panel initially receives its own weighted least-squares line. Subtracting the secant before regression preserves accuracy on short panels. A second Newton solve moves the internal knots until adjacent fitted line values agree. Differentiating the normal equations with respect to either endpoint gives a tridiagonal Jacobian. At a joined solution, moving a knot has zero first-order effect on the weighted projection loss because the squared residuals coincide there. The original large jumps remain independent. The positive panel allocations are `57, 70, 51, 26, 9, 2, 1` and `95, 87, 62, 36, 15, 4, 1`.

## Checks and attribution

[check40.json](check40.json) and [check50.json](check50.json) contain scores from the unmodified [v1.1.0 evaluator](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/witsenhausen/evaluator.py), including its error estimates. A second calculation uses direct integration of the two nonnegative costs with source quadrature orders 8 and 12 and observation steps 0.065 and 0.043. It operates on the serialized controllers and avoids the evaluator's analytic truncated-Gaussian moments. Both independent values agree with the evaluator to within 2e−16 on these files.

The method builds on our earlier [moving-switch Newton experiments](https://github.com/lyjlcbhtq/witsenhausen-leaderboard/blob/d28db54f58b7719a1dcd0b45eb21091de7c87b81/research/k20/stationary.py) and [curvature-based panel allocation](https://github.com/lyjlcbhtq/witsenhausen-leaderboard/blob/d28db54f58b7719a1dcd0b45eb21091de7c87b81/research/k30/fit.py). This version adds a folded posterior response, an inverse-slope loss metric and a free-knot matching solve. OpenAI Codex developed, implemented and checked the numerical method. The problem description, reference scores and evaluator are from the upstream Witsenhausen leaderboard.
