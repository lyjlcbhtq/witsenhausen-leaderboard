# Four first-controller calculations for the Witsenhausen leaderboard

This branch contains the computation behind a submission to the [Witsenhausen leaderboard](https://github.com/hassanmunif/witsenhausen-leaderboard). Only controller JSON files belong on the submission branch. The results below use the upstream evaluator v1.0.0 with σ = 5 at [138019d](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/138019d56ec14c514e82b6371568709db2d4c77e). They are local comparisons. They imply neither optimality nor a decision by the maintainer.

| k | Pieces | Default evaluator | Prior verified cost | Within the site's rule |
|---:|---:|---:|---:|---|
| 0.10 | 9 | 0.052319619184543 | 0.052319619222900 | Tie with 40 fewer pieces |
| 0.30 | 129 | 0.314845326694690 | 0.314845329701102 | Clears the improvement threshold |
| 0.40 | 335 | 0.477670955531237 | 0.477670964050702 | Clears the improvement threshold |
| 0.50 | 391 | 0.640991185417859 | 0.640991223592654 | Clears the improvement threshold |

The threshold is 1e−9 plus the two estimated absolute errors. The benchmark setting k = 0.20 is deliberately excluded. No qualifying improvement was found there.

## Reproduce

Use Python 3.12, NumPy and SciPy. Run from the root of this branch. Single-threaded BLAS is recommended. Last digits of optimizer output may vary by platform.

```sh
python research/k10/compact.py
python research/k30/fit.py --out research/k30/reproduced.json
python research/k30/check.py research/k30/reproduced.json
python research/slopes.py 40 8 16 28
python research/slopes.py 50 8 16 28
python research/check_costs.py
```

The last command checks the committed candidates by direct integration of the squared estimation error. It does not call the leaderboard evaluator. It splits long affine cells, integrates the normal source with orders 10 and 12 and computes the posterior on uniform observation grids of step 1/16 and 1/32. For each candidate both answers agree with the default evaluator within 2e−13. A coarser 1/8 grid was insufficient at k = 0.10, where the posterior transitions are sharp.

## Three numerical approaches

- **0.10** · [Thirteen equations](k10/README.md) determine an odd controller with only nine affine cells, initialized geometrically. The goal is a compact tie.
- **0.30** · [Collocation](k30/README.md) solves for encoder values and moving jumps in one system. A curvature-adapted spline reduces the output to a finite number of affine panels.
- **0.40 and 0.50** · [Joint optimization](slopes.py) starts from Hassan Munif's reference-curved-steps controllers at [0.40](../submissions/k0.40_s5/reference-curved-steps.json) and [0.50](../submissions/k0.50_s5/reference-curved-steps.json). It finds jumps of magnitude above 1, discards interior knots, and samples each branch on a new grid. Individual branch endpoints may move independently in output space. Input jump locations are shared by the two neighboring intervals. Three solves refine the grid from 8 to 16 to 28 divisions per branch.

### Differentiating the moving grid

Let an input quadrature node be x = l + u(r − l), with fixed normalized coordinate u, encoder value f and source weight m proportional to (r − l) φ(x/5). For a fixed decoder g, integrate the loss

```text
L(x,f) = k²(f−x)² + ∫ φ(y−f) (f−g(y))² dy.
```

Compute g as the conditional mean for the current quadrature rule. Its derivative with respect to the encoder cancels by conditional orthogonality. The derivative of the integrand in f is φ(y−f) [2(f−g) + (y−f)(f−g)²]. Integrate contributions from both signs of the encoder on the positive observation half-axis. Scatter into the two neighboring output nodes using linear basis weights.

For the input breakpoints, moving a node changes both mass and stage-one cost. With D = m [2k²(x−f) − xL/25], the left and right derivatives are (1−u)D − mL/(r−l) and uD + mL/(r−l). Add derivatives from adjoining intervals. Scale the optimization variables by the square root of the local mass or jump density, and run L-BFGS-B. A central finite difference checks a deterministic joint direction before each solve. Final scores are computed by the original evaluator on the exported controllers. The training quadrature is only an optimization aid.

## Credit

The leaderboard, evaluator, baselines and problem description are due to their respective authors. H. Munif's reference parameters provide explicit warm starts for 0.40 and 0.50 only. The other two constructions use independent initializations. OpenAI Codex derived, implemented and checked the submitted methods. Files in this directory document this contribution separately from the upstream code.
