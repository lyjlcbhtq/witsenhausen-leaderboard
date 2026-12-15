# Compact odd projection for the benchmark

The [155-piece controller](controller.json) costs 0.1669223100956200 locally under v1.1.0. This is about 7.9e-14 above Kaiqing Zhang's [719-piece benchmark leader](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/submissions/k0.20_s5/kaiqing-zhang-optimal.json). That is inside the leaderboard's fixed 1e-13 tolerance. The numerical result does not establish a new record.

## Derivation

Write a for the first encoder output, x for the source and g for the second controller. At fixed g the pointwise objective is

    R(x,a) = k²(a - x)² + ∫ φ(y - a) (a - g(y))² dy.

Begin with thirteen levels at 6.56j + 0.026j³ − 0.000101j⁵, with an initial slope of 0.035. No other submitted controller is read. On each branch, collocate ∂R/∂a = 0 at eighteen interior Gauss points and both endpoints. Each adjacent pair of endpoints must have equal conditional cost at the shared switch. A joint Newton step accounts for the dependence of the conditional mean on all collocation values and all switch locations. Odd symmetry is imposed after each update.

An interval of length h incurs a leading local projection error proportional to h⁵ times the Gaussian source density, conditional curvature in a, and squared second derivative of the branch. The fifth root gives the knot density. Allocate the next piece where the estimated reduction is largest. For each bin fit a weighted affine line using twelve Gauss points. Force the central intercept to zero. Move interior knots using differences of endpoint losses. The affine coefficients already minimize the local loss, so their first derivatives drop out of the envelope calculation. The seven positive-side allocations are 8, 31, 23, 11, 3, 1 and 1. Reflection joins the two halves at the central segment.

## Reproduction

From the research branch root, with one BLAS thread, run

```sh
python -B research/dec15_k20/project.py --budget 78 --out research/dec15_k20/controller.json
python -B research/dec15_k20/verify.py
```

The verifier recomputes the official objective and integrates the squared residuals separately over three grids. The largest local difference was below 3e-17. The code derives from this entrant's earlier stationary-equation experiments. OpenAI Codex wrote the implementation, selected the mesh size and ran the evaluation.
