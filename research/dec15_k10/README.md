# A 33-piece controller at k = 0.10, sigma = 5

The first controller in [controller.json](controller.json) has 33 affine
pieces and ten jumps. Its local cost under evaluator v1.1.0 is
**0.052319619095150524**, with estimated error **1.0713e-15**.

[Kaiqing Zhang's 719-piece controller](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/submissions/k0.10_s5/kaiqing-zhang-optimal.json)
has a reported cost of 0.05231961909506426. The 33-piece cost is higher
by 8.6264e-14. This is inside the fixed 1e-13 part of the
[record tolerance](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/f396dba8eec16b708af7fc7ab18723e5f8560627#how-verification-works),
even before adding either evaluation error. This numerical tie saves
686 pieces. The earlier record stands. Global optimality and the
smallest possible number of pieces remain open.

## Reproduction

Run these commands from the repository root with NumPy and SciPy installed.
The local check used Python 3.12, NumPy 2.4.6 and SciPy 1.18.0.

```sh
python -B research/dec15_k10/solve.py
python -B research/dec15_k10/verify.py .
```

The solver regenerates the controller file from the problem parameters.
Its only inputs are the geometric initial guess and the numerical settings
in the script. The dot in the second command selects the repository root
containing the upstream evaluator. Omit the dot for a standalone check
using only NumPy. The last digits may depend on the platform.

## Smooth approximation

On the positive half-axis start with six levels at 7.3 j + 0.11 j^2
for j = 0 through 5 and place cuts halfway between levels. Use five
Chebyshev coefficients per cell. The central cell uses odd degrees
1 through 9, and the others use degrees 0 through 4 in local coordinates.
Odd reflection supplies the negative half-axis.

Recompute the posterior mean g(y) on every solver call. For a candidate
output u and standard normal density phi, define

    r(u)  = integral phi(y-u) (u-g(y))^2 dy
    L(x,u) = 0.01 (u-x)^2 + r(u).

Since g is the conditional mean, its variation cancels from the first
variation of the expected cost. The derivative of r with g held fixed is

    r'(u) = integral phi(y-u) [2(u-g(y)) + (y-u)(u-g(y))^2] dy.

Set the Gaussian-weighted moments of 0.01 (f(x)-x) + r'(f(x))/2
against each of the five basis functions to zero in every cell. Divide by
the cell mass to keep the outer equations well scaled. At each free cut t,
equate the two values of L(t,u) obtained from the neighboring cells.

The 35 equations use 22 Gauss-Legendre source nodes per positive cell
up to x = 48 and observation midpoint spacing 0.06 up to y = 64.
Rechecking with 32 source nodes and spacing 0.04 gave a largest absolute
residual of 1.88e-13. The finite windows apply only to the numerical
integrals. The last affine pieces of the exported function extend to infinity.

## Placing the affine pieces

Subtract each cell's affine trend to resolve its small curvature. For
an interval of length h the leading squared projection error scales
as source density times squared curvature times h^5. Initialize knots
at equal increments of the integral of the fifth root of density times
squared curvature. Fit each line by Gaussian-weighted least squares,
with the first constrained to pass through zero. Move the internal knots
until adjacent fitted lines meet. This makes the boundary terms in the
derivative of the squared projection error vanish.

Starting with one piece per positive cell, assign each additional piece
to the cell with the largest decrease in integrated squared projection
error after refitting. This proxy allocates [2, 7, 4, 2, 1, 1] pieces
for the default budget of 17. Reflection merges the two halves through
the origin. The upstream evaluator scores the resulting function directly.

| Positive budget | Total pieces | Evaluator v1.1.0 cost | Gap to 719 pieces |
| --- | --- | --- | --- |
| 15 | 29 | 0.05231961909521336 | 1.4910e-13 |
| 16 | 31 | 0.052319619095182006 | 1.1775e-13 |
| 17 | 33 | 0.052319619095150524 | 8.6264e-14 |
| 18 | 35 | 0.05231961909512448 | 6.0223e-14 |

An optional integer argument to solve.py selects the positive budget.
Every run replaces controller.json. Run without arguments to restore
the 33-piece solution.

## Independent check

[verify.py](verify.py) rebuilds the joint distribution of the source and
observation by quadrature on the actual affine intervals. It integrates
the squared estimation residual directly. It uses Gauss-Legendre
observation panels of width one and no optimizer code.

| Source nodes per piece | Source cutoff | Observation nodes per panel | Total cost |
| --- | --- | --- | --- |
| 20 | 48 | 20 | 0.05231961909515044 |
| 32 | 52 | 24 | 0.052319619095150496 |
| 48 | 54 | 32 | 0.05231961909515052 |

The maximum spread including the upstream result was 8.33e-17 in the
local run. This measures agreement between numerical methods.
The upstream evaluator reported first-stage cost 0.04498870148033179
and estimation cost 0.007330917614818739.

OpenAI Codex developed this calculation from the author's earlier
nine-piece stationarity calculation and curvature-based projection work.
The solver uses no published controller coefficients or imported
optimization code from another submission.
