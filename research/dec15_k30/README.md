# Adaptive Lobatto projection for k = 0.30 and σ = 5

The [controller](controller.json) has 319 affine pieces. The December 15
local run of the [reference evaluator](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/witsenhausen/evaluator.py)
v1.1.0 gives J = 0.31484532669108456. The score is slightly higher than the
published leader's. The difference falls inside the fixed tolerance even
before adding the two error estimates.

| Quantity | Value |
| --- | ---: |
| First-stage cost | 0.23701631130358647 |
| Estimation loss | 0.07782901538749808 |
| Error estimate | 2.0075180958332422e-14 |
| Quadrature difference | 9.71445146547012e-17 |
| Published record, Kaiqing Zhang, 719 pieces | 0.31484532669099385 |
| Difference above record | 9.070522111187529e-14 |
| Fixed tolerance | 1.0e-13 |
| Fixed tolerance plus both error estimates | 1.5006831888638607e-13 |

[Verification](verification.json) includes a local replay of the official
ranking functions on the six [published results](baseline.json) plus this
candidate. The candidate ties for first in that comparison. The record stays
with Kaiqing Zhang. Only the leaderboard maintainers can confirm a new
submission and its official rank. These numerical checks give no proof of
global optimality.

## Construction

[The original solver](../k30/README.md) starts from seven equally spaced
levels on the positive half-line. No other controller's coefficients enter
the computation. The new run uses 22 Gauss–Lobatto nodes per branch, a
source cutoff of 42, an observation step of 1/16 and a final Newton
correction. The stationarity residual was below 7e-15. The raw collocation
objective is a diagnostic for the smooth solution on a truncated grid.

[refine.py](refine.py) projects each smooth branch onto linear pieces with
movable knots. To derive the weights, hold the optimal decoder fixed and
write the conditional loss as K(v−x)² + R(v), with K = 0.3². Differentiate
the encoder stationarity equation 2K(f(x)−x) + R′(f(x)) = 0. This gives

    K + R″(f(x))/2 = K/f′(x).

Thus the half-curvature of the conditional loss determines a local weight

    w(x) = 2 p_X(x) K/f′(x)   for x ≥ 0.

The factor 2 accounts for reflection. This is a projection metric. The
final score recomputes the decoder. The initial knot density scales as
(w(x) f″(x)²)^(1/5). A 20-point Gauss–Legendre rule fits each interval by
weighted least squares. Subtracting the chord before fitting preserves
small residuals. The first line passes through zero.

For an interior knot t, the derivative of the sum of best-fit losses is
w(t) times the difference of the two squared endpoint residuals. Joining
adjacent fits makes this derivative vanish. Differentiating the two-parameter
normal equations at each endpoint gives a tridiagonal Newton system for
the joins. Jumps between different smooth branches are retained. Moving
one piece between branches is accepted when it reduces the predicted
loss. The final allocation is 17, 57, 48, 26, 9, 2, 1. Reflection merges
the central line, giving 2 × 160 − 1 = 319 pieces. The last line extends
to infinity.

## Reproduction

These commands run from the repository root with the
[reference code at f396dba](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/f396dba8eec16b708af7fc7ab18723e5f8560627)
and this research directory. The original [k30](../k30/) solver and
[check_costs.py](../check_costs.py) must be present alongside this
directory. The reported run used Python 3.12, NumPy 2.4.6 and SciPy
1.18.0 with BLAS and OpenMP set to one thread.

    python -B research/dec15_k30/refine.py --out reproduced.json
    python -B research/dec15_k30/sweep.py
    python -B research/dec15_k30/verify.py --judge . --infile reproduced.json

The judge directory must contain the v1.1.0 evaluator, scripts/score_all.py
and data/settings.json. Omit --infile to check the archived controller.
On the original machine the regenerated coefficient list was identical.
Floating-point differences across BLAS builds are possible.

[sweep.py](sweep.py) checks the join Jacobian against directional finite
differences and integrates nearby piece budgets directly. The largest
Jacobian discrepancy across seven branches was 4.79e-11. The 311-piece
case had a cost gap of 1.010e-13 and the 313-piece case a gap of 9.842e-14.
The retained 319-piece version leaves more room below the fixed tolerance.

[verify.py](verify.py) checks controller size, score validity, an alternate
integration grid, and three separate direct integrations. The direct
integrations use Gauss–Legendre quadrature in the source, a uniform grid
in the observation, and the squared residual from the conditional mean.
All comparison values were within 5.56e-17 of the reference score.

[The public results snapshot](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/main/data/results.json)
was generated on 2026-12-15 at 01:35:42 UTC. Its blob SHA is
98c1fdaf5b772eefb59b7c727250ec6a8b9c1048. Only the ranking fields for
this setting are saved locally. The published results are used for
comparison after fitting.

OpenAI Codex (GPT-6) derived the projection method, implemented the
optimizer and performed the numerical and ranking checks.
