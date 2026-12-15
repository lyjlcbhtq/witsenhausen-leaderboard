# Smaller controllers for all five settings at σ = 5

The aim is to reduce the number of affine pieces while retaining the leading cost to the precision used by the [leaderboard](https://github.com/hassanmunif/witsenhausen-leaderboard/tree/f396dba8eec16b708af7fc7ab18723e5f8560627). These are numerical calculations. The best published values remain slightly lower in all five cases.

| k | Published leader, pieces | This calculation, pieces | Local cost | Method and reproduction |
| --- | ---: | ---: | ---: | --- |
| 0.10 | 719 | 33 | 0.052319619095150524 | [Geometric levels and adaptive cells](dec15_k10/) |
| 0.20 | 719 | 155 | 0.1669223100956200 | [Free switches and weighted projection](dec15_k20/) |
| 0.30 | 719 | 319 | 0.31484532669108456 | [Lobatto and free knots](dec15_k30/) |
| 0.40 | 720 | 432 | 0.4776709547317348 | [Central jump](dec15_k40/) |
| 0.50 | 720 | 600 | 0.6409911853410300 | [Central jump](dec15_k40/) |

The published leader is Kaiqing Zhang in each setting at commit [f396dba](https://github.com/hassanmunif/witsenhausen-leaderboard/blob/f396dba8eec16b708af7fc7ab18723e5f8560627/data/results.json). Each candidate is within 1e-13 of the published cost, before adding integration error estimates. The reference implementation groups such scores under one rank. The record still belongs to the earlier solution. A tie at this numerical precision does not imply equal exact costs or global optimality.

This branch is for reproduction. Only the five controller JSONs are proposed upstream. Run the commands in each linked directory from the repository root with Python, NumPy and SciPy and one BLAS thread. The calculations use the repository's unmodified evaluator v1.1.0 alongside direct numerical checks. OpenAI Codex developed and ran the calculations for lyjlcbhtq.
