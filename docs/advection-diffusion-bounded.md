# Prescribed upper bounds and safeguarded convergence

This extends the serial [flux-correction prototype](advection-diffusion-limited.md).
It adds an explicit upper-bound option and optional safeguarded Anderson
acceleration. Neither option changes the maintained transport solver or its
SUPG default. The prototype remains research tooling.

## Bound contract

For a problem with a justified scalar maximum U, set `upper_bound=U`.
The positivity limiter already constrains outgoing antidiffusive flux.
The upper-bound option also sums incoming fluxes and limits them by
(U-p_i)/W_i, using the source-inclusive predictor p and fixed diagonal
weight W. One limiter is applied to each undirected edge, preserving
antisymmetry. Both its receiving and donating constraints are respected.

There is no concentration clipping or source modification. Invalid initial
data and predictors outside the prescribed interval raise errors. Bounds
and accepted extrapolations use an absolute tolerance of 1e-12 in these
normalized tests. A declared physical bound is not sufficient by itself:
the implementation also needs a compatible low-order predictor.

Source-free 0/1 inlet fronts have a known invariant range [0,1].
Emission-driven runs do not acquire an arbitrary cap; `upper_bound=None`
retains their prior behavior. A cap of two for a manufactured source case
works on the coarse mesh but fails on finer meshes with the original
predictor, as recorded below.
This is not a general source-compatible maximum-principle algorithm.

## Convergence treatment

Use `acceleration="anderson"` to request the short-memory difference form
of Anderson acceleration; see
[Walker, Algorithms and Implementations](https://users.wpi.edu/~walker/Papers/anderson_accn_algs_imps.pdf)
and [Walker and Ni (2011)](https://doi.org/10.1137/10078356X).

The implementation keeps six differences of iterates and fixed-point
steps. A least-squares proposal is accepted only if its values and predictor
satisfy the prescribed bounds and the actual nonlinear residual decreases.
Backtracking reduces an unacceptable proposal. Otherwise, the defined
relaxed fixed-point update is used. These safeguards do not change the
flux equation or its residual tolerance. They are additional experimental
safeguards, not a convergence theorem for this PDE.

The tested recipes use relaxation 0.45 and 0.225, with the same 1e-10
relative nonlinear residual target and 50,000-iteration maximum.
A 0.9 acceleration trial still stalled. The bound-limited unaccelerated
0.45 control also failed within 50,000 iterations, at residual 0.0895.
The choice of relaxation remains explicit; there is no automatic method
switch or relaxed acceptance.

## Front results on 2026-11-26

All eight front runs converge, remain in [0,1] within 1e-12 and meet the
unchanged residual criterion.

| D [m²/s] | Grid | Iterations, omega=0.45 | Iterations, omega=0.225 | Field L2 difference |
| --- | --- | ---: | ---: | ---: |
| 0.001 | 16×16 | 439 | 936 | 8e-11 |
| 0.001 | 32×32 | 403 | 671 | 2.68e-11 |
| 0.0001 | 16×16 | 657 | 1028 | 1.09e-10 |
| 0.0001 | 32×32 | 881 | 1431 | 8.96e-11 |

The older positivity-only tests had overshoots of 1.7–1.9%, and the
hardest fronts missed the residual target. These prescribed-bound runs
resolve those two failures for the tested source-free cases.

For these fronts, the exact section-integrated concentration is constant
along x: integrating the source-free PDE across the zero-flux side walls
gives C'-D C''=0, and zero outlet diffusive flux gives C'=0.
Measured section deviations are at most 0.0577% of the inlet integral.
Numerical reaction budgets close within 1.2e-10 relative error.
Neither metric establishes full pointwise front accuracy.

The 32×32 hard-front profile was visually inspected. Saved field extrema
match the solve diagnostics; upper-bound excesses stay below 9.1e-13.
No saved values were clipped.

## Source-driven checks with the original predictor

The source-balanced affine problem with exact solution c=x and cap U=1
has L2 error 1.97e-11 with acceleration. Uncapped smooth variable-diffusion
refinement retains rates 2.0351 and 2.0089.

For the smooth manufactured problem whose exact maximum is two:

| Grid | Explicit cap U=2 |
| --- | --- |
| 8×8 | Converges; L2 error 0.01231 |
| 16×16 | Aborts: low-order predictor exceeds the cap |
| 32×32 | Aborts: low-order predictor exceeds the cap |

The cap is physically valid for that exact solution. The failures reflect
a limitation of this numerical predictor, not invalid physical data.
They are retained, without clipping the predictor or changing the source.
Uncapped source runs continue to pass their accuracy checks.
The optional [source-aware graph extension](advection-diffusion-source-bounds.md)
now resolves these manufactured-source failures through 64×64 while retaining
approximately second-order accuracy. It is a separate experimental option;
this original-predictor study and its recorded failures remain reproducible.
Neither result establishes general applicability to emissions.

## Reproduce and status

From the repository root in real Float64 DOLFINx 0.11, with SciPy and
Matplotlib:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_bounded
python -m pytest tests/test_advection_diffusion_bounded.py -q
```

The study writes the successful scoped front/accuracy results and the
failed capped-source probes. It exits nonzero because general validation
does not pass. The selected regression suite had 25 passes, two
distributed-only skips and the historical expected upper-bound failure
for the uncapped positivity-only default. That expected failure remains
correct: new bounds are opt-in, not silently imposed on older cases.

The [numerical audit](validation/advection-diffusion-bounded.json) records
the successful and failed controls, source probes, saved fields, exact
source identities, tests and server archive. The maintained solver is
unchanged. Serial scope, source compatibility, sharper-case robustness
and actual pointwise accuracy still limit promotion; MPI/public API
integration remains deferred.
