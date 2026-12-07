# Sharp-front and inlet-flux stress study

This study tests two unresolved limits of the serial
[positivity-only prototype](advection-diffusion-limited.md). It does not modify
the prototype or maintained solver. Its physical validation fails; these
failures block promotion to a solver option.

## Sharp inlet and positive overshoots

The unit-square channel has constant velocity (1,0), zero source and a
nodally interpolated 0/1 step at the inlet. Diffusive flux is zero on the
sides and outlet. The continuous solution must stay in [0,1].
For the positive part w=(c-1)+, the steady energy identity has nonnegative
diffusion energy and outgoing advective boundary energy, with zero inlet
test data. Thus an interior overshoot above one is not physical.

| D [m²/s] | Grid | Relaxation | Result |
| --- | --- | --- | --- |
| 0.001 | 16×16 | 0.05 | Converged; maximum 1.0193175 |
| 0.001 | 32×32 | 0.05 | Converged; maximum 1.0166795 |
| 0.0001 | 16×16 | 0.005 | Residual target not reached in 50,000 iterations |
| 0.0001 | 32×32 | 0.005 | Residual target not reached in 50,000 iterations |

The converged fronts exceed the upper bound by 1.93% and 1.67%.
Their minima satisfy the lower bound to round-off. The low-order graph
controls stay in [0,1]. Lower-bound limiting therefore does not establish
a maximum principle.

The harder cases finish with relative nonlinear residuals 7.39e-4 and
6.66e-4, above the unchanged 1e-10 target. This is failure within the
declared iteration budget, not proof that no stationary solution exists.
No unconverged iterate is presented as a solution.

## Independent physical inlet-flux reference

For the positive Gaussian source and D=0.003, integrate concentration over y.
Zero lateral diffusive flux gives

```
C'(x) - D C''(x) = S(x),   C(0)=0,   C'(1)=0
S(x) = 0.1 sqrt(pi) erf(5) exp(-((x-0.25)/0.1)^2)
```

An integrating factor applied to C' gives the exact outward inlet flux

```
F_in = D C'(0) = integral_0^1 exp(-x/D) S(x) dx.
```

It is 1.20465151658e-6 mass units/s, compared with total source
0.0314095341485. The outlet advective flux is total source minus F_in.
Independent boundary-value ODE collocation agrees with the inlet reference
to relative difference 7.05e-12.

This reference is for section-integrated fluxes. It does not establish
pointwise 2D concentration accuracy.

| Mesh | First inlet-cell width [m] | Inlet reaction flux | Reaction error relative to exact inlet flux | Gradient error relative to exact inlet flux |
| --- | ---: | ---: | ---: | ---: |
| 12×8 uniform | 0.0833333 | -0.000258112 | 2.15e+04% | 2.02e+03% |
| 24×16 uniform | 0.0416667 | -1.23121e-06 | 202% | 134% |
| 48×32 uniform | 0.0208333 | 4.44865e-07 | 63.1% | 58.2% |
| 64×32 graded | 0.0012033 | 1.20094e-06 | 0.308% | 2.89% |
| 128×32 graded | 0.000592248 | 1.20372e-06 | 0.0772% | 1.44% |

The finest uniform grid has a small overall BC flux discrepancy, 0.00465%
of the source, while the inlet reaction flux is still wrong by 63.1%.
The physical inlet signal itself is only about 0.00384% of the source.
Overall mass-budget percentages can therefore hide poor inlet accuracy.

Targeted refinement uses x=(exp(4 xi)-1)/(exp(4)-1) on a rectangular mesh.
It preserves the same domain and source, without changing the numerical
method. On 128×32 cells the inlet reaction error is 0.0772%; the raw
gradient estimate has 1.44% error. Both pass the declared 5% inlet-flux
criterion. This supports local boundary resolution for this controlled
case, not a general result for city meshes.

## Conservation versus source quadrature

The assembled reaction budgets close within 1e-8 relative error on all
tested meshes. On the coarsest uniform source grid, degree-six source
quadrature differs from independent degree-ten integration by about
2.03e-6 relative error, exceeding the 1e-6 source-quadrature criterion.
The independent-source budget discrepancy tracks that quadrature error.
It is retained separately from nonlinear residual and flux-conservation
checks.

## Reproduce and interpret the tests

Use the real Float64 DOLFINx 0.11 environment with SciPy and Matplotlib,
from the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_stress
python -m pytest tests/test_advection_diffusion_stress.py -q
```

The study saves all completed cases and then exits nonzero when its physical
criteria fail. This is the expected outcome for the current prototype.
Plots and XDMF fields are exported only for converged sharp-front cases,
without concentration clipping.

The selected stress/prototype regression suite had seven passes, one
distributed-only skip, and one strict expected failure for the upper bound.
Passing the regression suite is not passing physical validation. The
expected-failure marker must be revisited when upper-bound limiting changes;
an unexpected pass fails the strict test rather than silently hiding it.

The [numerical audit](validation/advection-diffusion-stress.json) records
all numerical-method failures, the independent reference, uniform/graded
meshes, source hashes, tests and server archive. The 16×16 sharp-front
plot was visually inspected.

Next work is an upper-bound treatment compatible with source-driven
concentrations, followed by convergence improvements on sharper fronts.
The inlet result also needs to inform boundary mesh resolution and flux
diagnostics. Parallel/public API integration remains deferred.

The [prescribed-bound study](advection-diffusion-bounded.md) addresses these
source-free front failures with an explicit cap and guarded acceleration.
The positivity-only default retains the counterexamples above. General
source-compatible upper bounds and parallel integration remain unresolved.
