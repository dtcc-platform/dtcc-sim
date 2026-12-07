# Admissible initialization for signed-source transport

Explicit starting values resolve the initial-state rejection on the
16×16 zero-background reference. Two independent starts converge to
matching fields at the unchanged 1e-10 residual target. This is a scoped
improvement: the 32×32 case still fails during iteration, and a separate
coarse relaxation control misses the target after 50,000 iterations.
The initialization/refinement study therefore exits nonzero.

## Starting-state contract

The serial research function `limited_solve` accepts optional
`initial_values`, a full scalar-DOF vector. It copies that vector and
checks its shape, real finite values, prescribed boundary data and bounds.
Compatible boundary values are imposed exactly. Invalid data raise an
error; no clipping is applied. With `initial_values=None`, the original
low-order initialization and its rejection checks remain unchanged.
This option is not a public solver API.

The verification helper `case` can construct independent starts with
`initial_fraction`. A constant start sets every free node to a fraction
of the known upper bound. A `bubble` profile multiplies this by
16x(1−x)y(1−y). Prescribed boundary data are retained. Neither construction
uses the exact solution or alters the source, diffusivity or correction
equation. `max_iterations` is explicit and defaults to 50,000.

Tests recover an affine reference from two independent starts and reject
wrong-sized, nonfinite, complex, boundary-incompatible, negative and
above-cap data. They verify that supplied initial arrays, low-order
solutions and assembled sources remain unchanged.

## Reference and completed controls

The [distorted-mesh reference](advection-diffusion-irregular.md) has exact
concentration sin(πx)^4 sin(πy)^4, wind (1,0.4), diffusivity
0.003+0.004x+0.002y, its signed manufactured source, zero Dirichlet data,
and justified bounds [0,1]. The graph solution on n=16 has minimum
−0.078785. It remains a diagnostic and is not clipped into a start.

Full-limit n=16 controls on sahakyan, 2026-11-26:

| Free-node starting value | Relaxation | Result | Iterations |
| --- | ---: | --- | ---: |
| 0.25 | 0.45 | Converged, L2 error 0.00528789 | 3,207 |
| 0.25 | 0.225 | Failed; residual 0.000341664 | 50,000 |
| 0.75 | 0.45 | Converged, L2 error 0.00528789 | 2,471 |
| 0.75 | 0.225 | Converged, L2 error 0.00528789 | 11,326 |

All controls use guarded Anderson acceleration, source augmentation,
the same residual target and the same concentration bounds.
There is no automatic choice of a successful relaxation.

Saved n=16 fields from the two 0.45 runs differ in actual field L2 norm
by 1.72e-12. Their actual relative residuals are 9.91e-11 and 9.48e-11.
Both respect [0,1] within 1e-12. The maximum saved nodal error is 0.0550,
about 5.5% of the unit peak, so agreement between starts does not establish
pointwise accuracy. Numerical source/reaction budgets close
within 1.93e-11, normalized by the integral of |s| rather than its zero net
integral. These are accepted coarse solutions, not a refinement result.

## Finer failure

With relaxation 0.45 and the same independent starts, both n=32 runs
fail with `Source bound has no available neighbour capacity`.
The planned n=64 runs are not started after that failure.

An additional diagnostic identifies the lower bound at node 781:
the current value is about 1.78e-18, the source-inclusive numerator is
−5.74e-7, and summed positive neighbour capacity is zero. Admissible
initial data alone do not prevent a later predictor failure.
The error now includes the bound, node, value, numerator and deficit.

There is no accepted finer field from which to claim second-order
accuracy for this zero-background configuration. The earlier
positive-background refinement result does not establish that claim.

## Retained diagnostic attempts

Four deliberately short n=16 probes use relaxation 0.45 and at most
1,000 iterations:

| Start | Fraction | Residual at the diagnostic limit |
| --- | ---: | ---: |
| Constant | 0.25 | 0.00133041 |
| Constant | 0.75 | 0.00147015 |
| Bubble | 0.25 | 0.00199601 |
| Bubble | 0.75 | 0.00196363 |

These are truncated probes. In particular, the constant 0.25 case later
converges in its full run; missing a short diagnostic limit is not proof
of eventual failure.

A separate bounded least-squares probe evaluates the same correction
residual from a 0.5 start. It uses finite-difference Jacobians with
three-hop graph sparsity and at most 150 trust-region function
evaluations. It stops at that limit, with independently checked relative
residual 0.000410571 and L2 error 0.00526585. It is not a maintained
solver method or proof that no bounded root exists.

A further n=32 trial globally damps steps that would reach a bound and
rejects extrapolations outside the strict interior. This prevents the
immediate capacity error, but its 3,000-iteration diagnostic still ends
at residual 0.00110584. No concentration is clipped and no source is
changed. The trial is archived; this safeguard is not retained in the
maintained research implementation. Its eventual convergence is not
established by that truncated run.

## Reproduce and scope

In the real Float64 DOLFINx 0.11 environment, from the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_initialization
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_initialization.py \
  tests/test_advection_diffusion_irregular.py \
  tests/test_advection_diffusion_source_bounds.py \
  tests/test_advection_diffusion_bounded.py -q
```

The study records the successful coarse fields and failed finer runs
under `output/verification/advection-diffusion-initialization/refinement`
and exits nonzero. The selected regression suite also asserts explicit
detection of the known finer failure; that test passing does not make
the failed numerical case pass.

The [audit](validation/advection-diffusion-initialization.json) records
reference identities, full-limit and truncated controls, hashes, tests
and the server archive. The next numerical task is reliable source
treatment near active lower bounds on the finer mesh, retaining source
values, conservation, residual acceptance and accuracy checks.

The maintained SUPG solver remains unchanged. There is no general
signed-source, MPI, city-scale or physical-observation validation, and
no public solver/dataset integration change.

The [capacity-failure diagnosis](advection-diffusion-capacity.md) captures the
finer failing state, explains the zero-neighbour obstruction, and records
unsuccessful arithmetic, initialization, continuation and graph trials.
