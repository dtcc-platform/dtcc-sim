# Source-balanced steady transport reference

A separate source-balanced formulation now evaluates the old failing
near-zero state without a capacity singularity. On the original n=32
mesh it reaches the new equation's 1e-10 residual target. It still
produces negative concentrations, so the original case is not accepted
and the method is not integrated into the public solver.

The existing SUPG solver and earlier research methods are unchanged.

## Formulation and scope

The balancing fluxes, source-inclusive intermediate states, full
opposite-cell reconstruction and pair-flux bounds follow equations
10–20 of [Knobloch, Kuzmin and Jha (2024), v1](https://arxiv.org/abs/2401.03964).
This implementation covers constant nonzero XY wind, scalar diffusion,
no reaction and full Dirichlet boundaries.

It retains the original assembled matrix A and source b and evaluates

```text
R(u) = A u - b + divergence(raw balanced flux - limited flux).
```

The added pair corrections are antisymmetric. Sources enter balancing
fluxes and intermediate states; no neighbour concentration appears in
a denominator. The implementation independently checks the equivalent
bar-state equation, limiter bounds and correction sum. No concentration
or source is clipped.

The nonlinear iteration here uses global frozen-flux sparse solves with
explicit damping. It is a different iteration from the paper's local
update. Intermediate iterates may be negative. Only the actual final
residual and explicit field checks determine acceptance.

This is a reference-equation implementation, not a reproduction of all
published experiments or a complete production transport method.

## Basic verification on sahakyan, 2026-11-27

For c=x+0.4y with constant diffusion and source 1.16, the exact affine
equilibrium is preserved on both uniform and distorted meshes.
Starting with zero interior values, relaxation 0.5 converges in 33 and
34 iterations, with L2 errors below 4e-11. A second relaxation is checked
in the regression suite.

The original captured failing vector and the all-zero vector both give
finite new residuals. Their two independently expressed residuals agree
within 1.6e-17; pair-correction sums are below 1e-18. This verifies removal
of the undefined neighbour-capacity calculation, not positivity.

## Signed constant-diffusion refinement

On uniform meshes, use the exact field sin(πx)^4 sin(πy)^4, constant
D=0.003, wind (1,0.4) and its independently expanded signed source.
Relaxation is explicitly 0.25.

| n | Iterations | L2 error | Minimum c |
| ---: | ---: | ---: | ---: |
| 8 | 145 | 0.0543820 | −0.0634834 |
| 16 | 97 | 0.0122637 | −0.0260634 |
| 32 | 96 | 0.00232402 | −0.00465772 |

Measured L2 rates are 2.149 and 2.400. These are convergence measurements
of algebraic roots with known bound violations, not accepted positive
solutions. The negative values shrink but do not meet the 1e-12 bound
tolerance.

A retained n=8 relaxation-0.5 control cycles and misses the target after
3,000 iterations, at residual 0.0545. The successful 0.25 setting is
explicit; no automatic method or tolerance switch is used.

## Nonnegative-emission controls

A separate Gaussian source centred at (0.25,0.5), width 0.1, uses the
same constant wind, D=0.003, uniform meshes and zero Dirichlet data.
No arbitrary upper concentration bound is imposed.

The n=16 and n=32 cases converge in 81 and 94 iterations. Both have
minimum zero. Numerical source/reaction budgets close within 6.8e-11,
and assembled emission totals agree with the independent Gaussian
integral 0.0314095341485078 within relative errors 1.24e-9 and 1.30e-13.

No exact concentration field is available for these controls, so no
concentration-accuracy claim is made.

## Original distorted, variable-diffusion case

The source vector and coordinates exactly match the archived original
n=32 case. Its residual normalization also matches the earlier baseline.
The physical matrix and source are preserved throughout the solve.

| Relaxation | Iterations | Actual relative residual | Minimum c |
| ---: | ---: | ---: | ---: |
| 0.5 | 223 | 9.38e-11 | −0.003390624 |
| 0.25 | 117 | 9.58e-11 | −0.003390624 |

The actual field L2 difference is 3.88e-12. Source/reaction budgets close
within 7.8e-13. Both roots have L2 error about 0.00238077, but both fail
the unchanged nonnegativity check. No original n=64 run is made.

The paper's global positivity result requires nonnegative forcing and
boundary data, together with its diffusion and connectivity assumptions.
Our signed-source benchmark does not meet that forcing condition.
Its distorted diffusion matrix also has 1,030 positive off-diagonal
entries above the reported roundoff threshold. The variable-diffusion
extension therefore has no inherited positivity guarantee.
This does not change the original acceptance criterion.

## Reproduce and evidence

The full study requires the captured capacity-state `failed-state.npz`
and `state-coordinates.npy` under
`output/verification/advection-diffusion-capacity`. These exact inputs
are included in the new server archive. The standalone reference
functions and unit tests do not need those archived files.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_well_balanced
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_well_balanced.py -q
```

The study writes separate reference checks and original-case acceptance
under `output/verification/advection-diffusion-well-balanced`.
It exits nonzero because the original bounds fail.
Fields named `diagnostic-unaccepted-original` are unclipped algebraic
roots, not accepted physical results. The diagnostic plot centres its
colour scale at zero to expose the negative region.

The full selected regression suite passed 35 tests, including explicit
checks that algebraic convergence does not imply physical acceptance.
The [audit](validation/advection-diffusion-well-balanced.json) records
source identities, inputs, code hashes, controls, tests and archive.

A subsequent [constrained mixed reference](advection-diffusion-constrained.md)
tests bounds and element-wise conservation together using a different numerical
formulation. The negative results above remain unchanged. City geometry,
computed wind, variable mixing, open boundaries and MPI are not validated by
this source-balanced reference implementation.
