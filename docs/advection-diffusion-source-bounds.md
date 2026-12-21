# Source-aware graph stabilization with prescribed bounds

This is an opt-in extension of the serial [bounded flux-correction
experiment](advection-diffusion-bounded.md). It addresses the low-order
predictor failure on the finer manufactured source cases. Set
`source_augmentation=True` together with a justified `upper_bound`.
It does not alter the maintained SUPG solver, the physical diffusivity,
the source vector, or existing defaults.

## Formulation

Write the baseline graph operator as L=A+G, with diagonal d, current
concentration u, source b, and predictor p_i=N_i/d_i, where
N_i=b_i−Σ_{j≠i}L_ij u_j. A known solution bound does not guarantee that
this predictor satisfies the bound at every nonlinear iterate.

The optional correction computes, on each free node, the predictor
deficits q⁻_i=max(−N_i,0) and q⁺_i=max(N_i−U d_i,0).
Available neighbour capacities are a⁻_i=Σ_j max(u_j,0) and
a⁺_i=Σ_j max(U−u_j,0), over the undirected finite-element adjacency.
For deficits exceeding the 1e-12 predictor tolerance, choose
κ_i=max(q⁻_i/a⁻_i,q⁺_i/a⁺_i); fixed boundary nodes have κ=0.
Without an upper bound, only the lower constraint is used.
A positive deficit with no available capacity raises an error.

Each edge receives symmetric extra viscosity e_ij=max(κ_i,κ_j).
Its off-diagonal entries are −e_ij and its diagonal is the incident sum.
The new numerator is N_i+Σ_j e_ij u_j, and the new diagonal is
d_i+Σ_j e_ij. For admissible current values, these added contributions
supply the required lower and upper predictor capacity.

The same extra viscosity is included in pairwise antidiffusive fluxes.
Their signs are opposite at the two endpoints. The added graph operator
has zero row and column sums; when all edge limiters equal one, all graph
viscosity cancels and the original Galerkin operator A is recovered.
The limited equation can still differ from Galerkin where bounds are
active. Concentrations and source values are never clipped.

Both the weight and viscosity are recalculated for every residual
evaluation, including guarded Anderson proposals. Acceptance still uses
the actual nonlinear residual with relative tolerance 1e-10, the explicit
50,000-iteration limit, and the prescribed bound tolerance 1e-12.
This source-aware graph stabilization is experimental; it is not an
implementation of a published well-balanced MCL method or a general
convergence theorem.

## Independent source reference

On the unit square, use c=1+sin(πx)sin(πy), velocity (1,0.4), and
D=0.03+0.04x+0.02y. All boundaries prescribe c=1.
The independently expanded source is

```text
s = 0.96π cos(πx) sin(πy) + 0.38π sin(πx) cos(πy)
    + 2π² D sin(πx) sin(πy).
```

This is a signed manufactured source, not a calibrated emission model.
Its exact integral is 0.48, and the exact concentration lies in [1,2].
Only the lower bound zero and the justified upper bound two are imposed
by the limiter. Errors use quadrature degree ten against the exact
continuous field.

## Results on sahakyan, 2026-11-26

All eight bounded source runs converge without changing the source or
residual tolerance.

| Grid | L2 error, ω=0.45 | Refinement rate | Iterations, ω=0.45 / 0.225 |
| --- | ---: | ---: | ---: |
| 8×8 | 0.0123118 | — | 49 / 143 |
| 16×16 | 0.00288699 | 2.092 | 84 / 334 |
| 32×32 | 0.000710731 | 2.022 | 395 / 383 |
| 64×64 | 0.000177048 | 2.005 | 550 / 1193 |

The two relaxation settings differ in field L2 norm by at most 3.0e-10.
All fields stay in [1,2] within the stated tolerances. Extra stabilization
is inactive on the 8×8 converged solution and active on six edges on each
finer mesh. The uncapped smooth cases keep their approximately second-order
accuracy with no extra stabilization. The source-balanced affine case
c=x retains L2 error 1.97e-11.

Pair-flux sums are below 1e-12. The source/Dirichlet-reaction numerical
budget closes within 6.9e-9 relative error across all eight runs.
This algebraic balance is distinct from the raw boundary gradient flux:
its relative error falls from 3.55% to 1.03%, 0.285%, and 0.0754%.
The raw gradient flux is not asserted to be the conservative numerical
flux. The source-free hard-front control also converges with no added
source stabilization.

Merely backtracking the old predictor-compatible step did not solve the
problem: the 16×16 and 32×32 trials stalled at residuals 0.00219 and
0.000815. Those unsuccessful trials are retained in the server evidence.
The earlier predictor remains the default and still rejects the finer
cap-two cases; its regression is retained deliberately.

## Reproduce and scope

Use the real Float64 DOLFINx 0.11 environment with SciPy and Matplotlib:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_source_bounds
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest tests/test_advection_diffusion_source_bounds.py -q
```

The study saves actual P1 fields as XDMF/HDF5, plots, both relaxation
results, residual diagnostics and flux budgets under
`output/verification/advection-diffusion-source-bounds`.
The selected transport/graph/limiter/bounds/stress/source regression suite
had 29 passes, two distributed-only skips and one historical strict expected
failure for the uncapped positivity-only method. The new source-bound
regressions all pass.

The [numerical audit](validation/advection-diffusion-source-bounds.json)
records hashes, runtime, tests, failed controls and the server archive.

These controlled checks address the reported manufactured-source failure,
not general transport validation. MPI implementation, arbitrary signed
sources, unstructured city meshes, sharper layers, pointwise physical
accuracy and observations remain unverified for this extension. An
emission-driven plume must not receive an arbitrary cap of one or two.
The public solver and Core/dataset integration remain unchanged.

The [distorted-mesh and sharper-profile study](advection-diffusion-irregular.md)
retains approximately second-order accuracy on the tested positive-background
meshes. It also records a small exact-lower-range dip and a rejected
zero-background signed-source case. Those failures limit further promotion.
