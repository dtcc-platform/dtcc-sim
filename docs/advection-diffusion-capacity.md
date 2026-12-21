# Diagnosing the finer signed-source capacity failure

The n=32 zero-background case is still unresolved. The experiments below
did not reach the unchanged relative residual target 1e-10. They are
diagnostics, not accepted solutions or proof that convergence is impossible.

The retained code change reports structured failure details and checks
that failed attempts leave the assembled source and low-order input
unchanged. None of the unaccepted numerical variants is retained in the
maintained research implementation. The public SUPG solver is unchanged.

## Captured state

The default n=32 run starts from free-node concentration 0.25, uses
relaxation 0.45, guarded Anderson acceleration and the original source
augmentation. At iteration 576, node 781 has value about 1.78e-18.
Its four immediate neighbours are all negative, with magnitudes between
approximately 2.3e-36 and 2.0e-33. These values pass the existing 1e-12
state tolerance, but contribute zero to the positive-neighbour capacity.

The source-inclusive numerator is −5.74e-7, and the positive capacity
is exactly zero. All four neighbours are free nodes. This is an interior
near-zero patch, not solely zero Dirichlet data. The exact reference is
about 8.76e-6 at this node; the captured iterate has not reached that solution.

The error now carries the iteration, bound, node, current value,
numerator, deficit, available capacity, neighbour values and boundary
flags, and the minimum free-node concentration. The reference helper
adds the node coordinates to the saved failure report.

## Why a tiny denominator is insufficient

For a node i, the augmentation uses a symmetric graph Laplacian with
nonnegative edge strengths e_ij. The source-inclusive numerator changes
according to

```text
N_i(new) = N_i + sum_j e_ij * u_j.
```

If N_i is negative and every neighbour u_j is zero or negative, then
N_i(new) remains negative for every finite nonnegative choice of e_ij.
A positive diagonal cannot make that predictor nonnegative.

This proves the augmentation cannot repair this particular state by
changing only its edge strengths. It does not prove that another
admissible state or another formulation cannot solve the problem.
Replacing the tiny negative neighbours by zeros would still leave no
capacity, so clipping them would not resolve the source balance.

## Controlled attempts on sahakyan, 2026-11-26

All trials use the same physical mesh, source, diffusivity and final
zero-background reference unless intermediate boundary data are explicitly
identified. No concentration clipping is used, and acceptance stays at
the original residual target and prescribed bounds.

| Trial | Diagnostic limit | Outcome |
| --- | ---: | --- |
| Reject negative Anderson proposals exactly | 3,000 iterations | Residual 4.20e-5; ordinary updates still produce tiny negatives |
| Cancellation-safe budgets and convex-form updates | 5,000 iterations | Values stay nonnegative; residual 0.00147 |
| Global feasible blends of raw Galerkin states | 5,000 per attempt | Both initial blends fail with unavailable capacity |
| Positive-background continuation | 5,000 per stage | Six positive-background stages converge; final zero-background stage fails |
| Two-ring source-augmentation graph | 5,000 iterations | Fails with unavailable lower-bound capacity |
| Two-ring graph plus stable budgets | 5,000 iterations | Values stay nonnegative; residual 6.62e-5 |

The iteration limits are deliberately shorter than the existing
50,000-step maximum. Missing these diagnostic limits is not represented
as exhausting the full maximum or as proving eventual failure.

The stable-budget trial evaluates source numerators without diagonal
cancellation, carries lower/upper budget distances directly, adds
64-machine-epsilon margins, handles every positive source deficit,
forms convex updates and rejects negative acceleration proposals.
This is a combined numerical variant, not merely a change to one
floating-point expression. The two-ring trial also changes the
artificial graph stencil. Both are archived rather than promoted.

The raw Galerkin state has extrema −0.000672755 and 1.010383.
Global scalar blends toward an interior constant make the two initial
vectors feasible without clipping individual values. Their eventual
capacity failures are retained; those initial vectors are not presented
as solutions.

Continuation uses backgrounds 0.01, 0.002, 0.001, 0.0005, 0.0002 and
0.0001 before attempting zero. The source is unchanged for this constant
divergence-free wind, but intermediate Dirichlet data and upper bounds
differ. Only the final original case would count as a fix. That stage
fails; intermediate success is not zero-background validation.

## Reproduce and interpret the checks

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_capacity
```

The command saves `baseline.json` under
`output/verification/advection-diffusion-capacity` and exits nonzero.
It distinguishes `failure_capture_passed` from
`numerical_case_passed`. The former confirms that a failure was captured
correctly; it does not make the simulation pass.

The real regression checks the reported neighbour state and failure
classification. The reference helper now checks source and low-order
input preservation after both successful and failed solves. Saved
evidence includes the full captured nodal vector and edge graph,
trial sources, logs, limits and failed outcomes.

The [audit](validation/advection-diffusion-capacity.json) records runtime,
reference identities, hashes, tests and the server archive. No accepted
finer field exists from these trials, so there is no new accuracy,
conservation or mesh-refinement validation claim for the final case.

## Further numerical work

A useful next step must change how the iteration recovers from a
source-incompatible near-zero patch, or replace the source treatment
with a derived formulation. More tolerant bounds or a tiny denominator
alone are not supported by these results.

[Knobloch, Kuzmin and Jha (2024)](https://arxiv.org/abs/2401.03964)
study compatible source and flux limiting. Their model uses constant
diffusion, and their diffusion maximum-principle analysis assumes
nonpositive off-diagonal diffusion entries. The present variable-diffusion,
distorted-mesh prototype is not an implementation of that paper and
inherits no guarantee from it. Any replacement needs its own reference,
conservation, bound and refinement checks.

The [coarse-to-fine starting-state experiment](advection-diffusion-mesh-start.md)
transfers the accepted n16 P1 field onto the same n32 target. The fine
source predictor still fails at iteration zero; the n64 gate is not entered.
