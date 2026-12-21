# Positivity-only higher-order correction experiment

This serial research prototype limits conservative pairwise antidiffusion
starting from the [low-order graph solution](advection-diffusion-positivity.md).
The maintained solver and SUPG default are unchanged.

The motivation comes from
[FEM-FCT work by Kuzmin, Möller and Turek](https://doi.org/10.1002/fld.493).
The [2024 well-balanced MCL paper](https://arxiv.org/abs/2401.03964)
also emphasizes the treatment of sources. This prototype is not that paper's
full algorithm: variable diffusion, the conservative computed wind and mixed
boundaries differ from its model assumptions. It tests a positivity-only
flux correction with the assembled source included in every predictor.

## Algebraic method

Let A be the assembled conservative Galerkin matrix, G its symmetric zero-sum
graph diffusion, and L=A+G. The starting solution solves L u=b with the
original Dirichlet data. For free unknowns, W=diag(L)^(-1). A fixed predictor

```
p = u + W (b - L u)
```

includes the full assembled source b. Edges carry raw antidiffusive rates

```
f_ij = (-G_ij) (u_i-u_j),  f_ji = -f_ij
```

whose sum recovers G u. Negative outgoing rates at node i are summed into
P_i^-; available concentration gives Q_i^-=-p_i/W_i. Ratios
R_i^-=min(1,Q_i^-/P_i^-) limit outgoing fluxes, with R_i^-=1 for zero
outgoing rate. The donor node's ratio scales each undirected edge once,
preserving pairwise antisymmetry. Dirichlet nodes retain imposed values.

The full corrected candidate is u+W(b-Lu+F*(u)). When the predictor is
nonnegative, limiting the outgoing correction by the available concentration
preserves nonnegativity up to round-off. The code rejects substantive
negative predictors or updates. It never clips concentration or adds a
positive floor. Ratios constrain fluxes, not saved concentration values.

A relaxation factor omega in (0,1] controls the update:

```
u_new = u + omega W (b-Lu+F*(u))
```

The predictor and limiting equation do not depend on omega. Iteration stops
only when the free-node nonlinear residual has relative norm at most 1e-10.
These are stationary pseudo-iterations, not physical timesteps. Conservation
is checked in the converged spatial residual; variable nodal iteration
weights are not a transient mass-conserving time integrator.

Where the limiter is inactive, the correction recovers Galerkin. This
permits high-order accuracy in smooth regions. It does not prove accuracy
where limiting remains active.

## Reproduce

Use real Float64 DOLFINx 0.11, SciPy, h5py and Matplotlib, from the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_limited --n 4
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_limited --n 6
python -m pytest tests/test_advection_diffusion_limited.py -q
```

The building runs repeat the previous wind configuration, supplying the full
accepted P2 field and its eddy viscosity to the correction. Source, effective
diffusivity definition, geometry and boundaries match the preceding cases.
Each run uses one wind state for its low-order start and both relaxations.
Each mesh is checked with omega=0.9 and 0.45, with XDMF concentration output,
unclipped mid-height plots, residual histories and boundary diagnostics.

Exact-reference tooling is available through `reference(n, linear, cfl)`.
The advection-dominated linear probe uses D=0.001+0.002x, u=x, velocity 1
and source 0.998, with omega=0.05 and 0.025. Its low-order solution differs
from the exact affine state, so recovering that state requires correction.
The smooth 2D reference has analytically expanded forcing and variable D
on n=8,16,32 meshes. A separate positive Gaussian probe exercises active
limiting, flux antisymmetry and relaxation independence.

## Scope and limits

In the default configuration, only the lower bound zero is enforced. That default has no upper-bound limiter,
full local maximum principle or guarantee of eliminating positive ripples.
Nonnegative emission loads support the predictor argument. General signed
sources/sinks are not automatically covered: an invalid predictor raises
rather than modifying the source. The smooth signed-source reference is
checked explicitly in its positive solution regime.

This is serial verification tooling, not a public solver option. Distributed
calls fail explicitly. A distributed edge assembly and limiter have not been
implemented. The numerical reaction budget includes limited boundary edge
transfers; it is not an exact physical diffusive-flux reconstruction.

The true building concentration is unknown. A peak closer to Galerkin or
SUPG is not itself physical validation. Mesh sensitivity, stronger layers,
source/sink behavior, upper-bound/maximum-principle probes and MPI support
remain required before considering a maintained solver option.

## Verification on 2026-11-26

All six measured acceptance criteria pass on both building meshes. The
corrected concentrations remain nonnegative within 2e-17 round-off without
clipping. The table uses omega=0.9; omega=0.45 gives matching extrema.

| Resolution | Low-order graph peak | Limited peak | Limited minimum | BC gradient flux error | Reaction budget error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 1.6481 | 1.8972 | -1.80e-17 | 0.271% | 1.14e-9 |
| 6 | 1.7207 | 1.9169 | -1.93e-17 | 0.138% | 3.55e-10 |

The low-order starts match the preceding graph experiments. The limited
correction restores a sharper peak; the true building peak is still unknown.
Both meshes have zero solid-wall advection. Relative nonlinear residuals
are below 1e-10. The omega=0.9/0.45 field L2 differences are 1.42e-13 and
4.92e-13, supporting iteration-parameter independence in these cases.

The smooth-reference L2 errors are 0.011693, 0.0028530 and 0.00070885
on n=8,16,32, with rates 2.0351 and 2.0089. The low-order graph errors
are 0.10255, 0.051633 and 0.025918. The limiter is inactive at the smooth
reference's converged states; second-order accuracy with active limiting
is not established by this test.

The advection-dominated affine reference has L2 errors approximately
1.04e-11 for both tested relaxations, compared with a low-order error
0.0010104. A separate Gaussian test exercises active limiting and conserved
pairwise correction fluxes, rather than relying solely on inactive-limit
reference cases.

The auxiliary Gaussian probe exposes a boundary limitation. Its inlet
reaction flux is negative on coarse 12×8 and finer 24×16 meshes despite
zero inlet concentration. The corresponding physical BC gradient budget
errors decrease from 0.903% to 0.0129%. This numerical boundary discrepancy
must remain visible: an almost exact reaction budget does not prove correct
physical inflow/outflow. More boundary-flux refinement and reconstruction
checks are required before promotion.

The selected serial suite passed 14 tests and skipped two distributed-only
scope checks. On each of two MPI ranks, the two rejection checks passed and
five serial-only checks skipped. This provides no claim of a distributed
limited solver. The maintained solver implementation has no changes.

Saved-field plots were rendered directly from exported nodal data and their
global extrema matched the solve diagnostics. Under-range contour colors
retain negative round-off without blank fluid regions. The finer corrected
concentration map was visually inspected.

The [numerical audit](validation/advection-diffusion-limited.json) records
references, source hashes, source-balance and active-limit tests, field
budgets, exported-field hashes and the server archive. Remaining work is
stronger-layer and boundary-flux verification, upper-bound behavior and a
distributed implementation before a public solver option.

The [sharp-front and inlet-flux stress study](advection-diffusion-stress.md)
finds positive overshoots and harder-case convergence failures, so the
prototype does not pass validation for promotion. Local inlet refinement
improves agreement with an independent physical flux reference.

The [prescribed-bound experiment](advection-diffusion-bounded.md) adds opt-in
incoming-flux limits and guarded acceleration. It resolves the tested
source-free front failures but still rejects finer capped-source cases.
