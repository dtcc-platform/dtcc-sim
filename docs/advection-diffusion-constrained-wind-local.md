# Source-region refinement with frozen computed wind

This experiment follows the [sharp-reference local refinement](advection-diffusion-constrained-local.md).
It asks whether the same source-region refinement is useful for the existing
Gaussian plume around a building when transport uses computed wind and mixing.
It runs on sahakyan and changes no public solver APIs.

## Controlled comparison

The base wind is the accepted n=4 mixing-length Navier--Stokes solution on the
6 x 2 x 2 m tunnel with the cube removed. Its velocity coefficients, coordinates,
collapsed velocity-space ordering and original closure samples must reproduce
the saved checkpoint exactly. The base transport concentration must reproduce
the saved baseline within absolute 1e-12.

Freeze that wind. Transport runs on the base mesh, two successive local meshes
and the uniform n=8 mesh. Every target tetrahedron must lie in one original
wind tetrahedron, and its children must tile the original cell volumes.
The local refinement region remains (0.5,1.5)x(0.5,1.5)x(0,1), chosen before
examining the plume results. Conformity also refines neighbouring transition
cells. This is source-region refinement, not an automatic plume estimator.

Transfer the continuous polynomial functions used by the accepted closure at
their full degrees. Replace the coefficient functions in the original UFL
expression rather than projecting the resulting mixing field to CG1 or DG0.
This preserves its nonlinear dependence on the strain. Verify velocity,
velocity gradient and diffusivity against the original functions inside each
certified parent at degree-6 quadrature points, with maximum discrepancies below
1e-10. A regression uses random continuous P2 velocity coefficients whose
gradients jump between cells and a nonlinear strain-dependent diffusivity.

The physical model remains the same: Gaussian emission at (1.1,1,0.5), width
0.3, analytically normalized to one mass unit per second; scalar diffusivity
0.01 + nu_t/0.7; zero inlet concentration; closed total scalar flux at building,
ground, side and top walls; and the same P1-moment outlet condition. There is no
upper concentration cap, clipping or source renormalization. The objective uses
degree-10 quadrature; the source check uses degree 18. MUMPS solves the same
CG1/BDM1 weighted primitive Type-2 constrained least-squares equations.

## Checks and interpretation

Every solve must pass the existing KKT and constraint limits (1e-10),
positivity tolerance (1e-12), source and local/global budgets (1e-8), closed-wall
flux limit (1e-12), and outlet moment limit (1e-10). Independent saved-field
audits reconstruct geometric divergence, integrate boundary moments using
the actual full P2 velocity, check wind leakage and backflow, and compare
every exported concentration with the saved computed value.

On nested mesh pairs, squared P1/BDM1 differences are integrated exactly using
the affine-square tetrahedral mass formula. Local-versus-uniform pairs need
not be nested. Their differences are numerical quadrature estimates on the
uniform fine mesh; degree-6 and degree-10 norm differences must agree within 1%.
Any failure remains part of the record.

The provisional resolution screen asks whether the final local mesh is within
5% of the frozen-wind uniform n=8 solution in both concentration and numerical
flux, with decreasing differences and fewer cells and primal unknowns.
These are relative solution differences, not errors against a known solution.
The uniform comparison is itself approximate. Local level 2 is finer inside the
source region than uniform n=8, so a larger difference from that reference can
also reflect additional local resolution. Monotonic agreement with uniform n=8
is a working comparison screen, not a convergence theorem. Freezing n=4 wind isolates
transport resolution but retains the base wind discretization error.
It does not validate refined wind, automatic adaptation, MPI, real-city
geometries or observed pollutant concentrations.

## Results

| Transport mesh | Cells | Primal unknowns | Concentration difference | Flux difference |
| --- | ---: | ---: | ---: | ---: |
| base | 8,832 | 57,861 | 6.0825% | 4.7356% |
| local-L1 | 13,824 | 88,945 | 3.3380% | 2.9583% |
| local-L2 | 44,872 | 281,482 | 3.5057% | 3.0183% |
| uniform8 | 70,656 | 449,225 | reference | reference |

Differences are relative L2 differences from the frozen-wind uniform n=8
solution, using degree-10 comparison integration. They are not exact-solution
errors. Degree-6/10 norm sensitivity is at most 0.147%, passing the 1% screen.
The base/uniform pair is certified nested; quadrature reproduces its exact
affine-square comparison independently.

All four solves and their independent audits pass. Concentration is nonnegative
without clipping or an upper cap. Maximum relative KKT residual is 1.19e-11 and
constraint residual 1.22e-13. The largest coefficient-transfer discrepancy is
1.45e-13, in a velocity gradient. The base wind and original closure samples
reproduce exactly, as does the base concentration. The final regression selection
passes 33 tests, including random piecewise-field evaluation and nonlinear
closure restriction.

Both local meshes meet the 5% concentration/flux comparison screens with fewer
cells and unknowns. Level 1 uses 80.43% fewer cells than uniform n=8; level 2 uses
36.49% fewer. However, the planned monotonic-decrease check fails: level 2 is
slightly farther from uniform n=8 than level 1 in both fields. The completed
study therefore retains passed=false. No tolerance or refinement region was
changed to obtain a pass.

Level 1 gives the cheaper and slightly closer match to this particular
comparison solution. More source-only refinement is not supported as an
unqualified improvement by these data. Local level 2 resolves the source more
finely than uniform n=8, so the nonmonotonic difference does not establish
which solution has the smaller true error. A stronger reference and a separate
check of downstream resolution are needed before choosing a general refinement
policy. The wind remains the idealized n=4 calculation with molecular viscosity
0.5 m2/s; its discretization error is shared by all transport cases.

About 80% of the squared concentration difference and 87% of the squared flux
difference lie outside the source-refinement box in the degree-10 diagnostic.
Together with the spatial plots, this supports checking building/wake resolution
next. These are differences from an approximate solution, not a map of true error.

The [machine-readable audit](validation/advection-diffusion-constrained-wind-local.json)
records all checks, including the failure, runtime, baseline identity, code/input
hashes and the evidence archive. The archive includes actual-field plume maps,
a cell-count comparison plot and regional difference diagnostics.

## Reproduce

Use the real DOLFINx 0.11 environment on one MPI rank:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
      tools.verification.advection_diffusion_constrained_wind_local

The replay checks require the existing n=4 checkpoint at
output/verification/advection-diffusion-constrained-refinement/n4.
Results, mesh links, transfer certificates, independent audits and actual
P1/BDM1 states are written below
output/verification/advection-diffusion-constrained-wind-local.

The transfer auditor compiles separate original-domain evaluation kernels for
distinct restriction patterns (569 on the second local level in this runtime).
A cold-cache run has substantial setup overhead. Cell and unknown counts are
reported as resolution costs, without a claim of measured runtime speedup.

The completed [building/wake follow-up](advection-diffusion-constrained-wake.md)
tests a fixed refinement prism against uniform n=12 and certifies the uniform
reference change with exact common-mesh integration. The historical failed
monotonic screen in this source-only study remains recorded.
