# Building and wake refinement with a stronger frozen-wind reference

This follows the [source-only experiment](advection-diffusion-constrained-wind-local.md),
whose failure of monotonic agreement remains recorded. The current experiment
tests a fixed building/wake refinement region and compares with uniform n=12.
All computations run on sahakyan. Public solver APIs are unchanged.

## Fixed experiment

Start from the same accepted n=4 computed mixing-length wind on the 6 x 2 x 2 m
tunnel with the cube removed. Reproduce the saved velocity, coordinate ordering
and original closure samples exactly. Keep wind and its nonlinear closure frozen.
Molecular wind viscosity remains 0.5 m2/s: this is an idealized controlled test.

The candidate starts from the first source-only local mesh. Refine every edge
incident to cells whose bounding boxes have positive-volume overlap with the
fixed prism (1.5,0.25,0)-(4.5,1.75,1.5). This covers the building and near wake.
Bounding-box marking can include neighbouring tetrahedra outside the prism;
conformity adds transition refinement. The region was fixed before these solves.

The stronger reference is uniform n=12, with 238,464 fluid tetrahedra. It is
certifiably nested in the original n=4 wind mesh. Every target tetrahedron has
a physical containing parent; child volumes must tile that parent. Physical
boundaries and the 23 m3 fluid volume remain unchanged.

Transport retains the Gaussian source at (1.1,1,0.5), width 0.3, with analytic
unit normalization, D=0.01+nu_t/0.7, zero inlet concentration, closed total flux
on solid/side/top walls, and the same P1-moment outlet condition. CG1 concentration
and BDM1 independent numerical flux use the same weighted primitive Type-2
least-squares problem, lower bound zero, no upper cap and MUMPS active-set solves.
Objective/source checks retain quadrature degrees 10/18 and all existing
solver, positivity, local/global balance and boundary acceptance tolerances.

## Faster coefficient audit

Restrict the original continuous quadratic coefficient functions at full degree and
retain the original UFL mixing expression by coefficient replacement. Velocity
and Poisson potential are both continuous P2 fields. Represent their first
derivatives exactly as DG1 fields on the original mesh, then evaluate physical target
quadrature points using certified parents. This preserves gradient jumps
without averaging them across source cells.

Wall distance is derived from the quadratic Poisson potential phi and its
piecewise affine gradient: d=2*max(phi,0)/(sqrt(|grad(phi)|^2+2*max(phi,0))+|grad(phi)|),
with the original 1e-12*max(domain_scale,1) denominator floor.
An independent NumPy formula reconstructs this distance, then evaluates
length=0.41*(wall_distance+wall_offset),
the optional Blackadar length limit, strain norm and accepted shear floor,
then D=0.01+length^2*shear/0.7. It must reproduce the accepted original UFL
expression at all native degree-6 points before use in the transfer audit.
Check velocity, its gradient, Poisson potential, its gradient and diffusivity at every target
degree-6 point, requiring finite values and maximum discrepancy below 1e-10.
The original coefficient arrays and geometry must remain unchanged.

A small random P2/P2 case compares this audit with the original per-affine-map
implementation. A separate case checks a finite Blackadar limit. The change
removes repeated map-specific compilation; it changes verification cost,
not the numerical coefficient, PDE or solve tolerances. This formula-specific
helper belongs to the controlled verification code.

## Working resolution screens

Both new solves must pass the existing physical and numerical gates, plus
independent saved-field divergence, budget, outlet-moment and export audits.
Against uniform n=12, require candidate concentration and flux differences
below 5%, both smaller than source-only level 1, with fewer cells and primal
unknowns than uniform n=8. Also screen uniform n=8-to-n=12 changes below 5%.
Comparison norm sensitivity between degrees 6 and 10 must be below 1%.

These are provisional comparisons with an approximate stronger solution,
not exact errors, a convergence theorem or calibration. Source-only and wake
pairs are nested and allow exact affine-square difference integration.
The uniform n=12 comparisons need not be nested and use physical-point
evaluation of actual saved fields with quadrature sensitivity checks.
The base wind discretization remains shared by every case.

## Results

| Transport mesh | Cells | Primal unknowns | Concentration difference | Flux difference |
| --- | ---: | ---: | ---: | ---: |
| source-L1 | 13,824 | 88,945 | 4.0781% | 3.2952% |
| source-L2 | 44,872 | 281,482 | 3.9476% | 3.1882% |
| wake | 42,272 | 266,275 | 1.7422% | 1.4903% |
| uniform8 | 70,656 | 449,225 | 1.5567% | 1.2378% |
| uniform12 | 238,464 | 1,500,877 | reference | reference |

Differences are relative L2 differences from the frozen-wind uniform n=12
solution. The candidate reduces the source-only level-1 differences from
4.0781% to 1.7422% in concentration and 3.2952% to 1.4903% in numerical flux.
It uses 40.17% fewer cells and 40.73% fewer primal
unknowns than uniform n=8. It also uses fewer cells than source-only level 2.
These results support placing additional resolution around the building and
near wake for this controlled case.

Both new solves and independent audits pass. The candidate converges in four
active-set iterations and the reference in five. Maximum relative KKT residual
is 1.28e-11; maximum constraint residual is 8.22e-14. Concentrations are
nonnegative without clipping or an upper cap. Largest independent geometric
cell defect is 6.26e-16; global budget error is at most 1.34e-15.
Closed-wall numerical flux is exactly zero, outlet backflow is zero, and every
exported concentration is preserved exactly. Largest coefficient-transfer
discrepancy is 3.80e-13. The complete regression selection passes 38 tests.

### Integration failure and exact follow-up

The original degree-6/10 comparison screen fails for uniform n=8-to-n=12:
flux-norm sensitivity is 1.4924%, above its 1% target. All other original screens
pass, but summary.json retains passed=false and the failed check.

An independent exact follow-up uses the existing common-refinement verifier on
uniform n=24: 1,907,712 integration tetrahedra. Every integration tetrahedron
is certified to lie in one original n=8 cell and one original n=12 cell.
Maximum containment violation is 1.78e-14; total fluid volume is 23 m3.
The affine-square tetrahedral mass formula then integrates the actual P1/BDM1
field differences exactly. No additional PDE solve is involved.

The exact n=8-to-n=12 relative changes are 1.5567% in concentration and 1.2378%
in flux, both below the original 5% reference-change target. These exact values
appear in the table. Source-only level 1, level 2 and wake comparisons use
degree-10 estimates, with degree-6/10 sensitivities of 0.0274%, 0.0213% and
0.3531%, respectively, all below 1%.

verified-comparison.json records the successful follow-up using this exact
uniform-pair integral and the stable nonuniform comparisons. It retains the
original failed screen and original results. The 5% solution-difference,
1% nonuniform-comparison sensitivity and 1e-10 containment thresholds are
unchanged. The follow-up CLI was exercised against the completed saved fields.

These are comparisons with an approximate stronger solution, not true-error
bounds or pointwise accuracy guarantees. The earlier source-only monotonic
failure against uniform n=8 remains recorded. A stronger reference changes
that comparison: additional source-only refinement gives a small improvement
against n=12, while building/wake refinement gives the larger improvement here.
This does not establish a general automatic refinement policy or validate city
terrain, observations or recomputed finer wind.

Only cell and unknown savings are claimed. The serial direct-KKT reference is
computationally expensive. Scalable/MPI solution and reusable boundary inputs
remain separate integration work.

The [machine-readable audit](validation/advection-diffusion-constrained-wake.json)
records the original and follow-up checks, runtime, code/input hashes and archive.
The archive includes unmodified fields, parent links, independent audits,
physical plume maps and the cost/comparison figure.

## Reproduce

Use one MPI rank in the real DOLFINx 0.11 environment:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
      tools.verification.advection_diffusion_constrained_wake

The original study exits unsuccessfully on the retained integration screen.
Run the exact saved-field follow-up separately:

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
      tools.verification.advection_diffusion_constrained_wake_verify

Inputs include the accepted n=4 wind checkpoint and the completed frozen-wind
source-only level 1, level 2 and uniform n=8 fields. They are included in the
evidence archive. Output is written below
output/verification/advection-diffusion-constrained-wake.
