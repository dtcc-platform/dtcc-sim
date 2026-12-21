# Local refinement of the sharp transport reference

This study follows the [uniform refinement checks](advection-diffusion-constrained-refinement.md).
It tests a geometric refinement strategy on the same known 3D concentration
profile, not an automatic error estimator or a real-city plume.
All computations run on sahakyan, with no public solver changes or GitHub writes.

## Fixed problem and working target

The fluid is the same 6 x 2 x 2 m tunnel minus the one-metre cube. The compact
exact concentration, analytic P2 velocity, smooth variable diffusivity,
independently expanded signed source and boundary conditions are unchanged.
The same BDM1/CG1 weighted primitive Type-2 least-squares problem and MUMPS
active-set solves are used. Concentration bounds remain [0,1], residual limits
1e-10, bound tolerance 1e-12, and source/balance limits 1e-8. There is no clipping,
source modification, added background or change to the numerical formulation.

Start from the uniform n=4 mesh (8,832 tetrahedra). Split every edge incident to
cells inside the fixed support (0.5,1.5)x(0.5,1.5)x(0,1), twice, using conforming
DOLFINx edge refinement. Neighbouring transition cells are refined as required
for conformity. The target region comes from the known profile geometry; it is
not discovered from numerical error. The final working target, set before
running the experiment, is <=5% relative concentration L2 error, lower
concentration/flux errors, and fewer cells and primal unknowns than uniform n=8.
The first level is an intermediate diagnostic, not required to meet 5%.

Velocity and diffusivity are evaluated analytically on each new mesh. No wind
solution is transferred or recomputed. Therefore this isolates transport
resolution and does not validate local refinement of computed wind or mixing.

## Geometry and integration checks

Every refined cell is assigned a parent using physical coordinates, bounding-box
candidates and all-four-vertex barycentric containment. Certified children must
tile each parent volume. The returned parent identifiers do not align with the
local ordering used by this audit; both identifier arrays are retained, and the
reported identifiers are not used to transfer data or certify geometry.
This is a numbering observation, not a claim of an upstream library defect.
A test deliberately replaces the reported IDs with zeros and verifies that the
geometric proof still succeeds.

Both levels retain fluid volume 23 m3, target volume 1 m3, exterior area 60 m2 and
building area 5 m2. All exterior facets lie on physical boundaries, with no
artificial interior boundary. Maximum child-parent containment violation is
1.07e-14 and relative parent-volume discrepancy 1.65e-14. Minimum shape quality
is 0.75595 (one denotes a regular tetrahedron). Global maximum edge length stays
0.43301 m; target-region maximum edge decreases to 0.21651 then 0.10825 m.

Source and objective quadrature remain degrees 18 and 8. Error/source audits
retain degree 20 inside or potentially intersecting the exact support. On cells
whose bounding boxes prove the exact concentration and flux vanish, the error
is integrated using the exact affine-field tetrahedral mass formula. A random
P1/BDM1 field check agrees with full degree-20 quadrature to the stated 1e-11
relative test tolerance. This optimization changes error evaluation cost, not
the PDE, physical source or concentration values. The original uniform-reference
wrapper keeps its full-quadrature default and reproduces its saved coarse error.

## Results

| Mesh | Cells | Relative concentration L2 error | Flux L2 error |
| --- | ---: | ---: | ---: |
| Uniform n=8 | 70,656 | 13.9748% | 0.02075857 |
| Local level 1 | 13,824 | 13.7368% | 0.02054608 |
| Local level 2 | 44,872 | 3.4864% | 0.00522654 |

The second level meets the working accuracy-and-cost target. Concentration error
falls by about a factor of four compared with uniform n=8, using 36.49% fewer
cells. The first level gives roughly the uniform-fine accuracy with 80.43% fewer
cells. Primal unknown counts are reported separately in the machine-readable
summary; wall-clock measurements are not used to claim a speedup because the
baseline run and error-evaluation costs differ.

Both local solves converge in six active-set iterations. The final relative KKT
residual is 3.99e-12 and constraint residual 5.55e-14. Concentration remains in
[0,1] without postprocessing. Normalized source-integration error is 3.54e-16,
and normalized summed cell-balance error is 4.57e-15. The final exterior-domain
concentration L2 error is 0.00028105; the improvement is not hiding a large
coarse-region tail.

Independent saved-field checks compute divergence from the actual affine flux
coefficients and independently integrate outlet moments using the analytic
velocity. The largest cell defect is 2.62e-16, global budget error 1.59e-16,
closed-face flux values are exactly zero, and outlet moment residual is
6.45e-21. Every exported concentration value is preserved exactly.
The final regression selection passes 29 tests, including the geometry and
full-versus-exact-exterior integration checks.

The earlier uniform coarse-rate failures remain unchanged. This result
establishes a more efficient resolution choice for this fixed reference, not a
general automatic adaptation policy or an accuracy guarantee for arbitrary
sources, computed-wind plumes or real city meshes. A separate coupled-wind test
is needed before carrying the strategy into the application solver.

## Reproduce and evidence

Use the real DOLFINx 0.11 environment and one MPI rank:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_local
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_local --mode audit
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest \
  tests/test_advection_diffusion_constrained_local.py \
  tests/test_advection_diffusion_constrained_refinement.py \
  tests/test_advection_diffusion_constrained_building.py \
  tests/test_advection_diffusion_constrained.py \
  tests/test_advection_diffusion_well_balanced.py -q
```

The study requires the saved uniform n=8 reference summary and state under
`output/verification/advection-diffusion-constrained-refinement/manufactured-n8`.
Those exact baseline inputs are included in the evidence archive.
Results live under `output/verification/advection-diffusion-constrained-local`:
unmodified XDMF/H5 and P1/BDM1 states, actual parent/child mesh tables and marked
edges, geometry certificates, errors, cost counts and independent audits.
The [audit](validation/advection-diffusion-constrained-local.json) records source
identity, runtime, input/code hashes, tests and archive path. A cost/error plot
shows uniform and local sequences without treating cell counts as elapsed time.
