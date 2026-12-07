# Accuracy and resolution of constrained building transport

This study extends the [3D coupling check](advection-diffusion-constrained-building.md).
All numerical work runs on sahakyan. The public transport and wind solvers remain
unchanged; the separate mixed reference still uses the weighted primitive Type-2
objective, CG1 concentration, BDM1 numerical flux and bounded sparse KKT solves.
No concentrations or sources are clipped and no acceptance tolerances are relaxed.

## Distinct questions

The coupled building sequence uses n=4,6,8: 8,832, 29,808 and 70,656 tetrahedra.
The existing Navier--Stokes mixing-length wind is solved independently on each
mesh with the same physical parameters. Full quadratic wind and accepted spatial
mixing feed transport on the same mesh. Consequently field changes include wind,
mixing and transport discretization effects. They cannot be attributed solely
to the transport method. Molecular viscosity 0.5 m2/s makes this an idealized
controlled tunnel, not a calibrated urban-wind scenario.

The Gaussian source, clean inlet, closed walls, moment-based open outlet and
scalar diffusivity 0.01+nu_t/0.7 are unchanged. The Gaussian's integral is one
using its analytic box-minus-building normalization. Bounds and local/global
balance are checked on each mesh. There is no arbitrary upper concentration cap.

A separate fixed n=4 comparison uses integration degrees 10 and 14 with the
identical accepted wind and closure. Its degree-10 concentration reproduces
the preceding baseline exactly. The relative L2 changes are 1.36054e-5 in
concentration and 1.08440e-4 in flux: about 0.0014% and 0.011%. This passes the
1% working sensitivity gate. It does not establish quadrature accuracy for all
meshes or regimes.

## Independent 3D exact solution

To measure transport accuracy rather than only conservation, use

    c = sin(pi*(x-0.5))^4 sin(pi*(y-0.5))^4 sin(pi*z)^4

inside (0.5,1.5)x(0.5,1.5)x(0,1), and zero elsewhere. The field is C3 across
the support boundary. Its gradient vanishes on physical boundaries and near the
building, so its exact flux satisfies the same scalar boundary conditions.
The known physical concentration bounds are [0,1].

The manufactured velocity is (1+0.1*y^2, 0.05*z^2, 0.02*x^2), represented
exactly in P2, and the diffusivity is 0.03+0.002*x+0.001*y+0.001*z. This analytic
velocity is not a computed Navier--Stokes solution. Both coefficients are smooth
and its velocity has zero divergence. The independent source is expanded as

    source = (velocity-grad(D)).grad(c) - D*laplacian(c)

and the exact flux is velocity*c-D*grad(c). Neither reference is obtained from
the assembled discrete operator. A finite-difference divergence of the analytic
flux independently checks the expanded source. No interface source is needed:
the exact flux is continuous across the compact support boundary.

The same tetrahedral assembler and constrained optimizer are used. The test
explicitly supplies its source callback and degree-18 source quadrature; the
objective uses degree 8 and error/source audits degree 20. These optional hooks
leave the coupled Gaussian defaults unchanged. The support planes align with
the even-resolution voxel grid. Forcing includes prescribed sinks as well as
positive values. Its exact net source is zero.

Both concentration and independent numerical-flux L2 errors are measured at
physical quadrature points. Nodal interpolation of the exact concentration is
reported separately to show representation error; it is not a best-approximation
bound or a substitute for solving the PDE.

## Comparing actual coupled fields

The saved P1 and BDM1 fields are evaluated on their original tetrahedra. A
structured-voxel index selects native candidate tetrahedra; barycentric tests
locate the point. Direct FEniCS collision searches handle ambiguous face traces
and boundary cases. Random native fields and affine exact fields are checked
against that reference locator. There is no new triangulation or replacement
comparison field.

Differences are integrated on the finer physical mesh using degrees 6 and 10.
Fine tetrahedra can cross coarse element boundaries, so these are numerical
norm estimates, not exact common-refinement integrals. Agreement between the
two integration orders is screened separately at 1%. A native face trace can
have a tangential flux jump; the reference locator determines the representative
used on such measure-zero points consistently.

## Working gates and interpretation

The gates were fixed before observing the finer results:

- Each solve retains relative KKT and constraint residuals <=1e-10, concentration
  lower-bound violation <=1e-12 and source/budget errors <1e-8.
- Exact-reference concentration rates must exceed 1.5 on every tested refinement
  transition; flux rates must exceed 0.8.
- Coupled concentration and flux differences must decrease. The finest relative
  changes must be below 5% in both fields.
- Fixed-mesh integration-order changes and comparison-norm integration changes
  must be below 1%.

The relative mesh-change gate is a provisional resolution screen. It is not an
estimate of error against an exact coupled solution, observational validation,
or a universal application accuracy requirement. A coarse rate failure remains
recorded even if later rates improve. Passing unit tests means the checks work;
it does not override a failed numerical accuracy study.

## Reproduce

From the server checkout in its real DOLFINx 0.11 environment:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_building \
  --resolutions 6 8 --output output/verification/advection-diffusion-constrained-refinement
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_refinement \
  --resolutions 2 4 6 8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_refinement --mode quadrature
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_refinement --mode compare
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m \
  tools.verification.advection_diffusion_constrained_refinement --mode common
```

The n=4 coupled inputs come from the preceding accepted study and are copied,
not recomputed by the coupled sequence. Rebuild them with the building script
using `--resolutions 4` and the same refinement output directory if necessary.
The independent saved-field boundary/export audit is run for each new coupled
mesh. `--mode interpolation --resolutions 2 4 6 8` reports the nodal interpolation
context. Pair comparisons cache results only when input and source hashes match.
Failed component gates are retained and their modes exit nonzero. In particular,
the manufactured all-step accuracy screen and the approximate comparison
quadrature screen fail; the certified common-refinement mesh-change screen passes.


## Certified common-refinement norms

The degree-6/10 norm estimates disagree by 1.05% for concentration and 3.02% for
flux on the n=6/8 pair, exceeding the 1% comparison-integration target. This
failed result remains in `coupled-comparison.json`. Those percentages refer to
the measured mesh difference, not to the full field norm.

To resolve this uncertainty, construct integration-only meshes n=12 for n=4/6
and n=24 for n=6/8. Every integration tetrahedron is certified to lie inside one
original tetrahedron in each mesh: all four vertices have admissible parent
barycentric coordinates. The maximum observed containment violation is
1.16e-14, and integration volume is 23 m3. There are 238,464 and 1,907,712
integration tetrahedra respectively. No PDE is solved on these auxiliary meshes.

On a certified integration cell, both concentration and each flux component
are affine. The exact mass formula is

    integral_cell a^2 = volume/20 * ((sum_i a_i)^2 + sum_i a_i^2)

for the four vertex values of that affine polynomial. It integrates the
squared differences and reference norms directly, without quadrature choices.
Flux values at a common-cell vertex use the polynomial from that cell's own
parent; a tangential jump across a parent face is not averaged away. A separate
analytic quadratic integral over the box minus cube checks this implementation.
The original quadrature result is retained rather than relabelled as passed.

## Results

The exact-reference concentration and flux errors are:

| n | Concentration L2 error | Flux L2 error | Relative concentration error |
| --- | ---: | ---: | ---: |
| 2 | 0.09363177 | 0.10612239 | 65.48% |
| 4 | 0.05837633 | 0.06084000 | 40.83% |
| 6 | 0.03319129 | 0.03422535 | 23.21% |
| 8 | 0.01998172 | 0.02075857 | 13.97% |

Concentration rates are 0.682, 1.393 and 1.764; flux rates are 0.803, 1.419 and
1.738. Every individual solve passes its algebraic, bound and source/balance
checks. The all-step concentration-rate target remains failed. The finest
reference is substantially better resolved, but its concentration error is
still 13.97%. Its exact nodal interpolant has 12.33% relative error, reported as
representation context rather than a best-approximation bound. The independent
error-integration norm agrees with sqrt((35/128)^3) within 1e-8 relatively.

Certified coupled relative L2 changes are:

| Mesh pair | Concentration | Numerical flux |
| --- | ---: | ---: |
| 4 to 6 | 4.644% | 4.682% |
| 6 to 8 | 1.949% | 2.216% |

Both differences decrease and the finest changes meet the 5% working screen.
All three coupled meshes retain nonnegative concentration, zero closed-wall
scalar flux and numerical source balance, and pass the independent native-wind,
backflow and unchanged-export audits. The finest budget error is 4.45e-16.
The n=4 to n=8 constitutive flux L2 defect decreases from 0.12114 to 0.06351.

Global inventory, peaks and boundary partition remain separate diagnostics:

| n | Integral concentration | Peak concentration | Outward inlet flux | Outward outlet flux |
| --- | ---: | ---: | ---: | ---: |
| 4 | 6.131954 | 1.781650 | 0.01135263 | 0.98864737 |
| 6 | 6.183915 | 1.873441 | 0.00623738 | 0.99376262 |
| 8 | 6.202428 | 1.932046 | 0.00408961 | 0.99591039 |

The finest inventory change is about 0.30%, but the peak changes about 3.03%.
The small inlet escape is much more sensitive in relative terms; the
whole-field 5% screen must not be read as a 5% guarantee for every functional.
The reported inlet escape is diffusive transport to the prescribed clean inlet.

The final selected regression suite passes 27 tests. Its random-field/face-trace
and near-boundary checks validate the comparison locator against FEniCS, with
collision candidates filtered by barycentric membership to avoid tolerance-based
extrapolation. The accelerated degree-6 n=4/6 norms match the direct FEniCS
baseline exactly. Passing these tests does not override the failed rate screen.

`accuracy-summary.json` therefore records `all_working_accuracy_gates_passed=false`.
The [audit](validation/advection-diffusion-constrained-refinement.json) retains
runtime identities, source and field hashes, failed criteria, exact comparison
certificates and archive identity. The evidence includes original fields,
`manufactured-errors.png`, `coupled-profiles.png` and the actual profile samples.

A subsequent [local-refinement study](advection-diffusion-constrained-local.md)
targets the known support and reaches 3.49% relative error using fewer cells than
uniform n=8. This addresses the fixed reference resolution choice; adaptation
for computed-wind plumes remains separate work. The present results do not
establish arbitrary-source, city-scale or observed-concentration accuracy.
Public API/dataset integration, distributed execution and real-city validation
remain separate work.
