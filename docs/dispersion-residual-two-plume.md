# Weak-diffusion two-plume refinement check

This tests the unchanged h²/D constitutive-residual rule in an additional
transport regime after the [successive-refinement study](dispersion-residual-convergence.md).
It uses two separated lobes and tenfold weaker diffusion. The profile family
and tunnel obstacle geometry remain shared with the preceding benchmark;
this is a robustness check, not an independent validation methodology.

## Fixed problem and protocol

The fluid region is the 6 × 2 × 2 tunnel minus the same ground-attached cube.
Two unit-box supports start at (0.5,0.5,0) and (4,0.5,0). Each contains a
product of three sine-fourth factors; their amplitudes are 0.6 and 0.9.
The supports do not overlap and the concentration and gradient vanish at
their boundaries. Thus concentration and total flux vanish on the physical
walls, and the homogeneous inlet, closed-wall and strict-outflow laws match
the exact field.

The prescribed divergence-free velocity is
(1+0.1y², 0.05z², 0.02x²). Diffusivity is
D=0.003+0.0002x+0.0001y+0.0001z, exactly one tenth of the preceding fixture.
This increases the relative strength of advection. The signed source is an
analytic manufactured forcing, not an emissions inventory. An expanded
NumPy formula is checked against independently differentiated UFL flux
divergence. No computed wind, closure or city fields enter this study.

The budget is fixed before solving: base n=4, a residual-selected nested
mesh within 0.5% of 29,808 cells, and an n=6 uniform control. The unchanged
score uses only the coarse numerical concentration and full affine flux,
prescribed coefficients and geometry. Its integration at degrees 10/14 must
agree within 1% relative L1. Exact errors and support masks do not select
cells. The selected mesh hash is frozen before either fine solve.

All cases use the production bounded solver with [0,1] bounds, objective
degree 8, source degree 18 and at most 100 constrained iterations.
Geometry, nesting, physical surfaces and the two-unit support volume are
checked. Error integration uses degrees 20/24; exterior affine errors are
integrated analytically. The concentration squared norm is
(0.6²+0.9²)(35/128)³, and flux normalization is audited at tensor Gauss
orders 32/48.

Numerical acceptance and error-measurement checks are separate from the
accuracy screens. Decreasing concentration/flux errors and lower errors
than the matched uniform control are reported even if a screen fails.
There is no score tuning or extra mesh level in response to the results.

## Reproduction

Use serial real Float64 DOLFINx 0.11 with OMP_NUM_THREADS=1 and
OPENBLAS_NUM_THREADS=1, from the repository root:

    python -m tools.verification.dispersion_residual_two_plume

This run needs no saved city or preceding numerical states. Results go to
output/verification/dispersion-residual-two-plume. The small fixture tests
also check source divergence through finite differences of exact flux,
lobe amplitudes, analytic normalization and rejection of cut support cells.

This study cannot establish a general error estimator, an accuracy tolerance,
city mesh convergence or agreement with measured pollution.

## Results

| Mesh | Cells | Concentration error | Flux error |
| --- | ---: | ---: | ---: |
| base | 8,832 | 34.94% | 32.26% |
| residual | 29,778 | 10.70% | 10.31% |
| uniform | 29,808 | 17.24% | 16.12% |

The adaptive/uniform concentration-error ratio is 0.621: about 37.9% less
concentration error at a 0.101% cell-count difference. The adaptive solve
was about 12.2% faster in this run; this single timing is observational.
All numerical acceptance and error-measurement checks passed, as did 19 focused tests.
Adaptive and uniform solve times were 552 s and 629 s respectively; the coarse solve took 169 s.
The exact maximum is 0.9; adaptive and uniform nodal maxima were 0.9696 and 0.9687.
Both exceed the exact maximum by about 7.6–7.7% while satisfying the
configured [0,1] bounds. Lower overall L2 error does not guarantee accurate
local peaks. The refinement improves overall accuracy but does not remove
this peak error.
All four accuracy screens passed: adaptive concentration and flux errors
are lower than both the coarse result and the matched uniform control.
This supports the fixed rule in this additional regime without proving
general reliability or an automatic accuracy tolerance.

The study took 1442 seconds with 1.87 GiB peak process memory.
The [validation record](validation/dispersion-residual-two-plume.json) contains
all cases, numerical checks, source identities and state hashes.
