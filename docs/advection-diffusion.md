# Experimental steady advection–diffusion prototype

This first numerical stage solves one passive scalar on a supplied affine
DOLFINx mesh with real Float64 PETSc and DOLFINx 0.11. It is separate from
`air_quality_field`, which reconstructs observations. Computed-wind coupling
is verified below; the native Core model/dataset API is a subsequent
integration step.

The equation is

```
div(u c - D grad(c)) = s
```

with prescribed velocity `u`, positive scalar diffusivity `D`, and source `s`.
A scalar fallback or a same-mesh UFL coefficient supplies diffusivity.
For dimensional concentration [mass/m³], velocity is [m/s], diffusivity is
[m²/s], and source is [mass/m³/s]. No chemistry, deposition, buoyancy or feedback
from concentration to velocity is included. The steady model represents
continuous emissions under fixed wind; it does not describe a moving puff.

## Numerical formulation

The approximation is continuous P1 on affine intervals, triangles or tetrahedra.
The conservative advective operator includes `c div(u)`; discrete or prescribed
velocity need not be pointwise divergence-free. Diffusion is integrated by
parts. Dirichlet data are explicit facet-selector/value pairs. Other facets
have zero normal diffusive flux, with advective flux determined by the velocity.
Users must prescribe inflow data and appropriate walls for their scenario.

Residual-based SUPG adds

```
int tau (u.grad(v)) (div(u c) - div(D grad(c)) - s) dx
```

including source and the full conservative strong operator. The parameter is
`tau = h_stream/(2|u|) (coth(Pe)-1/Pe)` with
`Pe = |u| h_stream/(2D)` and
`h_stream = 2|u| / sum_i |u.grad(phi_i)|` using barycentric basis gradients.
A small-Pe series avoids subtraction cancellation; a large-Pe branch avoids
unnecessary hyperbolic evaluation. Zero velocity gives a zero stabilization
term. Cell quadrature degree is six.

This is the classical optimal parameter for the uniform, constant-coefficient
1D problem, extended directionally to multiple dimensions. It is not an
unconditional positivity guarantee or a complete urban turbulence model.
See Brooks and Hughes (1982), *Streamline upwind/Petrov–Galerkin formulations
for convection dominated flows*, DOI
[10.1016/0045-7825(82)90071-8](https://doi.org/10.1016/0045-7825(82)90071-8).

## Reproduce the numerical checks

From the repository root in the real DOLFINx environment:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion \
  --output output/verification/advection-diffusion
python -m pytest tests/test_advection_diffusion.py -q
```

The verification command fails if acceptance checks fail, and records:

- An exact 1D outflow boundary layer at high cell Peclet number, compared with
  unstabilized Galerkin as a negative control. Nodal accuracy is distinguished
  from resolving the continuous thin layer between nodes.
- The diffusion-dominated and zero-wind limits.
- 2D and 3D manufactured-solution mesh refinement, including a variable,
  non-divergence-free velocity to check conservative transport.
- A positive continuous-source case with known solution. Independently
  integrated physical source and boundary flux must agree increasingly under
  refinement; raw P1-gradient flux is approximate and not presented as an
  exactly conservative numerical flux.
- A synthetic 2D plume, numerical extrema, XDMF output and a headless PNG.

The direct linear solver reports its convergence reason and independently
computed algebraic residual. Negative values are reported without clipping.
The prototype returns a DOLFINx concentration Function and preserves its input
mesh. It does not yet return a Core mesh. Wind is solved separately and supplied
as a full finite-element Function.

## Coupling to computed wind

With a DOLFINx mesh and physical facet tags, the existing flow solver returns
its full quadratic velocity Function. Supply that same Function directly to
transport on the same mesh:

```python
from dtcc_sim import NavierStokesSolver
from dtcc_sim.advection_diffusion import (
    AdvectionDiffusionParameters, AdvectionDiffusionSolver,
)

wind = NavierStokesSolver(mesh=mesh, markers=tags, params=wind_params,
                          inlet_expression=inlet)
velocity, pressure = wind.simulate()
diffusivity = molecular_diffusivity + wind_params.nu_t / schmidt_number
transport = AdvectionDiffusionSolver(
    mesh=mesh, velocity=velocity, source=emissions,
    dirichlet=[(inflow_boundary, background_concentration)],
    params=AdvectionDiffusionParameters(diffusivity=diffusivity),
)
concentration = transport.simulate()
```

This example assumes a constant eddy-viscosity closure and explicit positive
Schmidt number. The verification uses D_m=0.01 m²/s, nu_t=0.03 m²/s and
Sc_t=0.5, 0.7 and 1.0. These are controlled test settings, not calibrated
atmospheric coefficients. Velocity and concentration use one local metric
coordinate frame. Native Core flow output and visualization files sample P2
velocity down to vertices; they are not interchangeable with the full
finite-element field. Neither transport nor this handoff modifies the mesh
or wind coefficients.

Run the computed-wind study in the same real DOLFINx environment:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_wind \
  --output output/verification/advection-diffusion-wind
python -m pytest tests/test_advection_diffusion_wind.py -q
```

The 2 × 1 × 1 m synthetic channel has an exact parabolic Poiseuille wind,
no-slip horizontal walls, slip lateral walls and an open flow outlet.
The explicit LU/MUMPS setting makes this small verification reproducible;
it does not replace the flow solver's production iterative default.

The source for the manufactured scalar is derived from the analytical
Poiseuille velocity, independently of the computed wind. Mesh refinement
checks scalar accuracy while verifying the velocity and pressure against
their exact solutions. A separate positive Gaussian source releases one
mass unit/s into the computed wind, with zero inlet concentration and zero
normal diffusive flux on other boundaries. Its source strength is normalized
using independent degree-ten quadrature; the transport solve uses degree six.

Budget diagnostics distinguish prescribed zero Neumann flux from raw P1
boundary gradients. The main boundary-condition estimate sums advective flux
and the inlet's raw-gradient diffusive flux. The all-boundary raw-gradient
estimate is also saved. Both are approximate diagnostics; neither is an
exact reconstructed numerical flux. Minima are reported without clipping.
Serial runs also save mid-height nodal concentration plots; XDMF fields are
saved in serial and MPI runs.

## Remaining integration work

A [controlled building-obstacle test](advection-diffusion-obstacle.md) extends
the same-mesh handoff. [Spatially varying mixing](advection-diffusion-mixing.md)
uses the accepted ABL or mixing-length eddy viscosity directly. Positivity
remains an experimental limitation. The native Core model/dataset API, shared
coordinate transformation for projected inputs, and road/factory emission
inventories also remain to be connected. The channel check does not establish
urban dispersion accuracy. Validation against measurements is separate from
these numerical checks.

## First validation on 2026-11-26

All numerical runs, renders and installed-package checks were performed on
sahakyan in a separate Python 3.12.16 environment with DOLFINx 0.11.0, real
Float64 PETSc 3.25.6 and the exact project Core pin. All 14 verification
criteria passed. The selected source suite passed 23 tests; the isolated wheel
passed all nine solver tests with import assertions excluding the source tree.
The earlier eight-test solver selection also passed on two MPI ranks.

The high-Peclet boundary-layer case has SUPG nodal error `1.12e-16` and
minimum concentration `-1.12e-16`, while unstabilized Galerkin reaches `-1.409`.
The thin continuous layer is still unresolved between nodes on this coarse
mesh; nodal agreement is not a claim of resolving that layer.

Manufactured L2 convergence rates were 1.96–1.98 in 2D, 1.92–1.97 for
variable conservative velocity, and 1.95–1.98 in 3D. Raw-gradient flux errors
in the positive 1D source case decrease from 1.41% to 0.74% to 0.38%.

The synthetic plume meshes use 100×25, 200×50 and 400×100 subdivisions.
Their minimum concentrations are `-7.22e-6`, `-2.89e-13` and zero. Raw-gradient
source/flux discrepancies decrease from 2.07% to 1.03% to 0.51%; these are
finite-element boundary-gradient estimates, not exact numerical-flux budgets.
No negative concentration was clipped or repaired. Both the stabilization
comparison and refined plume PNGs were visually inspected.

The [compact numerical audit](validation/advection-diffusion-initial.json)
records errors, source hashes, runtime versions, wheel hash and raw server
locations. This verifies the first prescribed-wind prototype; it does not yet
validate pollution transport around real buildings.

## Computed-wind verification on 2026-11-26

All nine coupled-study criteria passed on sahakyan. Scalar L2 rates were
1.89 and 1.94 on channel meshes with cross-section subdivisions 4, 6 and 8.
The exact quadratic wind was retained, and the handoff preserved both mesh
coordinates and wind coefficients. The selected transport suite passed all
12 tests in serial and all 12 on each of two MPI ranks.

For Sc_t=0.7, the positive-source refinement gives:

| Cross-section subdivisions | Minimum concentration | BC flux estimate error | All-boundary raw-gradient error |
| --- | ---: | ---: | ---: |
| 4 | -0.1583 | 1.71% | 31.69% |
| 8 | -0.00810 | 0.294% | 14.53% |
| 12 | 0 | 0.152% | 9.19% |

The last column includes raw P1 normal gradients on boundaries where zero
diffusive flux is imposed naturally. Those gradients remain a poor
coarse-mesh flux estimator; the smaller BC estimate uses the prescribed
Neumann value on those boundaries. Neither figure establishes exact local
conservation.

On the finest mesh, Sc_t=0.5, 0.7 and 1.0 give peak concentrations 3.257,
3.688 and 4.128 mass units/m³. Sc_t=1.0 still gives an unmodified minimum
of -0.000361. This sensitivity and the coarse-mesh undershoots show why
positivity and atmospheric calibration cannot be inferred from the handoff
check. The main Sc_t=0.7 plume map was visually inspected.

The [coupled numerical audit](validation/advection-diffusion-wind.json)
records the exact source hashes, runtime, mesh errors, sensitivity and
server evidence locations.
