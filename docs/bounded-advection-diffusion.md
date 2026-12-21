# Reusable bounded transport backend

BoundedAdvectionDiffusionSolver is an opt-in numerical backend for steady
conservative transport on affine tetrahedral Core or DOLFINx meshes. It uses CG1
concentration, independent BDM1 flux, cell-balance constraints and concentration
bounds in a sparse active-set solve. Core input returns a Core VolumeMesh;
DOLFINx input returns a Function.

The existing AdvectionDiffusionSolver and its SUPG/none settings retain their
boundary contract. This backend has explicit total-flux conditions and its own
parameter type. It does not import the verification tools or assume a particular
box size, inlet position, building, Gaussian source or coordinate origin.

## Runtime and installation

Use the real Float64 DOLFINx 0.11 environment with PETSc built with MUMPS.
Install the optional SciPy dependency in that environment:

    python -m pip install -e ".[advection-diffusion]"

The backend currently uses one MPI rank and local metric Float64 coordinates.
It rejects unsupported runtimes and parallel calls before numerical preparation.
Parameters and boundary specifications can be imported without FEniCSx;
numerical classes load when requested; SciPy is used only by numerical APIs.

## Example

This example uses a domain away from the verification tunnel's coordinates:

    import numpy as np
    from mpi4py import MPI
    from dolfinx import mesh
    from dtcc_sim.advection_diffusion import (
        BoundedAdvectionDiffusionSolver,
        BoundedAdvectionDiffusionParameters,
        TransportBoundary,
    )

    domain = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([2., 3., 0.]), np.array([4., 4., 1.])],
        [8, 4, 4], cell_type=mesh.CellType.tetrahedron,
    )
    parameters = BoundedAdvectionDiffusionParameters(lower_bound=0.)
    solver = BoundedAdvectionDiffusionSolver(
        mesh=domain, velocity=(1., 0., 0.), source=1., diffusivity=.1,
        params=parameters,
        boundaries=[
            TransportBoundary(
                "concentration", selector=lambda p: np.isclose(p[0], 2.),
                value=0.,
            ),
            TransportBoundary(
                "outflow", selector=lambda p: np.isclose(p[0], 4.),
            ),
            TransportBoundary(
                "closed",
                selector=lambda p: ~np.isclose(p[0], 2.) & ~np.isclose(p[0], 4.),
            ),
        ],
    )
    concentration = solver.simulate()
    print(solver.diagnostics["passed"])

No coordinate translation or CRS conversion is performed by this low-level API.
All coefficients and callbacks use the supplied numerical mesh frame.
The input geometry and finite-element coefficient arrays are preserved.

## Boundary inputs

At least one concentration boundary is required; pure-flux problems needing a
gauge constraint are outside this backend. Every exterior facet must be covered
exactly once. Missing, overlapping,
interior or foreign-mesh facet selections raise an error.

| Kind | Prescribed quantity | Numerical condition |
| --- | --- | --- |
| concentration | Scalar value | Strong CG1 nodal concentration; normal scalar flux is free |
| closed | No value argument | Zero total normal scalar flux |
| outflow | No value argument | Zero diffusive flux in three P1 face-test moments |
| open | Incoming background concentration | Upwind total-flux moments using interior concentration for outgoing air |

A selector receives physical **facet midpoints**, shaped (3, number of exterior
facets), and returns one Boolean per facet. This allows complement selectors
without ambiguity at vertices where different boundary types meet.
Concentration specifications sharing a node must give compatible values there.

For DOLFINx input, pass same-mesh dimension-2 facet_tags and select tags:

    boundaries = [
        TransportBoundary("concentration", tags=10, value=0.),
        TransportBoundary("outflow", tags=20),
        TransportBoundary("closed", tags=(30, 31)),
    ]

Each specification must match exterior facets. A tag tuple selects their union.
Outflow is checked for incoming velocity at face assembly samples; inflow needs
prescribed concentration. The outflow condition is a moment condition:
quadratic velocity times linear concentration need not equal the BDM1 normal
trace pointwise.

Explicit open boundaries accept value=background and use upwind face moments.
The strict outflow kind still rejects incoming velocity. See
[open-boundary verification and emission inputs](dispersion-emissions.md).

## Coefficients and parameters

Source and diffusivity accept finite real constants, scalar same-mesh UFL
expressions/Functions, or callbacks. Velocity accepts a length-three constant
vector, a same-mesh vector expression/Function, or a callback.
A callback receives physical coordinates shaped (3,N), returning (N,) for a
scalar or (3,N) for velocity; scalar callbacks may return a scalar constant.
Concentration boundary values accept the scalar forms and are sampled at CG1
nodes. Foreign UFL meshes are rejected. Coefficients are evaluated at their
full expression degree without a CG1 or cell-average projection.

Diffusivity must be positive at assembly points and cell vertices. These sample
checks do not prove positivity everywhere for an arbitrary user expression.
A supplied wind and accepted mixing expression must already use this mesh;
the backend does not recompute or implicitly transfer them.

| Parameter | Default | Meaning |
| --- | --- | --- |
| diffusivity | 0.01 | Constant used when the constructor override is omitted |
| lower_bound | 0.0 | Concentration lower bound; None removes it |
| upper_bound | None | Optional finite physical concentration upper bound |
| quadrature_degree | 10 | Objective integration degree |
| source_quadrature_degree | None | Source integration degree; defaults to objective degree |
| max_iterations | 100 | Active-set iteration limit, reported accurately on exhaustion |
| open_quadrature_degree | 12 | Open-boundary face rule; independent higher-rule audit |

Bounds should reflect known physical or reference limits. Positivity and
conservation alone do not establish solution accuracy. Bounds are enforced in
the optimization. No concentration clipping or source
renormalization is applied. Fixed boundary data must satisfy the bounds.
The relative KKT and equality tolerances are 1e-10 and bound tolerance is 1e-12.
For a zero reduced equality right-hand side, equality residuals use an absolute
floor of one together with row-throughput scaling; a relative residual to zero
would be undefined. Independent absolute local/global balance checks still use
1e-8, and geometric divergence/outflow moment checks use 1e-10.

## Results and diagnostics

For DOLFINx input, simulate() returns concentration and stores it as solver.solution.
Optional output_dir writes the same concentration to XDMF/H5 plus diagnostics.
Diagnostics include bounds, cell/global budgets, source-integration checks,
boundary counts and flux totals, iteration counts, residuals, runtime identity,
reference formulation and SHA256 hashes of numerical sources and assembled inputs.

The following read-only arrays expose the conservative numerical flux:

- flux_moments: shape (faces,3), endpoint normal values times face area/3.
  Their sum is the integrated face flux; they are not the P1 test moments.
- face_vertices: corresponding CG1 node indices, in sorted order.
  Node coordinates come from concentration.function_space.tabulate_dof_coordinates().
- cell_face_indices and cell_face_signs: map each tetrahedron to the four
  globally oriented face rows and its outward signs.
- cell_source_integrals: the actual integrated source per cell.
- cell_flux: the affine BDM1 vector evaluated at the centroid, also its cell mean.
- cell_balance_errors: independently reconstructed geometric divergence budgets.

The global orientation is outward from the first incident cell in the numerical
cell ordering. boundary_faces groups indices into face_vertices by boundary kind;
these are numerical face rows, not native MeshTags facet indices.

## Native Core meshes and results

The same BoundedAdvectionDiffusionSolver accepts a Core VolumeMesh. It converts
a private copy through the shared Sim converter, computes in Float64 coordinates
relative to the domain minimum, and restores the backend mesh to the exact input
coordinates after success or failure. The supplied mesh is never changed.
Input CRS is retained; mesh_crs can declare a missing CRS and rejects conflicts.
Translation does not reproject coordinates: input coordinates must use metres.

For native input, all callbacks (velocity, source, diffusivity, concentration
values and boundary selectors) receive input coordinates shaped (3,N).
Selectors classify facet midpoints. Tags select the Core mesh's tagged boundary
faces; omit facet_tags. Untagged meshes work with selectors.

Velocity, diffusivity, source and concentration values also accept a Core Field
whose values are ordered on this input mesh. Vertex fields become CG1; cell fields
become DG0, with scalar dim=1 or vector dim=3 as appropriate. Field values are
copied and never modified. Concentration boundary Fields must use vertices,
so shared boundary nodes have unambiguous values. Use velocity in m/s, diffusivity in m^2/s and source in
concentration/s; units are not converted. A vertex wind field contains linear
variation and does not preserve a quadratic CFD velocity or its closure.
Higher-order same-mesh expressions remain available through the low-level API.
Domain-free UFL constants also work for native input; expressions tied to another
mesh are rejected.

For example, given a native tetrahedral volume mesh named domain:

    solver = BoundedAdvectionDiffusionSolver(
        mesh=domain, mesh_crs="EPSG:3006",
        velocity=(1., 0., 0.), source=0., diffusivity=.1,
        boundaries=[TransportBoundary(
            "concentration",
            selector=lambda p: np.ones(p.shape[1], dtype=bool), value=1.,
        )],
        concentration_unit="kg/m^3", output_dir="output/bounded-transport",
    )
    result = solver.simulate()
    result.info()

The result is a separate VolumeMesh with original vertex/cell ordering,
boundary markers, CRS and unrelated input fields. Solver-owned fields replace
existing fields with the same names:

| Field | Association | Meaning |
| --- | --- | --- |
| concentration | vertex, dim=1 | Bounded CG1 concentration |
| scalar_flux | cell, dim=3 | Mean total BDM1 flux beta*c-D*grad(c) |
| source_integral | cell, dim=1 | Integrated source |
| cell_balance_error | cell, dim=1 | Integrated flux divergence minus source |

concentration_unit defaults to dimensionless "1". Flux units are concentration
times m/s; source integral and balance error are concentration times m^3/s.
Raw conservative arrays remain in backend ordering; result fields use native
ordering. solver.solution retains the backend Function and solver.result the
native model. Repeated calls replace the result without changing input fields.

Native output_dir writes concentration.xdmf/H5, transport.vtu with vertex and
cell fields, concentration.coordinates.json and diagnostics.json. All geometry
is in input coordinates. Diagnostics record the coordinate frame, input mesh
hashes and adapter source hash in addition to the numerical provenance.
Unrelated files are preserved. The [computed-wind dataset](urban-dispersion.md) adds Core Context/Package
provenance; a standalone native model alone is not a dataset package.

The [Core adapter validation](validation/bounded-advection-diffusion-core.json)
records real affine solves, varying coefficient fields, boundary-tag equivalence,
translated CRS meshes, exact input preservation and persisted field checks.

## Linear solve accuracy

Each active-set KKT system uses MUMPS LU with three residual-correction
solves reusing the same factors. Corrections solve the unchanged matrix
equations. Residual arithmetic uses NumPy longdouble, whose extra precision
depends on the platform; PETSc matrices, solutions and returned fields stay
Float64. The candidate with the smallest componentwise backward error is
retained. This does not alter source terms, bounds or the active-set tests.

Independently recomputed KKT and balance residuals must still meet 1e-10,
with bound violations at most 1e-12. A repeated active set that misses
these criteria still raises. Numerical acceptance does not prove spatial
accuracy. The [wind-refinement study](dispersion-wind-refinement.md) retains
a rejected near-tolerance city case and documents the controlled reruns.

## Verification and scope

The [backend audit](validation/bounded-advection-diffusion-backend.json) records
independent affine solutions on translated/rotated meshes, variable diffusivity,
zero-source nonzero-boundary cases, active upper bounds, selector/tag and
callback/UFL equivalence, invalid-input checks, packaging and MPI rejection.
The saved n=4 computed-wind replay matches the prototype concentration and
normal-flux arrays exactly; independent budget and export checks pass.
The reference replay is runnable with:

    python -m tools.verification.advection_diffusion_bounded_backend

Geometry, active-set and direct-KKT kernels live in the library; the old
research scripts re-export them. Case-specific assembly and exports remain in
verification code for independent reference comparisons.
The method remains a weighted primitive Type-2 CG1/BDM1 adaptation of
[the numerical reference](https://arxiv.org/abs/1506.06099v2), not its stabilized
section-4.3 formulation. The [computed-wind dataset](urban-dispersion.md) uses
this backend without projecting its accepted wind. MPI and scalable KKT solution
remain separate work. The direct
serial solver is experimental and has no measured city-scale speedup claim.

## Horizontal result previews

For a native Core result with a scalar CG1 vertex concentration field:

    from dtcc_sim.advection_diffusion import concentration_slice

    section = concentration_slice(result, height=.5)
    section.plot(field="concentration", projection="xy",
                 coordinate_unit="m", scale_bar=True)

Height uses the input vertical reference and must be strictly inside the
volume extent. The helper intersects the tetrahedra with a horizontal plane,
interpolates vertex values along edges and stores each triangle's exact
linear-field mean as a face field. Input coordinates, CRS and field units are
retained without modifying the input. Buildings remain gaps in the fluid
section. This is a filled preview of the 3D result, not a 2D numerical model.
It can also be created from a reopened native package without FEniCSx.

The [Johanneberg demo](dispersion-demo.md) computes wind and transport together
and saves a ParaView-readable slice using the same API.
