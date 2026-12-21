# Controlled building-obstacle transport check

This numerical test passes the full P2 velocity from Navier–Stokes directly
to the P1 SUPG transport solver on a building-conforming DOLFINx mesh.
It extends the [channel handoff check](advection-diffusion.md).
It is not a calibrated atmospheric dispersion model or a new public dataset.

## Geometry and boundary conditions

The fluid domain is a 6 × 2 × 2 m tunnel with the cube
[2,3] × [0.5,1.5] × [0,1] removed. The exact fluid volume is 23 m³;
the exposed building wall and roof area is 5 m². Building faces align with
mesh planes and are physical exterior facets, rather than zeroed source cells.

Wind uses no-slip ground/building walls, slip tunnel sides/top and an open
outlet. The inlet is u=(z(4-z)/4,0,0) m/s. Explicit viscosity nu=0.5 m²/s
and constant eddy viscosity nu_t=0.03 m²/s keep this a controlled,
low-Reynolds-number test. Small direct LU/MUMPS solves retain the flow
solver's existing residual, divergence and leakage acceptance limits.
These coefficients do not represent atmospheric calibration.

The scalar has zero inlet concentration and zero normal diffusive flux
on all other boundaries. A positive Gaussian at (1.1,1,0.5) m with width
0.3 m is normalized to one mass unit/s over the actual fluid mesh.
Its total strength is independently integrated with degree-ten quadrature;
the transport solve uses degree six. D_eff=0.01+0.03/0.7 m²/s.
There is no chemistry, deposition or wind feedback.

## Reproduce

Run in the real Float64 DOLFINx 0.11 environment from the repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m tools.verification.advection_diffusion_obstacle \
  --resolutions 4 6 --output output/verification/advection-diffusion-obstacle
python -m pytest tests/test_advection_diffusion_obstacle.py -q
```

Resolution n gives box subdivisions (6n,2n,2n) before removing the cube.
Use even n to keep all building faces aligned. The automated study requires
at least two increasing resolutions. The n=2 numerical wind is underresolved:
its dimensionless divergence was 0.175, above the unchanged 0.1 acceptance
limit, so that run was rejected. The geometry can still be checked at n=2.

Each accepted case saves concentration and sampled visualization wind fields,
city boundary context, diagnostics and a serial mid-height nodal plot.
The numerical handoff uses the full P2 velocity, rather than the sampled
visualization field. Coordinates and wind coefficients must remain unchanged.
MPI runs save fields and diagnostics without serial plots.

## Interpretation

The study checks exact fluid volume and building surface area, full P2
handoff, accepted wind, transverse deflection, normalized source, no solid
advection, no outlet backflow and refinement of the scalar boundary budget.
A backflow-free outlet matters because scalar inflow data are prescribed
only at the tunnel entrance.

The main flux estimate uses advective boundary flux plus the raw P1-gradient
diffusive flux at the Dirichlet inlet. It uses the prescribed zero Neumann
flux on other boundaries. A separate all-boundary raw-gradient estimate
includes approximate gradients at walls and the outlet. Neither diagnostic
is an exactly reconstructed conservative flux; raw P1 boundary gradients
can remain inaccurate even when the prescribed-boundary estimate is small.

All negative concentrations are retained and reported. SUPG is not
positivity preserving. A two-mesh obstacle study checks integration behavior
and sensitivity; it does not establish a convergence order or replace the
independent manufactured channel reference. [Variable atmospheric eddy viscosity](advection-diffusion-mixing.md) has a
separate coupling check. Native Core/dataset coupling, real emission inventories and
validation against measurements remain separate work.

## Verification on 2026-11-26

All nine obstacle-study criteria passed on sahakyan. The combined transport
selection passed 16 tests; the four building-specific tests also passed on
each of two MPI ranks. Both accepted mid-height maps were visually inspected.

| Resolution | Fluid tetrahedra | Dimensionless wind divergence | Minimum concentration | BC flux estimate error | Raw-gradient flux error |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 8,832 | 0.0600 | -0.00327 | 0.0536% | 15.77% |
| 6 | 29,808 | 0.0320 | 0 | 0.0178% | 11.51% |

The wind divergence acceptance limit remained 0.1; no numerical tolerances
were relaxed. Solid-wall advective leakage and outlet backflow were zero
on both accepted meshes. Peak concentrations were 3.6464 and 3.6644 mass
units/m³. The small coarse-mesh undershoot was not clipped. A nonnegative
finest solution for this case is not a general positivity guarantee.

The all-boundary raw-gradient estimate remains inaccurate even after
refinement and must not be presented as exact conservation. The smaller BC
estimate uses the imposed zero Neumann flux at walls and the outlet.

The [compact numerical audit](validation/advection-diffusion-obstacle.json)
records source/runtime identity, measured results, test evidence hashes and
the server archive location. This is a controlled coupling check rather
than physical validation against a building-dispersion experiment.
