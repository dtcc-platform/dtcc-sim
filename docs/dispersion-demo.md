# Small offline dispersion demo

Run from the repository root in the serial real Float64 DOLFINx 0.11
environment with PETSc MUMPS:

~~~bash
conda activate fenicsx-env
python -m pip install -e ".[advection-diffusion]"
python demos/dataset_urban_air_quality_simulation.py
~~~

The demo uses public Core/Sim APIs and no arguments, live city services,
Gmsh installation or saved research checkpoints. Missing numerical dependencies
raise an error; no synthetic solution is substituted. Close the plot to finish.

## What it computes

A 6 × 2 × 2 m wind tunnel contains the box
[2,3] × [0.5,1.5] × [0,1] m. Its native Core mesh uses the existing bluff-body
geometry and repairs boundary corners before the numerical conversion.
The Navier–Stokes wind uses the mixing-length closure with equilibrium log-law
inflow and walls. A 270-degree meteorological wind drives flow in the +x
direction, with 1 m/s specified at 1 m height.

A stationary Gaussian source is centred at (1,1,0.5) m, upstream of the box,
with width 0.5 m and assumed peak rate 1e-6 kg/(m^3 s). That is a volumetric
peak, not a total kg/s release. The diagnostic source_total is the actual
integrated fluid emission. Concentration is in kg/m^3. Effective diffusivity
is 0.01 m^2/s plus the accepted wind eddy viscosity divided by 0.7.

Inlet background is zero. Solids have zero total scalar flux. The explicit
open outlet uses background concentration on incoming flow and interior
concentration on outgoing flow. Wind and transport must meet their normal
acceptance checks.

The kinematic viscosity of 0.5 m^2/s deliberately makes this a small, viscous
demonstration. It is not representative urban meteorology or a calibrated
pollution prediction. Sources and geometry are idealized assumptions. The
calculation is steady: the plot is a stationary concentration field, not a
time animation.

## What is shown and saved

The script calls result.info(), then makes a horizontal section at z=0.5 m
with concentration_slice(result, height=.5). Core's section.plot(...) shows
a filled concentration map, metre axes and a scale bar. The empty central
rectangle is the building cross-section. Triangle colours are exact means of
the intersected CG1 field; they are not new independent concentration values.

![Filled concentration slice from the offline demo; the white gap is the box obstruction](../demos/images/dispersion.png)

Output is under output/dataset_urban_air_quality_simulation:

- input.dtcc: generated native input geometry;
- wind/solution_velocity.xdmf and wind/solution_pressure.xdmf, with HDF5 companions;
- concentration.xdmf/H5 and transport.vtu: three-dimensional scalar output;
- city.vtu: physical ground and box surfaces for ParaView context;
- solution.dtcc and dispersion.dtccpkg: native results and completed provenance;
- concentration_slice.vtu: the horizontal filled preview;
- diagnostics.json and timings.json.

Open transport.vtu with city.vtu in ParaView for the 3D field, or open
concentration_slice.vtu for the horizontal map. Fields share the same local
metric coordinates. The tunnel has no geographic CRS. Repeated runs replace
owned outputs and preserve unrelated files.

## Reuse a saved package

The slice helper only needs NumPy and Core, so it can also preview a package
after the numerical run has finished:

~~~python
from dtcc_core.datasets import load_model_package
from dtcc_sim.advection_diffusion import concentration_slice

result = load_model_package("output/dataset_urban_air_quality_simulation/dispersion.dtccpkg")
section = concentration_slice(result, height=.5)
section.plot(field="concentration", projection="xy",
             coordinate_unit="m", scale_bar=True, theme="light")
~~~

The [numerical-method guides](bounded-advection-diffusion.md) and
[source attribution](advection-diffusion-constrained.md) explain the active
formulation and its adaptations.

## Verification

The [validation record](validation/dispersion-demo.json) records the real
argument-free run, two-run test, package reload without a numerical runtime,
independent slice geometry/interpolation checks and exported VTU inspection.
The 8,832-cell case took about 88 seconds on the verification server; runtime
depends on hardware. A coarser trial failed the existing wind divergence
criterion, so the demo uses the established finer bluff-body mesh without
loosening any acceptance threshold.
