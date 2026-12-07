# Experimental computed-wind dispersion

Importing dtcc_sim registers urban_air_quality_simulation in Core's dataset
registry. It solves stationary Navier–Stokes wind and bounded conservative
passive-scalar transport on the same tetrahedral mesh. Full accepted P2 velocity
and the frozen accepted eddy-viscosity expression enter transport without a
projection. Effective diffusivity is parameters.diffusivity plus the accepted
eddy viscosity divided by turbulent_schmidt (default 0.7).

For a small offline example with a box obstruction, run
[the standalone dispersion demo](dispersion-demo.md). It uses the public
dataset API and needs no downloaded city mesh or saved research checkpoints.

## Supplied native geometry

Run in the serial real Float64 DOLFINx 0.11 environment with PETSc MUMPS and
the advection-diffusion extra installed. Given a native tagged .dtcc VolumeMesh:

    from dtcc_core import datasets
    import dtcc_sim

    result = datasets.urban_air_quality_simulation(
        bounds=[319845., 6397785., 320095., 6398035.],
        mesh_path="city.dtcc",
        output_dir="output/dispersion",
        mesh_crs="EPSG:3006",
        source_center=(319900., 6397900., 5.),
        source_sigma=5.,
        source_strength=1.e-6,
        concentration_unit="kg/m^3",
        parameters={"diffusivity": .01},
    )
    result.info()

The supplied bounds must match the mesh's horizontal extent. All source positions
use input coordinates, including the input vertical reference. The Gaussian
centre must lie in fluid, outside buildings. Its source is

    source_strength * exp(-|x-source_center|^2 / source_sigma^2)

source_strength is a **peak volumetric rate**, in concentration per second.
The peak rate stays fixed, and the integral covers the part of the Gaussian
inside the fluid domain.
Diagnostics report its integrated source and audit quadrature sensitivity.
For a positive release, the assembly quadrature must sample within one source
width of the centre before wind is computed. An unresolved source requires a
wider kernel, a finer mesh or a higher source quadrature degree.

## Generated geometry and wind controls

Omit mesh_path to use the existing shared city-volume generation/cache API.
Generated coordinates use EPSG:3006. Use the common Johanneberg bounds above
for city examples. Source elevation and position must be chosen from the actual
terrain and buildings; the illustrative position above is not a verified live
city source location.

wind_parameters accepts NavierStokesParameters or a dictionary of overrides.
Dictionary settings inherit the dataset defaults of mixing-length viscosity,
equilibrium log-law inlet, log-law walls and slip side/top boundaries.
Geometry and cache settings live in the same wind_parameters,
including mesh_max_mesh_size, mesh_domain_height and mesh_cache_dir.
For the common city setup, set mesh_max_mesh_size=12.5, mesh_domain_height=80.,
mesh_lod="lod2" and mesh_cache_dir="output/city-mesh-cache".

The dataset workflow requires slip side/top boundaries, positive explicit
wind forcing, an inlet and outlet, no closed cavity and no wind mesh refinement.
Weather forcing and wind mesh refinement are rejected explicitly. The wind must
pass its existing acceptance checks. The scalar uses prescribed background
concentration at the wind inlet, advective outflow at the wind outlet and zero
total scalar flux on solid and remaining slip boundaries. The default outlet_policy="open" selects
incoming-background/outgoing-interior flux moments. See
[point and road emissions](dispersion-emissions.md) for the condition and audits.

## Point and road inputs

Use emissions with a JSON FeatureCollection instead of the three Gaussian settings to supply mass rates
for industrial points or traffic LineStrings. The [emissions input guide](dispersion-emissions.md)
defines required SI units, projected release coordinates, source attribution,
fluid-mass normalization and the distinction between assumed and inventory rates.

## Results and provenance

The result is a native Core VolumeMesh in input coordinates and CRS. It contains
vertex concentration, conservative cell-mean scalar_flux, source_integral and
cell_balance_error. Velocity, pressure and speed are vertex previews of the wind;
these previews are not used to drive transport and do not retain its P2 degrees
of freedom. Concentration units are caller-declared and must match source units.
The workflow does not convert units.

output_dir is optional. When omitted, the library uses a temporary directory,
cleans it after the solve, and returns a model that can still be exported as a
Core package. Engine jobs should omit output_dir and send emissions inline.
Specify output_dir to retain numerical/debug files locally. Supplied mesh CRSs,
including Gaussian-only runs, must be projected with metre axes. Meshes without
a CRS are interpreted as local metres.

An explicit output directory contains:

- concentration.xdmf/H5, transport.vtu and coordinate-frame metadata;
- wind/ with the wind solver's exports and diagnostics;
- city.vtu with physical tagged ground/building faces;
- solution.dtcc with native fields;
- diagnostics.json and dispersion.dtccpkg with completed-run provenance.

Core's package contains the mesh, field associations/units, request, limitations,
coordinate frame, accepted wind diagnostics, actual source/boundary settings,
numerical reference identity and hashes of numerical code and assembled inputs.
Packages retain source/input hashes; they do not embed external input files,
full CFD checkpoints or executable UFL closure expressions. Reopen a package
with dtcc_core.datasets.load_model_package. Standalone .dtcc and VTU files do not
carry the full dataset context.

format="dtccpkg", "dtcc" or "vtu" returns bytes; omitting format returns the model.
Repeated runs replace owned outputs and preserve unrelated files. The inline emission object is independent of worker filesystem paths.
After runtime preflight succeeds, prior completion artifacts are removed before
preparing the run; subsequent build failures, including package or formatted-return
export failures, remove completion artifacts and reset completed-run metadata.
Intermediate numerical/debug files can remain for diagnosis. Requests rejected by argument validation and
unsupported runtimes fail before clearing existing outputs. Do not use solution.dtcc in the output directory as input.

## Validation and limits

tests/test_dispersion_dataset.py exercises real small wind/transport solves,
exact equivalence to the direct transport API using the same accepted fields,
nonzero differences between P2 wind and CG1 previews, generated-provider plumbing,
input coordinates, native fields and moved package reloads. The
[dataset validation record](validation/urban-dispersion-dataset.json) records
the executed checks.

The separate [Johanneberg study](dispersion-city-validation.md) records real
city execution, measured runtime and substantial mesh/source sensitivity.
These default offline checks do not acquire city data. The existing wind
model can be too windy in sheltered wakes, and mesh/source resolution can
dominate concentration accuracy. The serial direct KKT solve has no city-scale
cost claim. This is steady passive scalar transport without chemistry,
deposition, buoyancy or observed pollution calibration. It is experimental
scenario output, not a validated pollution forecast.

The [experimental handoff guide](dispersion-experimental-handoff.md) summarizes
the final runtime/package checks, controlled numerical studies and limits.
