# Urban air-quality simulation

Start here for the maintained experimental passive-dispersion workflow. Import
dtcc_sim to register urban_air_quality_simulation. The catalog title is
“Urban Air Quality Simulation (Passive Dispersion)”; the equation package remains
advection_diffusion.

## Run and inspect

1. Install the real DOLFINx 0.11 runtime from fenicsx-env.yml, with PETSc MUMPS,
   then install dtcc-sim[advection-diffusion].
2. Run the [offline demo](../demos/dataset_urban_air_quality_simulation.py).
   The [demo guide](dispersion-demo.md) explains the filled concentration slice,
   output files and assumed source units.
3. For real city geometry, use the optional
   [Johanneberg example](../demos/dataset_urban_air_quality_johanneberg.py).
   It downloads terrain/buildings or reuses the shared city cache. Rates are
   explicitly assumed; it is not an observed pollution reconstruction.

The [dataset guide](urban-dispersion.md) covers supplied meshes, wind parameters,
fields and provenance. The [emissions guide](dispersion-emissions.md) defines
point/road JSON, SI units, feature-level normalization and open boundaries.
Every supplied mesh must have projected metre axes or no CRS for local metres.
The [bounded solver guide](bounded-advection-diffusion.md) and
[reference notes](advection-diffusion-constrained.md) explain the active method.

## Engine and local Python

Remote parameters can contain an emissions FeatureCollection directly. Omit
output_dir; temporary numerical files are cleaned after the returned Core model
is built. The model remains exportable as a dataset package. Local Python callers
can use load_emissions(path) to populate emissions, and supply output_dir to
retain numerical/debug outputs. emissions_path is not a dataset parameter.
The open outlet is the default; choose outlet_policy="outflow" explicitly for
strict outflow rejection.

## Representative regressions

The air-quality-runtime workflow creates the real environment and requires
DOLFINx/MUMPS compatibility before running numerical checks:

- tests/test_air_quality_review.py: metric CRS, public schema, temporary outputs
  and package export after cleanup.
- tests/test_emissions.py: source units, mass audits and invariance to adding a
  collinear road vertex.
- tests/test_bounded_open_boundary.py: incoming/outgoing flux and known solutions.
- tests/test_bounded_advection_diffusion.py: variable-diffusion affine reference.
- tests/test_dispersion_dataset.py: accepted same-mesh wind/closure coupling,
  native fields, failed-run cleanup and package provenance.
- tests/test_dispersion_demo.py: the actual offline demo, plotting and repeat runs.

The last two broader selections can be run locally in the same real runtime.
The CI selection intentionally uses small independent cases.

The [review record](validation/air-quality-review.json) records the
executed selections, source hashes and the completed 43,246-cell Johanneberg
example. That city run took about 646 seconds on sahakyan, including geometry
preparation; this is a runtime measurement for that mesh, not a city-scale
speedup claim. Its package was reopened and its filled slice inspected. A separate
[follow-up audit](validation/air-quality-recheck.json) records finite-input and
normalization checks, malformed-request validation, installed-package tests and
source equivalence on the saved city mesh.

## Historical studies and remaining scope

The [experimental handoff](dispersion-experimental-handoff.md),
[city study](dispersion-city-validation.md),
[wind refinement](dispersion-final-wind.md) and other validation records retain
their captured source/runtime identities. Earlier JSON records preserve earlier
API names and hashes; they are evidence for those runs, rather than a claim that
every study was rerun for the current API. Maintained usage is described above.

Conservation and bounds do not establish atmospheric accuracy. This steady,
serial scenario model has no chemistry, deposition, buoyant plume rise, measured
weather coupling or observed-pollution calibration. Wind, mesh and source-width
sensitivity remain material. Reusing an accepted wind across emission scenarios
and reducing assembly memory are performance follow-ups; no city-scale speedup
is claimed.
