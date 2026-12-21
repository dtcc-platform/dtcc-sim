# Johanneberg air-quality simulation demo

Run from the repository root in the serial real DOLFINx 0.11 environment with
PETSc MUMPS and the Core volume mesher. See the [installation guide](installation.md#fenicsx-environment)
for the runtime setup.

```bash
conda activate fenicsx-env
python demos/dataset_urban_air_quality_simulation.py
```

The first run downloads terrain and building data if the shared mesh cache is
empty. Allow several minutes and several GiB for wind and transport. Close the
plot to finish.

## Scenario

The demo uses the shared 250 × 250 m Chalmers Johanneberg domain in EPSG:3006,
with bounds `(319845, 6397785, 320095, 6398035)`. The terrain-following volume
is 80 m high, uses LOD2 buildings and has a 12.5 m target mesh size. The demo
shares `output/city-mesh-cache` with the other Gothenburg volume-mesh demos.

A westerly wind of 5 m/s at 10 m reference height drives steady transport of
a passive tracer. The [point-source scenario](../examples/emissions/johanneberg_point_scenario.json)
specifies an assumed release of 1 mg/s and a 20 m kernel width. The release
position uses the mesh elevation reference. A change to upstream geometry can
invalidate the release location, in which case the solver raises an error.
Concentration is in kg/m³. The output describes an illustrative steady scenario
with prescribed wind and emissions.

## Plot and outputs

The plot shows concentration on a horizontal plane at the release elevation,
about 63.24 m in the mesh coordinate frame. Blank regions are outside the
simulated air volume. The colours are triangle means of the intersected
three-dimensional concentration field.

The demo writes these results under `output/dataset_urban_air_quality_simulation`.

- `transport.vtu` and `concentration.xdmf` with its HDF5 companion contain the 3D transport result.
- `city.vtu` contains the ground and building surfaces. Open it alongside `transport.vtu` in ParaView.
- `concentration_slice.vtu` contains the horizontal section.
- `wind/` contains the stationary velocity and pressure fields.
- `solution.dtcc` and `dispersion.dtccpkg` contain the native result. The package includes provenance.
- `diagnostics.json` and `timings.json` record numerical checks and elapsed times.

The exported fields and city surface use the same coordinates. Reruns replace
their own output files and preserve unrelated files.

## Reuse a wind solve

In a wind script, pass `wind_state_path` to `urban_wind_simulation` or to
`NavierStokesSolver.simulate`. Run the script with the desired MPI rank count,
for example `mpiexec -n 8 python wind.py`. The dataset writes one `.npz` file
containing the accepted full P2 velocity, pressure, wall potential for the
variable-viscosity models, and tagged mesh.

```python
datasets.urban_wind_simulation(
    **wind_args,
    wind_state_path="output/wind_state.npz",
)
```

Run the dispersion script with one MPI rank, for example `python dispersion.py`.
Supply the checkpoint and the same requested bounds. The checkpoint supplies
the mesh and wind parameters.

```python
from dtcc_sim.advection_diffusion import load_emissions

result = datasets.urban_air_quality_simulation(
    bounds=wind_args["bounds"],
    wind_state_path="output/wind_state.npz",
    emissions=load_emissions("traffic_emissions.geojson"),
    concentration_unit="kg/m^3",
    output_dir="output/traffic_dispersion",
)
```

Dispersion reconstructs the wind and its mixing on the checkpoint mesh and applies
the regular transport acceptance checks. The velocity XDMF export samples the
wind at mesh vertices for visualization. Export a checkpoint on a new MPI wind
run if you only have the XDMF files.

## Reopen the result

Use the native package to plot a new slice with Core and NumPy.

```python
from dtcc_core.datasets import load_model_package
from dtcc_sim.advection_diffusion import concentration_slice

result = load_model_package("output/dataset_urban_air_quality_simulation/dispersion.dtccpkg")
section = concentration_slice(result, height=63.24)
section.plot(field="concentration", projection="xy", coordinate_unit="m",
             scale_bar=True, theme="light")
```
