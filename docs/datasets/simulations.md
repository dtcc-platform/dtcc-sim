# Simulation datasets

Importing `dtcc_sim.datasets` registers simulation datasets with
`dtcc_core.datasets`:

```python
import dtcc_core.datasets as datasets
import dtcc_sim.datasets

print(datasets.traffic_simulation.describe())
```

Call a dataset with `bounds=[xmin, ymin, xmax, ymax]` to run it.
`urban_noise_simulation` additionally requires explicit `h`, `output_dir`, and either
`mesh_path` for an existing XDMF mesh or generation settings. Generated meshes
use a sibling `<output_dir>-mesh-cache` by default; `mesh_cache_dir` overrides it.
Dataset execution fetches upstream geospatial data. Heat, wind, air-quality
reconstruction and shallow water also require the
[real-number FEniCSx environment](../installation.md#fenicsx-environment).

| Dataset | Python result | Formats | Output |
| --- | --- | --- | --- |
| `urban_flood_simulation` | `dtcc_core.model.Mesh` | `dtccpkg`, `dtcc`, `vtu` | Experimental transient water depth and velocity; see [workflow](../shallow-water.md). |
| `urban_noise_simulation` | `dtcc_core.model.VolumeMesh` | `dtccpkg`, `dtcc`, `vtu` | Complex Helmholtz field: real, imaginary, and amplitude; see [workflow](../helmholtz.md#registered-dtcc-dataset). |
| `urban_heat_simulation` | `dtcc_core.model.VolumeMesh` | `xdmf`, `dtcc` | Temperature field from a steady-state heat equation. |
| `air_quality_field` | `dtcc_core.model.VolumeMesh` | `xdmf`, `dtcc` | Scalar concentration field reconstructed from station observations. |
| `urban_wind_simulation` | `dtcc_core.model.VolumeMesh` | `dtcc` | Velocity, pressure and speed fields from CFD. |
| `traffic_simulation` | `dtcc_core.model.RoadNetwork` | `dtcc` | Static user-equilibrium assignment with synthetic DeSO demand. |

`urban_flood_simulation` requires `output_dir` and a real-PETSc FEniCSx worker.
It accepts a native 2D triangular `mesh_path` or generates a flat city mesh.
Its terrain and wetting/drying extensions remain experimental; see the
[shallow-water limitations](../shallow-water.md).

Omitting `format` returns a Python model object. Supplying a supported `format`
returns serialized bytes. `describe()` exposes the argument schema,
`data_category`, `result_kind`, `python_return_type`, `supported_formats` and
`timeout_hint`.

## Exporting results

Use `format="dtcc"` for a single native artifact. Save the returned bytes to a
`.dtcc` file and load it with `dtcc_core.io.load_model(path)`. Core's public
`dtcc.proto` schema (`DTCC.ModelFile`) defines this format.

For Helmholtz and shallow water, use `format="dtccpkg"` to keep completed-run
provenance and diagnostics together with the mesh. Reopen it with
`dtcc_core.datasets.load_model_package(path)`. Standalone `.dtcc` files retain
fields but not dataset context.

Shallow-water native DTCC files and dataset packages contain face-valued cell
means with `association="face"`. VTU exports also contain the DG1 values of each
triangle as vertex fields with `association="vertex"`, on unshared vertices that
preserve discontinuities.

Vertex-valued fields use `association="vertex"`. Native heat and air-quality
exports preserve mesh vertices and nodal scalar samples, rather than the full
FEniCS function space. Legacy `.pb` model files are unsupported.

## Air-quality station elevations

Station metadata `elevation_source` distinguishes supplied elevations from
missing ones. Missing elevations are placed at the volume mesh's local ground
elevation plus `station_height_above_ground` (default 2 m), an estimated
instrument height. Supplied elevations, including zero, are preserved.
`z_offset` adds a further offset after elevation resolution.

A station with a finite observation outside the domain causes an error that
identifies the station and its resolved coordinates.

For validation scope, see the [dataset QA matrix](qa-matrix.md). Example scripts
are in [demos/](../../demos/).

## Computed-wind dispersion

The experimental [urban_air_quality_simulation](../urban-dispersion.md) dataset
uses the accepted wind and mixing expression directly in bounded conservative
transport. It accepts a tagged native mesh or shared city-mesh generation and
accepts either Gaussian source settings or a point and road emission inventory.
The [Johanneberg demo](../dispersion-demo.md) uses the shared city mesh and an
assumed point release. Native fields and completed provenance are saved in
`dispersion.dtccpkg`. The `air_quality_field` dataset reconstructs concentrations
from station observations.
