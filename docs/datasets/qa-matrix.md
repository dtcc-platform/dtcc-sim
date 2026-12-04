# dtcc-sim Dataset QA Matrix

This matrix tracks the simulation Dataset v2 descriptors registered by
`dtcc_sim.datasets`. It is intentionally static and offline: solver-heavy,
provider-backed, and FEniCSx-specific validation remains explicitly marked by
scope instead of being hidden in default CI.

Runtime tiers:

- `static/default`: descriptor, traffic, and plumbing tests that do
  not require FEniCSx.
- `simulation`: simulation dataset or solver validation tests.
- `fenics`: tests that require a FEniCSx/dolfinx runtime and skip with an
  explicit reason when it is absent.
- `slow`: small numerical checks that are slower than pure unit tests.
- `expensive`: manual-scale simulations skipped unless `--run-expensive` is
  passed.

| Dataset | Family | Python result | Formats | Static contract | Lightweight validation | Solver/provider status | Notes |
|---|---|---|---|---|---|---|---|
| `urban_air_quality_simulation` | urban dispersion | `dtcc_core.model.VolumeMesh` | `dtccpkg`, `dtcc`, `vtu` | contract-checked | Real same-mesh P2 wind/closure coupling, direct bounded-solver equivalence, native fields and package provenance | Offline supplied geometry and generated-provider plumbing; no live city run or observed pollution validation | Experimental serial MUMPS; Gaussian peak source; slip side/top; backflow rejected; native wind fields are previews. |
| `urban_flood_simulation` | shallow water | `dtcc_core.model.Mesh` | `dtccpkg`, `dtcc`, `vtu` | contract-checked | Native field/package round-trip, conservation, translation invariance, lake balance and repeated offline demo with a real worker | Numerical tests use the common real DOLFINx 0.11 environment; live city demo is opt-in | Experimental terrain/wetting-drying extensions; flat generated city bed; no physical flood forecast validation. |
| `urban_noise_simulation` | Helmholtz | `dtcc_core.model.VolumeMesh` | `dtccpkg`, `dtcc`, `vtu` | contract-checked | Offline registration, metadata, parameter dispatch, serialization routing, and convergence handling with a mocked workflow | Underlying solver compared against two saved h=5 city cases; no new numerical runs for dataset registration | Requires explicit h and case folder; complex PETSc, one MPI rank, P1 export. |
| `urban_heat_simulation` | urban heat | `dtcc_core.model.VolumeMesh` | `xdmf`, `dtcc` | contract-checked | implemented: descriptor context, boundary parameter plumbing, field attachment, native field round-trip, XDMF serialization, and tiny bounded Dirichlet box validation | implemented tiny FEniCSx validation; broader city-scale validation planned as expensive/manual | Full physical validation needs calibrated boundary data and representative urban meshes. |
| `urban_wind_simulation` | urban wind | `dtcc_core.model.VolumeMesh` | `dtcc` | contract-checked | implemented: descriptor context, wind direction/profile math, field contract checks, diagnostics, and stationary reference, gauge, convergence and failure tests | implemented tiny FEniCSx validation; mixing-length default compared with [AIJ wind-tunnel cases A and B](../../benchmarks/aij/README.md) for isolated buildings (speed hit rates 0.76 and 0.53, slab wake too windy); city-scale CFD validation planned as expensive/manual | Default tests avoid large city meshes; pressure is kinematic p/rho in m^2/s^2. |
| `air_quality_field` | air-quality field | `dtcc_core.model.VolumeMesh` | `xdmf`, `dtcc` | contract-checked | implemented: descriptor context, provider observation validation, unit propagation, scalar field checks, native field round-trip, tiny synthetic reconstruction, diagnostics, and XDMF serialization contract | implemented tiny FEniCSx reconstruction validation; live provider drift planned outside default CI | Derived field is not a measured station product; SMHI/provider drift should be tested with explicit live gates. |
| `traffic_simulation` | traffic | `dtcc_core.model.RoadNetwork` | `dtcc` | contract-checked | implemented: descriptor context, deterministic static assignment on synthetic roads/zones, flow/capacity/travel-time checks, one-way behavior, required DeSO statistics, diagnostics, and protobuf serialization | broader live-data review and calibration planned | Synthetic OD demand is not calibrated traffic; outputs inherit roads/DeSO source and attribute limitations. |
