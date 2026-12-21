# Demo guidelines

Demos teach the public Python API. Each has one clear purpose that does not
repeat another demo; prefer improving an existing example over adding one.

- Run from the repository root with `python demos/<name>.py` in the documented
  environment, without arguments or an execution switch.
- Use a short docstring, editable settings near the top, and linear top-level
  statements. No `main()`, entry-point guard, helper framework or mode loops.
- Aim for at most 40 lines. Show public API calls directly; reusable setup,
  processing and plotting algorithms belong in the library.
- Name dataset examples `dataset_<name>.py`: request a model, call `.info()`,
  then plot or view the relevant result. Direct builder or solver examples
  should teach a distinct workflow. Use domain names for datasets.
- Run urban simulation demos on actual city data in the shared domain. Reuse
  cached city inputs when available. Put synthetic verification cases for urban
  workflows in tests or verification tools. State environments, data requirements,
  units and limitations in the [demo catalog](../demos/README.md). Missing
  required dependencies or data must fail clearly.
- Use Core’s `object.plot(...)` as the main plotting entrypoint and show a useful
  visualization without a flag. Save only useful artifacts under
  `output/`; directory creation belongs in the library. Solvers handle
  directory creation internally. Repeated runs replace their own outputs in the
  specified directory and preserve unrelated files.
- Keep CLIs, deployment, detached launchers, benchmarks and reproduction tooling
  outside `demos/`. Numerical acceptance and export round-trip checks belong in
  tests. Keep headless setup, mocking and temporary output redirection there too.

Verify a new or revised demo's purpose, argument-free execution, visualization
and repeated-run behavior in its required environment. Use real numerical or
geometric execution for the claims it demonstrates.

## Sim specifics

Follow the common [demo contract](../DESIGN.md#demo-contract) for geographic
domains, ParaView output, city context and visible solver progress.

Import the Core and solver APIs needed for the example. Linear Helmholtz demos
use `workers=1`: the parallel backend uses multiprocessing `spawn`, which
re-executes top-level scripts. Teach parallel execution through the launcher.
Helmholtz amplitude is not sound-pressure level or dB.

Use the 250 × 250 m Chalmers Johanneberg domain with bounds
`(319845, 6397785, 320095, 6398035)` in EPSG:3006. City volume examples share
the LOD2 geometry and mesh cache described in the [demo catalog](../demos/README.md).
The Stockholm sensor example uses bounds and resolution chosen for station
coverage. Standalone equation examples may use analytical reference domains.
Keep shared city settings consistent across heat, wind, dispersion,
reconstruction and noise examples.
