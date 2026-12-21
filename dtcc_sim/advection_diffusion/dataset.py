"""Experimental steady dispersion with fresh or saved wind."""

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Literal
import math
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator
from dtcc_core.common import get_python_logger
from dtcc_core.datasets import DatasetBaseArgs, DatasetDescriptor
from .._version import __version__
from ..navierstokes.parameters import NavierStokesParameters
from ..output import _output_directory
from ..timing import phase, timed_run
from .parameters import BoundedAdvectionDiffusionParameters


_logger = get_python_logger("dtcc-sim")


class _AirQualityWindParameters(NavierStokesParameters):
    turbulence_model: Literal["constant", "abl", "mixing_length"] = "mixing_length"
    inlet_profile: Literal["uniform", "power_law", "log_law"] = "log_law"
    wall_model: Literal["noslip", "friction", "log_law"] = "log_law"
    side_top_boundary: Literal["open", "slip"] = "slip"


class UrbanAirQualitySimulationArgs(DatasetBaseArgs):
    """Gaussian or SI point/road emissions, accepted wind and bounded transport."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    output_dir: Path | None = None
    mesh_path: Path | None = Field(None, description="Supplied native .dtcc VolumeMesh for a new wind solve")
    wind_state_path: Path | None = Field(None, description="Accepted .npz checkpoint containing the wind and its mesh")
    mesh_crs: str | None = None
    emissions: dict | None = Field(None, description="Inline SI point/road GeoJSON FeatureCollection; use load_emissions(path) for local files")
    source_center: tuple[float, float, float] | None = Field(None, description="Gaussian centre in input coordinates [m], inside fluid")
    source_sigma: float | None = Field(None, gt=0, allow_inf_nan=False, description="Gaussian width [m] in exp(-r^2/sigma^2)")
    source_strength: float | None = Field(None, ge=0, allow_inf_nan=False, description="Peak volumetric source [concentration/s], not total emission rate")
    outlet_policy: Literal["outflow", "open"] = "open"
    background_concentration: float = Field(0., ge=0, allow_inf_nan=False)
    concentration_unit: str = Field("1", min_length=1, pattern=r"\S")
    turbulent_schmidt: float = Field(.7, gt=0, allow_inf_nan=False)
    wind_parameters: _AirQualityWindParameters = Field(default_factory=_AirQualityWindParameters)
    parameters: BoundedAdvectionDiffusionParameters = Field(default_factory=BoundedAdvectionDiffusionParameters)
    format: Literal["dtccpkg", "dtcc", "vtu"] | None = None
    _run_metadata: dict | None = PrivateAttr(default=None)

    @field_validator("output_dir", mode="before")
    @classmethod
    def output_directory(cls, value):
        return _output_directory(value)

    @field_validator("wind_parameters", mode="before")
    @classmethod
    def wind_settings(cls, value):
        if isinstance(value, NavierStokesParameters) and not isinstance(value, _AirQualityWindParameters):
            return value.model_dump()
        return value

    @model_validator(mode="after")
    def scenario(self):
        if len(self.bounds) != 4 or not all(math.isfinite(v) for v in self.bounds):
            raise ValueError("Bounds must contain four finite input coordinates")
        gaussian = (self.source_center, self.source_sigma, self.source_strength)
        if self.emissions is None and any(v is None for v in gaussian):
            raise ValueError("Supply all Gaussian source settings or emissions")
        if self.emissions is not None and any(v is not None for v in gaussian):
            raise ValueError("Choose Gaussian source settings or emissions, not both")
        if self.emissions is not None and self.concentration_unit != "kg/m^3":
            raise ValueError("SI emissions require concentration_unit='kg/m^3'")
        if self.source_center is not None and not all(math.isfinite(v) for v in self.source_center):
            raise ValueError("source_center must contain finite input coordinates")
        if self.mesh_path is not None and self.mesh_path.suffix.lower() != ".dtcc":
            raise ValueError("mesh_path must be a native .dtcc VolumeMesh")
        if self.wind_state_path is not None:
            if self.wind_state_path.suffix.lower() != ".npz":
                raise ValueError("wind_state_path must name a .npz wind checkpoint")
            if self.mesh_path is not None or self.wind_parameters != _AirQualityWindParameters():
                raise ValueError("wind_state_path supplies the mesh and wind parameters")
        if (self.mesh_path is not None and self.output_dir is not None
                and self.mesh_path.resolve() == (self.output_dir/"solution.dtcc").resolve()):
            raise ValueError("mesh_path must not be the workflow's solution.dtcc output")
        if self.mesh_path is None and self.wind_state_path is None and self.mesh_crs not in (None, "EPSG:3006"):
            raise ValueError("Generated city meshes use EPSG:3006")
        if self.emissions is not None:
            from .emissions import EmissionInventory
            EmissionInventory(self.emissions, crs=self.emissions.get("coordinate_crs"))
        wind = self.wind_parameters
        if wind.side_top_boundary != "slip" or wind.closed_cavity or wind.use_weather or wind.mesh_refinement_levels:
            raise ValueError("Dispersion requires slip side/top, open inlet/outlet, explicit wind forcing and no wind mesh refinement")
        if wind.wind_speed <= 0:
            raise ValueError("Dispersion requires positive wind_speed")
        if self.parameters.lower_bound is not None and self.background_concentration < self.parameters.lower_bound:
            raise ValueError("Background concentration is below lower_bound")
        if self.parameters.upper_bound is not None and self.background_concentration > self.parameters.upper_bound:
            raise ValueError("Background concentration is above upper_bound")
        return self


class UrbanAirQualitySimulationDataset(DatasetDescriptor):
    """Concentration scenarios with accepted wind and conservative bounded flux."""

    name = "urban_air_quality_simulation"
    title = "Urban Air Quality Simulation (Passive Dispersion)"
    description = "Steady point/road or Gaussian-source transport using accepted Navier–Stokes wind and a conservative bounded CG1/BDM1 solver on the identical tetrahedral mesh."
    ArgsModel = UrbanAirQualitySimulationArgs
    data_category = "simulation"
    result_kind = "mesh"
    python_return_type = "dtcc_core.model.VolumeMesh"
    timeout_hint = 3600
    generated_by = {"package": "dtcc-sim", "version": __version__}
    provider = [{"name": "DTCC Sim", "role": "processor"}]
    source = [{"name": "Supplied native mesh or shared Core city volume mesh", "role": "computational_domain"},
              {"name": "https://arxiv.org/abs/1506.06099v2", "role": "numerical_reference",
               "formulation": "weighted primitive Type-2 CG1/BDM1 adaptation; not stabilized section 4.3"}]
    license = "MIT simulation code; generated city geometry retains upstream source/license requirements."
    default_crs = "EPSG:3006"
    data_types = ["volume_mesh", "concentration", "conservative_scalar_flux", "wind_preview"]
    presentation_headline = "Urban Air Quality Simulation (Passive Dispersion)"
    presentation_summary = "Bounded concentration and conservative cell flux driven by a fresh or precomputed wind solve."
    presentation_limitations = [
        "Steady passive scalar; no chemistry, deposition, buoyancy or measured pollution calibration.",
        "Serial real DOLFINx 0.11 with MUMPS; city accuracy and cost require scenario-specific checks.",
        "Gaussian inputs use peak rates; SI point/road inputs conserve their declared emission mass in fluid.",
        "Wind vertex fields are previews; the numerical solve uses full P2 velocity and accepted closure.",
        "Slip side/top and closed solid flux; open outlets use incoming background by default; explicit strict outflow rejects backflow.",
        "Mesh sensitivity and wind-model errors can dominate accuracy; conservation and bounds do not establish physical validity.",
    ]
    presentation_warnings = ["Experimental scenario output, not a pollution forecast or regulatory assessment."]
    view_hints = {"preferred_geometry": "volume_mesh", "default_color_attribute": "concentration",
                  "fields": [{"name": "concentration", "dim": 1}, {"name": "scalar_flux", "dim": 3}]}

    def create_context(self, args):
        context = super().create_context(args)
        if args._run_metadata is not None:
            frame = args._run_metadata["coordinate_frame"]
            context.metadata.crs = [frame["input_crs"]] if frame["input_crs"] else []
            context.provenance.processing_steps.append(deepcopy(args._run_metadata))
        return context

    @timed_run
    def build(self, args):
        from contextlib import nullcontext
        from tempfile import TemporaryDirectory
        from ._computed_wind import validate_runtime

        args._run_metadata = None
        validate_runtime()
        directory = (TemporaryDirectory(prefix="dtcc-air-quality-")
                     if args.output_dir is None else nullcontext(args.output_dir))
        with directory as working_directory:
            output_dir = Path(working_directory)
            completion = [output_dir/name
                          for name in ("dispersion.dtccpkg", "solution.dtcc", "diagnostics.json")]
            for path in completion:
                path.unlink(missing_ok=True)
            try:
                return self._build(args, output_dir)
            except BaseException as exc:
                args._run_metadata = None
                for path in completion:
                    try:
                        path.unlink(missing_ok=True)
                    except OSError as cleanup_error:
                        exc.add_note(f"Could not remove incomplete output {path}: {cleanup_error}")
                raise

    def _build(self, args, output_dir):
        """Prepare, solve and export one supported dispersion request."""
        import numpy as np
        from dtcc_core.io import load_volume_mesh
        from ..coordinates import input_crs
        from ..meshing import prepare_city_mesh
        from ..output import _export_city_surface
        from ._computed_wind import solve

        wind_state = None
        requested_bounds = None
        with phase("mesh_preparation"):
            if args.wind_state_path is not None:
                from .._flow.checkpoint import load_wind_state

                path = args.wind_state_path.expanduser().resolve()
                with phase("wind_checkpoint_load"):
                    wind_state = load_wind_state(path)
                mesh = wind_state.mesh
                _logger.info(f"Using accepted wind checkpoint on {mesh.num_cells:,} cells")
                crs = input_crs(mesh, declared=args.mesh_crs)
                requested_bounds = wind_state.metadata["requested_bounds"]
                mesh_source = {"wind_state_path": str(path), "sha256": wind_state.sha256}
            elif args.mesh_path is None:
                mesh, mesh_source = prepare_city_mesh(args.bounds, args.wind_parameters)
                crs = "EPSG:3006"
            else:
                path = args.mesh_path.resolve()
                mesh = load_volume_mesh(path)
                crs = args.mesh_crs
                mesh_source = {"mesh_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            p = np.asarray(mesh.vertices)
            if p.ndim != 2 or p.shape[1] != 3 or not len(p):
                raise ValueError("Dispersion requires a nonempty native VolumeMesh")
            actual = np.r_[p[:, :2].min(axis=0), p[:, :2].max(axis=0)]
            matches_request = requested_bounds is not None and np.allclose(requested_bounds, args.bounds, atol=1e-8, rtol=0)
            if not matches_request and not np.allclose(actual, args.bounds, atol=1e-8, rtol=0):
                raise ValueError("Requested bounds must match the supplied/generated mesh horizontal extent")
        gaussian_width = None
        if args.emissions is not None:
            from .emissions import EmissionInventory
            source = EmissionInventory(args.emissions, crs=input_crs(mesh, declared=crs))
            _logger.info(f"Normalizing {len(source.feature_ids):,} emission features on {mesh.num_cells:,} cells")
            with phase("emission_normalization"):
                degree = args.parameters.source_quadrature_degree or args.parameters.quadrature_degree
                source.normalize_on_mesh(mesh, degree=max(18, degree+8))
            source_points = source.checkpoints
            source_metadata = source.report
        else:
            center = np.asarray(args.source_center)[:, None]
            if args.source_strength > 0.:
                gaussian_width = args.source_sigma

            def source(points):
                if gaussian_width is None:
                    return 0.
                with np.errstate(over="ignore"):
                    radial = (points - center) / gaussian_width
                    return args.source_strength * np.exp(-np.sum(radial**2, axis=0))

            source_points = args.source_center
            source_metadata = {
                "type": "Gaussian", "center": list(args.source_center), "sigma_m": args.source_sigma,
                "peak_strength": args.source_strength, "normalization": "none; truncated by fluid domain",
                "unit": f"({args.concentration_unit})/s",
            }
        result, solver, wind = solve(mesh, source=source, source_center=source_points,
            wind_parameters=args.wind_parameters, parameters=args.parameters,
            turbulent_schmidt=args.turbulent_schmidt, background_concentration=args.background_concentration,
            concentration_unit=args.concentration_unit, mesh_crs=crs, output_dir=output_dir,
            outlet_policy=args.outlet_policy, gaussian_width=gaussian_width, wind_state=wind_state)
        if gaussian_width is not None and solver.diagnostics["source_total"] <= 0.:
            raise ValueError("Gaussian source has no representable integrated mass; check the peak rate and width")
        from . import _computed_wind
        import sys
        from .._flow import solver as flow_backend
        diagnostics = solver.diagnostics
        wind_parameters = args.wind_parameters if wind_state is None else wind_state.params
        diagnostics["workflow"] = {
            "mesh_source": mesh_source, "wind": deepcopy(wind.diagnostics),
            "wind_parameters": wind_parameters.model_dump(mode="json"),
            "source": source_metadata,
            "parameters": asdict(args.parameters),
            "source_sha256": {Path(module.__file__).name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                              for module in (_computed_wind, flow_backend, sys.modules[__name__])},
        }
        if wind_state is not None:
            diagnostics["workflow"]["wind_source"] = {
                "kind": "checkpoint", "wind_mpi_ranks": wind_state.metadata.get("mpi_ranks"), **mesh_source,
            }
        if args.emissions is not None:
            declared = source_metadata["full_space_emission_kg_s"]
            diagnostics["workflow"]["source"]["fluid_emission_kg_s"] = diagnostics["source_total"]
            diagnostics["workflow"]["source"]["fluid_fraction"] = diagnostics["source_total"]/declared if declared else None
        diagnostics = json.loads(json.dumps(diagnostics, allow_nan=False))
        solver.diagnostics = diagnostics
        args._run_metadata = {"name": "Completed experimental dispersion run", "backend": "bounded_cg1_bdm1",
                              **deepcopy(diagnostics)}
        result.simulation_diagnostics = diagnostics
        result.dataset_context = self.create_context(args)
        with phase("export"):
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir/"diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
            (output_dir/"wind/diagnostics.json").write_text(json.dumps(diagnostics["workflow"]["wind"], indent=2)+"\n")
            result.save(output_dir/"solution.dtcc")
            _export_city_surface(output_dir/"transport.vtu", native_mesh=mesh,
                                 frame=diagnostics["coordinate_frame"])
            from dtcc_core.datasets.package import export_model_package
            package = output_dir/"dispersion.dtccpkg"
            export_model_package(result, package, canonical=True)
            if args.format == "dtccpkg":
                return package.read_bytes()
            if args.format:
                return self.export_to_bytes(result, args.format)
        return result
