"""Public air-quality contracts and review regressions."""

from types import SimpleNamespace
import pytest
from dtcc_sim.coordinates import input_crs


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263"])
def test_shared_crs_rejects_nonmetric_systems(crs):
    native = SimpleNamespace(transform=SimpleNamespace(srs=crs))
    with pytest.raises(ValueError, match="projected.*metre"):
        input_crs(native)


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263"])
def test_gaussian_mesh_crs_is_rejected_before_wind(tmp_path, monkeypatch, crs):
    pytest.importorskip("dolfinx")
    from test_dispersion_dataset import box, arguments
    from dtcc_core import datasets
    from dtcc_sim.navierstokes import NavierStokesSolver

    mesh = box()
    mesh.transform.srs = crs
    path = tmp_path/"input.dtcc"
    mesh.save(path)
    kw = arguments(tmp_path/"run")
    kw["mesh_path"] = path
    def no_wind(*args, **kwargs):
        pytest.fail("A nonmetric mesh reached the wind solve")
    monkeypatch.setattr(NavierStokesSolver, "simulate", no_wind)
    with pytest.raises(ValueError, match="projected.*metre"):
        datasets.urban_air_quality_simulation(**kw)


def test_public_schema_is_usable_without_worker_paths():
    import json
    from dtcc_core import datasets
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
    from test_dispersion_dataset import arguments
    from test_emissions import inventory

    kw = arguments(None)
    kw.pop("output_dir")
    args = UrbanAirQualitySimulationArgs(**kw)
    assert args.output_dir is None and args.outlet_policy == "open"
    assert UrbanAirQualitySimulationArgs(**kw, outlet_policy="outflow").outlet_policy == "outflow"
    schema = UrbanAirQualitySimulationArgs.model_json_schema()
    assert "output_dir" not in schema.get("required", [])
    assert "emissions_path" not in schema["properties"]
    assert '"format": "path"' not in json.dumps(schema["properties"]["emissions"])
    for key in ("source_center", "source_sigma", "source_strength"):
        kw.pop(key)
    payload = json.loads(json.dumps({**kw, "emissions": inventory()}))
    datasets.urban_air_quality_simulation.validate(payload)
    assert datasets.urban_air_quality_simulation.title == "Urban Air Quality Simulation (Passive Dispersion)"
    assert "urban_air_quality_simulation" in datasets.list()
    assert "urban_dispersion_simulation" not in datasets.list()


def test_partial_wind_settings_preserve_air_quality_defaults():
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
    from dtcc_sim.navierstokes import NavierStokesParameters
    from test_dispersion_dataset import arguments

    request = arguments(None)
    request.pop("wind_parameters")
    defaults = UrbanAirQualitySimulationArgs(**request).wind_parameters
    wind = UrbanAirQualitySimulationArgs(
        **request, wind_parameters={"wind_speed": 3.0}
    ).wind_parameters

    assert wind.wind_speed == 3.0
    assert wind.model_dump(exclude={"wind_speed"}) == defaults.model_dump(exclude={"wind_speed"})
    schema = UrbanAirQualitySimulationArgs.model_json_schema()
    wind_schema_name = schema["properties"]["wind_parameters"]["$ref"].rsplit("/", 1)[-1]
    fields = schema["$defs"][wind_schema_name]["properties"]
    for name in ("turbulence_model", "inlet_profile", "wall_model", "side_top_boundary"):
        assert fields[name]["default"] == getattr(defaults, name)

    settings = NavierStokesParameters(wind_speed=3.0, side_top_boundary="slip")
    explicit = UrbanAirQualitySimulationArgs(**request, wind_parameters=settings).wind_parameters
    assert explicit.model_dump() == settings.model_dump()


@pytest.mark.fenics
@pytest.mark.simulation
def test_unresolved_positive_gaussian_is_rejected_before_wind(tmp_path, monkeypatch):
    pytest.importorskip("dolfinx")
    from dtcc_core import datasets
    from dtcc_sim.navierstokes import NavierStokesSolver
    from test_dispersion_dataset import arguments, box

    path = tmp_path / "input.dtcc"
    box().save(path)
    request = arguments(None)
    request.update(mesh_path=path, source_sigma=1.e-4, source_strength=1.e5)

    def no_wind(*args, **kwargs):
        pytest.fail("An unresolved Gaussian reached the wind solve")

    monkeypatch.setattr(NavierStokesSolver, "simulate", no_wind)
    with pytest.raises(ValueError, match="Gaussian source is unresolved"):
        datasets.urban_air_quality_simulation(**request)


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.parametrize("source_mode", ["gaussian", "zero_gaussian", "inline"])
def test_temporary_outputs_are_cleaned_and_result_remains_exportable(tmp_path, monkeypatch, source_mode):
    from pathlib import Path
    import tempfile
    from dtcc_core import datasets
    from dtcc_core.datasets import load_model_package
    from test_dispersion_dataset import box, arguments, ORIGIN
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs

    source = tmp_path/"mesh.dtcc"
    box().save(source)
    kw = arguments(None)
    kw.pop("output_dir")
    kw["mesh_path"] = source
    if source_mode == "inline":
        from test_emissions import inventory
        for key in ("source_center", "source_sigma", "source_strength"):
            kw.pop(key)
        data = inventory()
        data["features"] = data["features"][:1]
        data["features"][0]["geometry"]["coordinates"] = (ORIGIN+[.6, .5, .5]).tolist()
        kw["emissions"] = data
    elif source_mode == "zero_gaussian":
        kw.update(source_sigma=1.e-4, source_strength=0.)
    created = []
    actual = tempfile.TemporaryDirectory
    def track(*args, **kwargs):
        directory = actual(*args, **kwargs)
        if kwargs.get("prefix") == "dtcc-air-quality-":
            created.append(Path(directory.name))
        return directory
    monkeypatch.setattr(tempfile, "TemporaryDirectory", track)
    args = UrbanAirQualitySimulationArgs(**kw)
    result = datasets.urban_air_quality_simulation(**kw)
    assert created and all(not p.exists() for p in created)
    assert args.output_dir is None
    assert result.simulation_diagnostics["passed"]
    if source_mode == "zero_gaussian":
        assert result.simulation_diagnostics["source_total"] == 0.
    assert result.dataset_context.request.parameters.get("output_dir") is None
    result.export(tmp_path/"after-cleanup.dtccpkg", canonical=True)
    reopened = load_model_package(tmp_path/"after-cleanup.dtccpkg")
    assert len(reopened.vertices) == len(result.vertices)
    assert any(step.get("backend") == "bounded_cg1_bdm1"
               for step in reopened.dataset_context.provenance.processing_steps
               if isinstance(step, dict))


def test_johanneberg_demo_uses_common_domain_and_valid_public_parameters():
    import ast
    from pathlib import Path
    from dtcc_sim.advection_diffusion import load_emissions
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs

    root = Path(__file__).resolve().parents[1]
    tree = ast.parse((root/"demos/dataset_urban_air_quality_simulation.py").read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"center_x", "center_y", "L"}:
                values[name] = ast.literal_eval(node.value)
            elif name == "bounds":
                values[name] = eval(compile(ast.Expression(node.value), "", "eval"),
                                    {"__builtins__": {}}, values)
    assert values == dict(center_x=319970., center_y=6397910., L=250.,
                          bounds=(319845., 6397785., 320095., 6398035.))
    call, = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr == "urban_air_quality_simulation"]
    arguments = {item.arg: item.value for item in call.keywords}
    assert isinstance(arguments["bounds"], ast.Name) and arguments["bounds"].id == "bounds"
    kwargs = {name: ast.literal_eval(value) for name, value in arguments.items()
              if name not in {"bounds", "emissions", "output_dir"}}
    args = UrbanAirQualitySimulationArgs(
        bounds=values["bounds"],
        emissions=load_emissions(root/"examples/emissions/johanneberg_point_scenario.json"),
        **kwargs)
    assert args.mesh_path is None
    assert args.mesh_crs == "EPSG:3006"
    wind = args.wind_parameters
    assert (wind.mesh_lod, wind.mesh_domain_height, wind.mesh_max_mesh_size,
            wind.mesh_min_building_detail) == ("lod2", 80., 12.5, .5)
    assert str(wind.mesh_cache_dir) == "output/city-mesh-cache"


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.parametrize("stage", ["wind", "package"])
def test_temporary_outputs_are_cleaned_when_build_fails(tmp_path, monkeypatch, stage):
    pytest.importorskip("dolfinx")
    from pathlib import Path
    import tempfile
    from test_dispersion_dataset import arguments, box
    from dtcc_core import datasets
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
    from dtcc_sim.navierstokes import NavierStokesSolver
    import dtcc_core.datasets.package as package_io

    source = tmp_path/"mesh.dtcc"
    box().save(source)
    kw = arguments(None)
    kw.pop("output_dir")
    kw["mesh_path"] = source
    created = []
    actual = tempfile.TemporaryDirectory
    def track(*args, **kwargs):
        directory = actual(*args, **kwargs)
        if kwargs.get("prefix") == "dtcc-air-quality-":
            created.append(Path(directory.name))
        return directory
    def failure(*args, **kwargs):
        raise RuntimeError("deliberate build failure")
    monkeypatch.setattr(tempfile, "TemporaryDirectory", track)
    if stage == "wind":
        monkeypatch.setattr(NavierStokesSolver, "simulate", failure)
    else:
        monkeypatch.setattr(package_io, "export_model_package", failure)
    args = UrbanAirQualitySimulationArgs(**kw)
    with pytest.raises(RuntimeError, match="deliberate build failure"):
        datasets.urban_air_quality_simulation.build(args)
    assert created and all(not path.exists() for path in created)
    assert args._run_metadata is None
    assert source.is_file()


@pytest.mark.parametrize("problem", ["coordinate_object", "coordinate_overflow", "rate_overflow"])
def test_malformed_emissions_report_validation_errors(problem):
    from pydantic import ValidationError
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
    from test_emissions import inventory
    from test_dispersion_dataset import arguments

    data = inventory()
    feature = data["features"][0]
    if problem == "coordinate_object":
        feature["geometry"]["coordinates"] = {}
    elif problem == "coordinate_overflow":
        feature["geometry"]["coordinates"] = [10**400, 0, 0]
    else:
        feature["properties"]["rate"] = 10**400
    kw = arguments(None)
    for name in ("source_center", "source_sigma", "source_strength"):
        kw.pop(name)
    with pytest.raises(ValidationError, match="coordinates|finite"):
        UrbanAirQualitySimulationArgs(**kw, emissions=data)
