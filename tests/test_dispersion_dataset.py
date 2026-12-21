"""Registered dispersion requests and real same-mesh wind/transport packages."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from pydantic import ValidationError
from dtcc_core import datasets
import dtcc_sim
from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
from dtcc_sim.advection_diffusion import load_emissions

ORIGIN = np.array([319845., 6397785., 12.])


def arguments(output):
    return dict(bounds=[*ORIGIN[:2], ORIGIN[0]+2, ORIGIN[1]+1],
                output_dir=output, source_center=tuple(ORIGIN+[.6,.5,.5]),
                source_sigma=.3, source_strength=1., concentration_unit="kg/m^3",
                wind_parameters=dict(nu=.5,turbulence_model="mixing_length",inlet_profile="log_law",
                    wall_model="log_law",wall_function_height=.1,z0=.05,wind_speed=1.,u_ref_height=1.,
                    side_top_boundary="slip",grad_div_gamma=1.,backflow_beta=2.,
                    petsc_options={"ksp_type":"preonly","pc_type":"lu","pc_factor_mat_solver_type":"mumps"}))


def real():
    pytest.importorskip("dolfinx")
    from petsc4py import PETSc
    from mpi4py import MPI
    if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype("float64"):
        pytest.skip("Serial real bounded transport")


def box():
    real()
    from dtcc_core.model import VolumeMesh
    from dolfinx import mesh as dm
    from mpi4py import MPI
    d=dm.create_box(MPI.COMM_WORLD, [[0.,0.,0.],[2.,1.,1.]], [8,4,4])
    d.topology.create_connectivity(2,3)
    exterior=dm.exterior_facet_indices(d.topology)
    centers=dm.compute_midpoints(d,2,exterior)
    faces=dm.entities_to_geometry(d,2,exterior)
    values=np.zeros(len(faces),dtype=np.int32)
    for axis,coord,tag in ((0,0,-3),(0,2,-4),(1,0,-5),(1,1,-6),(2,0,-1),(2,1,-2)):
        values[np.isclose(centers[:,axis],coord)]=tag
    native=VolumeMesh(vertices=d.geometry.x.copy()+ORIGIN,
                      cells=np.asarray(d.geometry.dofmaps[0]).copy(),
                      boundary_faces=faces.copy(),boundary_markers=values)
    native.transform.srs="EPSG:3006"
    return native


def test_descriptor_discovery_and_context(tmp_path):
    desc=datasets.urban_air_quality_simulation.describe()
    assert desc["python_return_type"]=="dtcc_core.model.VolumeMesh"
    assert set(desc["supported_formats"])=={"dtccpkg","dtcc","vtu"}
    args=UrbanAirQualitySimulationArgs(**arguments(tmp_path))
    ctx=datasets.urban_air_quality_simulation.create_context(args)
    assert ctx.request.dataset_name=="urban_air_quality_simulation"
    assert ctx.metadata.data_category=="simulation"
    assert any("not a pollution forecast" in s for s in ctx.presentation.warnings)
    assert args._run_metadata is None


@pytest.mark.parametrize("change",[
    {"source_sigma":0}, {"source_center":(np.nan,0.,0.)}, {"source_strength":-1.},
    {"mesh_path":"input.xdmf"}, {"concentration_unit":" "},
    {"mesh_crs":"EPSG:4326"}, {"wind_parameters":{"side_top_boundary":"open"}},
    {"wind_parameters":{"side_top_boundary":"slip","closed_cavity":True}},
    {"wind_parameters":{"side_top_boundary":"slip","use_weather":True}},
    {"wind_parameters":{"side_top_boundary":"slip","mesh_refinement_levels":1}},
    {"parameters":{"upper_bound":.1},"background_concentration":1.},
    {"turbulent_schmidt":0.}, {"unexpected":True},
])
def test_invalid_scenarios_are_rejected(tmp_path,change):
    kw=arguments(tmp_path); kw.update(change)
    with pytest.raises(ValidationError):
        UrbanAirQualitySimulationArgs(**kw)


@pytest.mark.fenics
@pytest.mark.simulation
def test_full_order_coupling_matches_direct_solver_without_changing_wind(tmp_path):
    real()
    from dolfinx import fem
    import ufl
    from dtcc_sim.advection_diffusion._computed_wind import solve
    from dtcc_sim.advection_diffusion._bounded_kernel import rule,samples
    from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,TransportBoundary
    from dtcc_sim.coordinates import local_mesh_coordinates
    mesh=box(); original=deepcopy(mesh)
    args=UrbanAirQualitySimulationArgs(**arguments(tmp_path))
    def source(p):
        return np.exp(-np.sum((p-(ORIGIN+[.6,.5,.5])[:,None])**2,axis=0)/.3**2)
    result,s,w=solve(mesh,source=source,source_center=args.source_center,
        wind_parameters=args.wind_parameters,parameters=args.parameters,turbulent_schmidt=.7,
        background_concentration=0.,concentration_unit="kg/m^3")
    velocity=s._velocity.expression
    before=velocity.x.array.copy()
    expected_c=s.solution.x.array.copy(); expected_q=s.flux_moments.copy()
    domain=s.mesh
    beta=samples(velocity,domain,rule(10)[0]).reshape(-1,3)
    V1=fem.functionspace(domain,("Lagrange",1,(3,)))
    preview=fem.Function(V1)
    preview.interpolate(velocity)
    delta=float(abs(beta-samples(preview,domain,rule(10)[0]).reshape(-1,3)).max())
    assert delta>1e-5
    # Direct numerical API, with independently constructed coefficients and BCs.
    with local_mesh_coordinates(domain,crs="EPSG:3006") as frame:
        reference=BoundedAdvectionDiffusionSolver(mesh=domain,velocity=velocity,
            diffusivity=args.parameters.diffusivity+w.eddy_viscosity/.7,
            source=frame.input_callback(source),params=args.parameters,facet_tags=w.category_markers,
            boundaries=[TransportBoundary("concentration",tags=4,value=0.),
                        TransportBoundary("open",tags=5,value=0.),TransportBoundary("closed",tags=(3,6,7))])
        actual=reference.simulate()
        np.testing.assert_array_equal(actual.x.array,expected_c)
        np.testing.assert_array_equal(reference.flux_moments,expected_q)
        # Hashes prove the full velocity and closure samples reached assembly.
        assert reference.diagnostics["provenance"]["wind_samples_sha256"]==s.diagnostics["provenance"]["wind_samples_sha256"]
        assert reference.diagnostics["provenance"]["diffusivity_samples_sha256"]==s.diagnostics["provenance"]["diffusivity_samples_sha256"]
    np.testing.assert_array_equal(velocity.x.array,before)
    np.testing.assert_array_equal(mesh.vertices,original.vertices)
    np.testing.assert_array_equal(mesh.cells,original.cells)
    assert s.diagnostics["coupling"]["projection"]=="none"
    assert s.diagnostics["coupling"]["velocity_coefficients_sha256"]==hashlib.sha256(before.tobytes()).hexdigest()
    assert w.diagnostics["stop_reason"]=="converged"
    assert result.transform.srs=="EPSG:3006"
    assert s.diagnostics["diffusivity_max"]>s.diagnostics["diffusivity_min"]


@pytest.mark.fenics
@pytest.mark.simulation
def test_dataset_package_retains_fields_and_completed_provenance(tmp_path):
    real()
    from dtcc_core.datasets import load_model_package
    import meshio
    mesh=box()
    path=tmp_path/"input.dtcc"; mesh.save(path)
    kw=arguments(tmp_path/"run"); kw["mesh_path"]=path
    result=datasets.urban_air_quality_simulation(**kw)
    fs={f.name:f for f in result.fields}
    assert {"concentration","scalar_flux","source_integral","cell_balance_error","velocity","pressure","speed"}<=fs.keys()
    assert fs["concentration"].unit=="kg/m^3"
    assert fs["scalar_flux"].association=="cell"
    np.testing.assert_array_equal(result.vertices,mesh.vertices)
    np.testing.assert_array_equal(result.cells,mesh.cells)
    assert result.simulation_diagnostics["passed"]
    completed=next(s for s in result.dataset_context.provenance.processing_steps if isinstance(s,dict) and s.get("backend")=="bounded_cg1_bdm1")
    assert completed["provenance"]["reference"]=="https://arxiv.org/abs/1506.06099v2"
    assert completed["workflow"]["wind"]["stop_reason"]=="converged"
    assert completed["coupling"]["projection"]=="none"
    assert len(completed["provenance"]["numerical_source_sha256"])>=7
    package=Path(kw["output_dir"])/"dispersion.dtccpkg"
    moved=tmp_path/"moved.dtccpkg"; moved.write_bytes(package.read_bytes())
    assert json.loads((Path(kw["output_dir"])/"wind/diagnostics.json").read_text())["stop_reason"]=="converged"
    persisted=json.loads((Path(kw["output_dir"])/"diagnostics.json").read_text())
    assert persisted["workflow"]["source"]["normalization"]=="none; truncated by fluid domain"
    assert meshio.read(Path(kw["output_dir"])/"transport.vtu").points[:,1].min()==ORIGIN[1]
    import shutil
    shutil.rmtree(kw["output_dir"])
    path.unlink()
    restored=load_model_package(moved)
    assert restored.dataset_context.metadata.crs==["EPSG:3006"]
    np.testing.assert_array_equal(restored.vertices,result.vertices)
    for f in restored.fields:
        np.testing.assert_array_equal(f.values.reshape(-1),fs[f.name].values.reshape(-1))
        assert (f.unit,f.dim,f.association)==(fs[f.name].unit,fs[f.name].dim,fs[f.name].association)
    restored_completed=next(s for s in restored.dataset_context.provenance.processing_steps if isinstance(s,dict) and s.get("backend")=="bounded_cg1_bdm1")
    assert restored_completed==completed


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.parametrize("turbulence_model", ["constant", "abl", "mixing_length"])
def test_air_quality_reuses_accepted_full_order_wind(tmp_path, monkeypatch, turbulence_model):
    real()
    from scipy.spatial import cKDTree
    from dtcc_sim import NavierStokesSolver
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationArgs
    import dtcc_sim.meshing

    mesh = box()
    path = tmp_path / "mesh.dtcc"
    mesh.save(path)
    kw = arguments(tmp_path / "computed")
    kw["wind_parameters"]["turbulence_model"] = turbulence_model
    args = UrbanAirQualitySimulationArgs(**kw)
    expected = datasets.urban_air_quality_simulation(**kw, mesh_path=path)
    checkpoint = tmp_path / "wind_state.npz"
    NavierStokesSolver(mesh=mesh, params=args.wind_parameters).simulate(wind_state_path=checkpoint)

    def unexpected(*args, **kw):
        pytest.fail("Checkpoint reuse must skip meshing and the wind solve")

    monkeypatch.setattr(NavierStokesSolver, "simulate", unexpected)
    monkeypatch.setattr(dtcc_sim.meshing, "prepare_city_mesh", unexpected)
    kw.pop("wind_parameters")
    result = datasets.urban_air_quality_simulation(**{**kw, "output_dir": tmp_path / "reused"},
                                                   wind_state_path=checkpoint)
    assert result.simulation_diagnostics["passed"]
    workflow = result.simulation_diagnostics["workflow"]
    assert workflow["wind_source"]["kind"] == "checkpoint"
    assert workflow["wind_source"]["wind_mpi_ranks"] == 1
    assert workflow["wind_parameters"] == args.wind_parameters.model_dump(mode="json")
    assert result.simulation_diagnostics["coupling"]["velocity_degree"] == 2
    assert result.simulation_diagnostics["coupling"]["projection"] == "none"
    for association, ref, got in (
        ("vertex", expected.vertices, result.vertices),
        ("cell", expected.vertices[expected.cells].mean(axis=1), result.vertices[result.cells].mean(axis=1)),
    ):
        distance, indices = cKDTree(ref).query(got)
        assert len(np.unique(indices)) == len(ref) and distance.max() < 1e-8
        for field in result.fields:
            if field.association == association:
                other = next(f for f in expected.fields if f.name == field.name)
                np.testing.assert_allclose(field.values, other.values[indices], rtol=1e-8, atol=1e-10)

    with np.load(checkpoint, allow_pickle=False) as archive:
        data = dict(archive)
    data["velocity_values"][0, 0] += 1.
    np.savez(checkpoint, **data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        datasets.urban_air_quality_simulation(**{**kw, "output_dir": tmp_path / "corrupt"}, wind_state_path=checkpoint)


@pytest.mark.fenics
@pytest.mark.simulation
def test_generated_provider_uses_shared_mesh_and_requested_parameters(tmp_path,monkeypatch):
    real()
    import dtcc_sim.meshing
    mesh=box(); seen=[]
    def prepare(bounds,settings):
        seen.append((list(bounds),settings.mesh_max_mesh_size))
        return deepcopy(mesh),{"source":"offline test geometry","arguments":{"bounds":list(bounds)}}
    monkeypatch.setattr(dtcc_sim.meshing,"prepare_city_mesh",prepare)
    kw=arguments(tmp_path)
    kw["wind_parameters"]["mesh_max_mesh_size"]=.25
    payload=datasets.urban_air_quality_simulation(**kw,format="dtccpkg")
    assert seen==[(kw["bounds"],.25)] and isinstance(payload,bytes)
    assert payload[:2]==b"PK"
    (tmp_path/"notes.txt").write_text("keep")
    second=datasets.urban_air_quality_simulation(**kw,format="vtu")
    assert isinstance(second,bytes) and (tmp_path/"notes.txt").read_text()=="keep"


@pytest.mark.fenics
@pytest.mark.simulation
def test_source_outside_fluid_and_mismatched_bounds_fail_before_wind(tmp_path):
    real()
    mesh=box(); path=tmp_path/"input.dtcc"; mesh.save(path)
    kw=arguments(tmp_path/"run");kw["mesh_path"]=path
    kw["source_center"]=(ORIGIN+[5.,.5,.5]).tolist()
    with pytest.raises(ValueError,match="fluid volume"):
        datasets.urban_air_quality_simulation(**kw)
    assert not (tmp_path/"run/dispersion.dtccpkg").exists()
    kw=arguments(tmp_path/"other");kw["mesh_path"]=path;kw["bounds"][2]+=.1
    with pytest.raises(ValueError,match="horizontal extent"):
        datasets.urban_air_quality_simulation(**kw)


def test_input_output_alias_is_rejected(tmp_path):
    kw=arguments(tmp_path);kw["mesh_path"]=tmp_path/"solution.dtcc"
    with pytest.raises(ValidationError,match="solution.dtcc output"):
        UrbanAirQualitySimulationArgs(**kw)


@pytest.mark.fenics
@pytest.mark.simulation
def test_failed_wind_clears_previous_completion_without_touching_unrelated_files(tmp_path,monkeypatch):
    real()
    from dtcc_sim.navierstokes import NavierStokesSolver
    mesh=box(); path=tmp_path/"input.dtcc";mesh.save(path)
    out=tmp_path/"run";out.mkdir()
    for filename in ("dispersion.dtccpkg","solution.dtcc","diagnostics.json"):
        (out/filename).write_text("previous completed run")
    (out/"notes.txt").write_text("keep")
    def failure(self):
        raise RuntimeError("wind rejected")
    monkeypatch.setattr(NavierStokesSolver,"simulate",failure)
    kw=arguments(out);kw["mesh_path"]=path
    args=UrbanAirQualitySimulationArgs(**kw)
    args._run_metadata={"old":"metadata"}
    with pytest.raises(RuntimeError,match="wind rejected"):
        datasets.urban_air_quality_simulation.build(args)
    assert args._run_metadata is None
    for filename in ("dispersion.dtccpkg","solution.dtcc","diagnostics.json"):
        assert not (out/filename).exists()
    assert (out/"notes.txt").read_text()=="keep" and path.exists()


def test_runtime_is_checked_before_mesh_generation(tmp_path,monkeypatch):
    from dtcc_sim.advection_diffusion import _computed_wind
    import dtcc_sim.meshing
    def unavailable():
        raise RuntimeError("real runtime unavailable")
    def no_geometry(*a,**kw):
        pytest.fail("Geometry must not be prepared for an unsupported runtime")
    monkeypatch.setattr(_computed_wind,"validate_runtime",unavailable)
    monkeypatch.setattr(dtcc_sim.meshing,"prepare_city_mesh",no_geometry)
    with pytest.raises(RuntimeError,match="real runtime unavailable"):
        datasets.urban_air_quality_simulation(**arguments(tmp_path))


def test_dataset_discovery_and_actionable_runtime_error_without_fenics(tmp_path):
    import subprocess,sys,textwrap
    code=textwrap.dedent("""
        import sys
        class NoFenics:
            def find_spec(self,name,path=None,target=None):
                if name=="dolfinx" or name.startswith("dolfinx."):
                    raise ModuleNotFoundError("runtime absent",name="dolfinx")
        sys.meta_path.insert(0,NoFenics())
        import dtcc_sim
        from dtcc_core import datasets
        assert datasets.urban_air_quality_simulation.describe()["name"]=="urban_air_quality_simulation"
        try:
            datasets.urban_air_quality_simulation(bounds=[0,0,1,1],output_dir=sys.argv[1],
                source_center=(.5,.5,.5),source_sigma=.2,source_strength=1.)
        except RuntimeError as exc:
            assert "real DOLFINx 0.11 environment" in str(exc)
        else:
            raise AssertionError("Missing numerical runtime was accepted")
    """)
    p=subprocess.run([sys.executable,"-c",code,str(tmp_path/"absent")],capture_output=True,text=True)
    assert p.returncode==0,p.stdout+p.stderr
    assert not (tmp_path/"absent").exists()


@pytest.mark.fenics
@pytest.mark.simulation
def test_si_road_and_point_emissions_conserve_declared_mass_and_package_provenance(tmp_path):
    real()
    from dtcc_core.datasets import load_model_package
    mesh=box();path=tmp_path/"input.dtcc";mesh.save(path)
    data=dict(type="FeatureCollection",coordinate_crs="EPSG:3006",pollutant="NOx",
        metadata=dict(reference="constructed integration fixture",license="CC0",period="steady test",status="scenario"),
        features=[
            dict(type="Feature",id="road",geometry=dict(type="LineString",
                 coordinates=[(ORIGIN+[.3,.4,.4]).tolist(),(ORIGIN+[1.7,.4,.4]).tolist()]),
                 properties=dict(sigma_m=.3,rate=1e-6,unit="kg/(m s)")),
            dict(type="Feature",id="stack",geometry=dict(type="Point",coordinates=(ORIGIN+[.7,.6,.6]).tolist()),
                 properties=dict(sigma_m=.3,rate=1e-6,unit="kg/s"))])
    inventory=tmp_path/"sources.json";inventory.write_text(json.dumps(data))
    kw=arguments(tmp_path/"run");kw["mesh_path"]=path
    for name in ("source_center","source_sigma","source_strength"):kw.pop(name)
    result=datasets.urban_air_quality_simulation(**kw,emissions=load_emissions(inventory),outlet_policy="open")
    source=result.simulation_diagnostics["workflow"]["source"]
    assert source["metadata"]["status"]=="scenario" and source["pollutant"]=="NOx"
    assert source["full_space_emission_kg_s"]==pytest.approx(2.4e-6)
    assert source["fluid_emission_kg_s"]==pytest.approx(2.4e-6,rel=1e-8)
    assert source["normalization_audit_relative_error"]<1e-8
    assert source["input_kind"] == "inline_geojson"
    assert source["sha256"]==hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    package=tmp_path/"saved.dtccpkg"
    package.write_bytes((tmp_path/"run/dispersion.dtccpkg").read_bytes())
    path.unlink();inventory.unlink()
    restored=load_model_package(package)
    completed=next(s for s in restored.dataset_context.provenance.processing_steps if isinstance(s,dict) and s.get("backend")=="bounded_cg1_bdm1")
    assert completed["workflow"]["source"]==source
    assert completed["coupling"]["outlet_policy"]=="open"


def test_emission_modes_are_validated(tmp_path):
    from test_emissions import inventory
    kw=arguments(tmp_path)
    data=inventory()
    with pytest.raises(ValidationError,match="not both"):
        UrbanAirQualitySimulationArgs(**kw,emissions=data)
    for name in ("source_center","source_sigma","source_strength"):kw.pop(name)
    kw["concentration_unit"]="1"
    with pytest.raises(ValidationError,match="kg/m"):
        UrbanAirQualitySimulationArgs(**kw,emissions=data)


@pytest.mark.parametrize("filename",[
    "dispersion.dtccpkg","solution.dtcc","transport.vtu","concentration.xdmf",
    "concentration.h5","city.vtu","wind/solution.xdmf","wind/solution.h5","wind/solution.vtu",
    "wind/solution_velocity.xdmf","wind/solution_velocity.h5",
    "wind/solution_pressure.xdmf","wind/solution_pressure.h5",
])
def test_worker_emission_paths_are_rejected_without_overwriting_exports(tmp_path,filename):
    kw=arguments(tmp_path)
    for name in ("source_center","source_sigma","source_strength"):kw.pop(name)
    path=tmp_path/filename;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('{"type":"FeatureCollection","features":[]}')
    before=path.read_bytes()
    with pytest.raises(ValidationError,match="emissions_path"):
        UrbanAirQualitySimulationArgs(**kw,emissions_path=path)
    assert path.read_bytes()==before


@pytest.mark.parametrize("filename", [
    "timings.json", "wind/solution_velocity.h5", "wind/solution_pressure.h5",
])
def test_worker_emission_paths_are_rejected_without_overwriting_hardlinks(tmp_path, filename):
    kw=arguments(tmp_path)
    for name in ("source_center","source_sigma","source_strength"):kw.pop(name)
    source=tmp_path/"emissions.geojson";source.write_text('{"type":"FeatureCollection","features":[]}')
    target=tmp_path/filename;target.parent.mkdir(parents=True,exist_ok=True)
    target.hardlink_to(source)
    with pytest.raises(ValidationError,match="emissions_path"):
        UrbanAirQualitySimulationArgs(**kw,emissions_path=source)
    assert source.read_text()=='{"type":"FeatureCollection","features":[]}'


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.parametrize("stage", ["package", "formatted_return"])
def test_failed_export_clears_completion_and_metadata(tmp_path, monkeypatch, stage):
    real()
    from dtcc_sim.advection_diffusion.dataset import UrbanAirQualitySimulationDataset
    import dtcc_core.datasets.package as package_io

    mesh_path = tmp_path/"input.dtcc"
    box().save(mesh_path)
    output = tmp_path/"run"
    output.mkdir()
    (output/"notes.txt").write_text("keep")
    kw = arguments(output)
    kw["mesh_path"] = mesh_path
    if stage == "formatted_return":
        kw["format"] = "vtu"

    def failure(*args, **kwargs):
        if stage == "package":
            Path(args[1]).write_bytes(b"partial package")
        raise RuntimeError("export interrupted")

    if stage == "package":
        monkeypatch.setattr(package_io, "export_model_package", failure)
    else:
        monkeypatch.setattr(UrbanAirQualitySimulationDataset, "export_to_bytes", failure)
    args = UrbanAirQualitySimulationArgs(**kw)
    with pytest.raises(RuntimeError, match="export interrupted"):
        datasets.urban_air_quality_simulation.build(args)
    remaining = [name for name in ("dispersion.dtccpkg", "solution.dtcc", "diagnostics.json")
                 if (output/name).exists()]
    assert not remaining, f"Failed build left completion artifacts: {remaining}"
    assert args._run_metadata is None
    context = datasets.urban_air_quality_simulation.create_context(args)
    assert not any(isinstance(step, dict) and step.get("backend") == "bounded_cg1_bdm1"
                   for step in context.provenance.processing_steps)
    assert (output/"notes.txt").read_text() == "keep"
    assert mesh_path.exists()


def test_home_relative_worker_emission_paths_are_rejected(tmp_path):
    import os

    kw = arguments(tmp_path)
    for name in ("source_center", "source_sigma", "source_strength"):
        kw.pop(name)
    source = tmp_path/"wind/solution_velocity.h5"
    source.parent.mkdir()
    source.write_text('{"type":"FeatureCollection","features":[]}')
    kw["emissions_path"] = Path("~")/os.path.relpath(source, Path.home())
    with pytest.raises(ValidationError, match="emissions_path"):
        UrbanAirQualitySimulationArgs(**kw)
    assert source.read_text() == '{"type":"FeatureCollection","features":[]}'
