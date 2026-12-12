"""Real Core/backend transport round trips with independent affine solutions."""
import json
from copy import deepcopy
import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import mesh as dmesh, fem
from mpi4py import MPI
from petsc4py import PETSc
from dtcc_core.model import VolumeMesh, Field
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver as Solver, TransportBoundary as Boundary

if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Serial real transport", allow_module_level=True)
pytestmark = [pytest.mark.fenics, pytest.mark.simulation]
ORIGIN = np.array([319845., 6397785., 23.])


def native_cube(tagged=False, translated=True):
    backend = dmesh.create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)
    points = backend.geometry.x.copy()
    cells = np.asarray(backend.geometry.dofmaps[0]).copy()
    # Deliberately scramble both native vertex and cell ordering.
    permutation = np.random.default_rng(7).permutation(len(points))
    inverse = np.argsort(permutation)
    result = VolumeMesh(vertices=points[permutation]+(ORIGIN if translated else 0.),
                        cells=inverse[cells[::-1]])
    result.transform.srs = "EPSG:3006"
    result.fields = [Field(name="context", association="vertex", values=np.arange(len(points), dtype=float), dim=1, unit="1")]
    if tagged:
        backend.topology.create_connectivity(2, 3)
        backend.topology.create_connectivity(2, 0)
        backend.topology.create_connectivity(0, 3)
        facets = dmesh.exterior_facet_indices(backend.topology)
        faces = np.array([backend.topology.connectivity(2, 0).links(f) for f in facets])
        geometric = dmesh.entities_to_geometry(backend, 0, np.arange(len(points), dtype=np.int32)).ravel()
        faces = geometric[faces]
        result.boundary_faces = inverse[faces]
        centers = points[faces].mean(axis=1)
        result.boundary_markers = np.where(np.isclose(centers[:, 0], 0), 10,
                                           np.where(np.isclose(centers[:, 0], 1), 20, 30)).astype(np.int32)
    return result


def concentration(p):
    return 1+.1*(p[0]-ORIGIN[0])+.2*(p[1]-ORIGIN[1])+.3*(p[2]-ORIGIN[2])


def diffusion(p):
    return .2+.01*(p[0]-ORIGIN[0])+.02*(p[1]-ORIGIN[1])+.005*(p[2]-ORIGIN[2])


def all_boundary():
    return [Boundary("concentration", selector=lambda p: np.ones(p.shape[1], dtype=bool), value=concentration)]


def fields(result):
    return {f.name: f for f in result.fields}


def test_global_affine_solution_native_order_units_and_exports(tmp_path):
    import meshio
    import h5py
    mesh = native_cube()
    original = deepcopy(mesh)
    solver = Solver(mesh=mesh, velocity=(.8, .2, -.1), source=.0835,
                    diffusivity=diffusion, boundaries=all_boundary(),
                    concentration_unit="kg/m^3", output_dir=tmp_path)
    result = solver.simulate()
    assert isinstance(result, VolumeMesh) and result is not mesh
    fs = fields(result)
    np.testing.assert_allclose(fs["concentration"].values, concentration(mesh.vertices.T), atol=2e-9, rtol=0)
    centers = mesh.vertices[mesh.cells].mean(axis=1).T
    exact_flux = concentration(centers)[:, None]*[.8,.2,-.1]-diffusion(centers)[:, None]*[.1,.2,.3]
    np.testing.assert_allclose(fs["scalar_flux"].values, exact_flux, atol=2e-9, rtol=0)
    assert fs["concentration"].unit == "kg/m^3"
    assert fs["concentration"].association == "vertex"
    assert fs["scalar_flux"].association == "cell" and fs["scalar_flux"].dim == 3
    assert result.transform.srs == "EPSG:3006"
    for key in ("vertices", "cells"):
        np.testing.assert_array_equal(getattr(mesh, key), getattr(original, key))
        np.testing.assert_array_equal(getattr(result, key), getattr(original, key))
    np.testing.assert_array_equal(mesh.fields[0].values, original.fields[0].values)
    assert len(mesh.fields) == 1
    np.testing.assert_array_equal(fs["context"].values, original.fields[0].values)
    assert solver.diagnostics["passed"]
    frame = json.loads((tmp_path/"concentration.coordinates.json").read_text())
    assert frame["input_crs"] == "EPSG:3006"
    assert frame["local_to_input_translation"] == ORIGIN.tolist()
    saved = meshio.read(tmp_path/"transport.vtu")
    np.testing.assert_array_equal(saved.points, mesh.vertices)
    np.testing.assert_allclose(saved.point_data["concentration"].ravel(), fs["concentration"].values)
    np.testing.assert_allclose(saved.cell_data_dict["scalar_flux"]["tetra"], fs["scalar_flux"].values)
    with h5py.File(tmp_path/"concentration.h5") as h:
        coords = h["Mesh/mesh/geometry"][:]
        assert coords[:, 1].min() == ORIGIN[1]
    assert solver.solution.function_space.mesh.geometry.x[:, 1].min() == ORIGIN[1]
    (tmp_path/"keep.txt").write_text("unrelated")
    again = solver.simulate()
    np.testing.assert_array_equal(fields(again)["concentration"].values, fs["concentration"].values)
    assert (tmp_path/"keep.txt").read_text() == "unrelated"


@pytest.mark.parametrize("association", ["vertex", "cell"])
def test_native_constant_coefficient_fields(association):
    mesh = native_cube()
    n = len(mesh.vertices) if association == "vertex" else len(mesh.cells)
    def field(name, value, dim=1):
        return Field(name=name, association=association, dim=dim, values=np.tile(value, (n,1)) if dim == 3 else np.full(n,value), unit="1")
    solver = Solver(mesh=mesh, velocity=field("wind", [.8,.2,-.1], 3),
                    source=field("source", .0835),
                    diffusivity=diffusion, boundaries=all_boundary())
    result = solver.simulate()
    np.testing.assert_allclose(fields(result)["concentration"].values, concentration(mesh.vertices.T), atol=2e-9, rtol=0)


def test_variable_nodal_fields_match_callbacks():
    mesh = native_cube()
    nodal = lambda name, values, dim: Field(name=name, association="vertex", dim=dim, values=values, unit="1")
    wind = np.tile([.8,.2,-.1], (len(mesh.vertices), 1))
    s = Solver(mesh=mesh, velocity=nodal("velocity", wind, 3), source=.0835,
               diffusivity=nodal("D", diffusion(mesh.vertices.T), 1),
               boundaries=[Boundary("concentration", selector=lambda p: np.ones(p.shape[1],dtype=bool),
                                    value=nodal("c", concentration(mesh.vertices.T),1))])
    np.testing.assert_allclose(fields(s.simulate())["concentration"].values, concentration(mesh.vertices.T), atol=2e-9, rtol=0)


def test_tags_and_global_selectors_agree():
    mesh = native_cube(tagged=True)
    first = Solver(mesh=mesh, velocity=(1.,0.,0.), source=1.,
                   boundaries=[Boundary("concentration", tags=10, value=0.),
                               Boundary("outflow", tags=20), Boundary("closed", tags=30)])
    x0, x1 = ORIGIN[0], ORIGIN[0]+1
    second = Solver(mesh=mesh, velocity=(1.,0.,0.), source=1.,
                    boundaries=[Boundary("concentration", selector=lambda p: np.isclose(p[0],x0,rtol=0), value=0.),
                                Boundary("outflow", selector=lambda p: np.isclose(p[0],x1,rtol=0)),
                                Boundary("closed", selector=lambda p: ~np.isclose(p[0],x0,rtol=0)&~np.isclose(p[0],x1,rtol=0))])
    a,b=fields(first.simulate()),fields(second.simulate())
    for name in ("concentration", "scalar_flux", "source_integral", "cell_balance_error"):
        np.testing.assert_array_equal(a[name].values,b[name].values)


def test_failure_restores_coordinates_and_clears_solution():
    mesh = native_cube()
    original = mesh.vertices.copy()
    solver = Solver(mesh=mesh, velocity=(1.,0.,0.), source=1.,
                    boundaries=[Boundary("concentration", selector=lambda p: p[0]<ORIGIN[0]+.01,value=0.)])
    with pytest.raises(ValueError, match="unclassified"):
        solver.simulate()
    assert solver.solution is None and solver.result is None
    np.testing.assert_array_equal(mesh.vertices,original)
    assert solver.mesh.geometry.x[:,1].min()==ORIGIN[1]


@pytest.mark.parametrize("problem", ["crs","float32","unused","duplicate","field","facet_tags"])
def test_invalid_native_inputs(problem):
    mesh = native_cube()
    kw = dict(mesh=mesh, velocity=(0.,0.,0.),source=0.,boundaries=all_boundary())
    if problem=="crs": kw["mesh_crs"]="EPSG:4326"
    if problem=="float32": mesh.vertices=mesh.vertices.astype(np.float32)
    if problem=="unused": mesh.vertices=np.vstack((mesh.vertices,ORIGIN+[3,3,3]))
    if problem=="duplicate": mesh.vertices[1]=mesh.vertices[0]
    if problem=="field": kw["source"]=Field(association="vertex",dim=1,values=np.zeros(2))
    if problem=="facet_tags": kw["facet_tags"]=object()
    with pytest.raises(ValueError):
        Solver(**kw)


def test_variable_wind_field_and_cell_source_mapping():
    mesh = native_cube()
    p = (mesh.vertices-ORIGIN).T
    wind = np.column_stack((1+.1*p[0], .2+.2*p[1], .3+.3*p[2]))
    solver = Solver(mesh=mesh, velocity=Field(association="vertex", dim=3, values=wind),
                    source=.6, diffusivity=.2,
                    boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),value=1.)])
    result = fields(solver.simulate())
    np.testing.assert_allclose(result["concentration"].values,1.,atol=2e-10,rtol=0)
    np.testing.assert_allclose(result["scalar_flux"].values,wind[mesh.cells].mean(axis=1),atol=2e-10,rtol=0)

    source = .2+np.arange(len(mesh.cells))/len(mesh.cells)
    second = Solver(mesh=mesh, velocity=(0.,0.,0.),
                    source=Field(association="cell",dim=1,values=source),diffusivity=.2,
                    boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),value=0.)])
    result = fields(second.simulate())
    tetra = mesh.vertices[mesh.cells]
    volume = np.abs(np.linalg.det(tetra[:,1:]-tetra[:,:1]))/6
    np.testing.assert_allclose(result["source_integral"].values,volume*source,atol=1e-14,rtol=0)
    assert np.abs(result["cell_balance_error"].values).sum()<1e-10


def test_translation_does_not_change_the_solution():
    results=[]
    for translated in (False, True):
        mesh=native_cube(translated=translated)
        origin=ORIGIN if translated else np.zeros(3)
        solver=Solver(mesh=mesh,velocity=(.8,.2,-.1),source=.0835,
                      diffusivity=lambda p: .2+.01*(p[0]-origin[0])+.02*(p[1]-origin[1])+.005*(p[2]-origin[2]),
                      boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),
                        value=lambda p: 1+.1*(p[0]-origin[0])+.2*(p[1]-origin[1])+.3*(p[2]-origin[2]))])
        results.append(fields(solver.simulate()))
    for name in ("concentration","scalar_flux","source_integral"):
        np.testing.assert_allclose(results[0][name].values,results[1][name].values,atol=1e-12,rtol=0)


def test_cell_boundary_field_is_rejected():
    mesh=native_cube()
    with pytest.raises(ValueError,match="vertex association"):
        Solver(mesh=mesh,velocity=(0.,0.,0.),source=0.,
               boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),
                                    value=Field(association="cell",dim=1,values=np.ones(len(mesh.cells))))])


def test_declared_missing_crs_is_retained_without_mutating_input():
    mesh=native_cube()
    mesh.transform.srs=""
    solver=Solver(mesh=mesh,mesh_crs="EPSG:3006",velocity=(0.,0.,0.),source=0.,
                  boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),value=1.)])
    assert solver.simulate().transform.srs=="EPSG:3006"
    assert not mesh.transform.srs


def test_native_domain_free_ufl_constants():
    import ufl
    mesh=native_cube()
    solver=Solver(mesh=mesh,velocity=ufl.as_vector((0.,0.,0.)),source=ufl.as_ufl(0.),
                  boundaries=[Boundary("concentration",selector=lambda p: np.ones(p.shape[1],dtype=bool),value=ufl.as_ufl(1.))])
    np.testing.assert_allclose(fields(solver.simulate())["concentration"].values,1.,atol=1e-11)


def test_native_foreign_ufl_mesh_is_rejected():
    import ufl
    other=dmesh.create_unit_cube(MPI.COMM_WORLD,1,1,1)
    with pytest.raises(ValueError,match="supplied mesh"):
        Solver(mesh=native_cube(),velocity=(0.,0.,0.),source=ufl.SpatialCoordinate(other)[0],boundaries=all_boundary())
