"""Independent solutions, conservative boundaries and reusable backend contracts."""
import math
import json
from types import SimpleNamespace
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from dolfinx import fem, mesh as dmesh
from mpi4py import MPI
from petsc4py import PETSc
import ufl
if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Serial real-valued bounded backend", allow_module_level=True)
from dtcc_sim.advection_diffusion import (
    BoundedAdvectionDiffusionSolver as Solver,
    BoundedAdvectionDiffusionParameters as Parameters,
    TransportBoundary as Boundary,
)
pytestmark = [pytest.mark.fenics, pytest.mark.simulation]


def cube(n=2):
    domain = dmesh.create_unit_cube(MPI.COMM_WORLD, n, n, n)
    domain.topology.create_connectivity(2, 3)
    return domain


def all_boundary(value):
    return [Boundary("concentration", selector=lambda p: np.ones(p.shape[1], dtype=bool), value=value)]


def three_boundaries():
    return [
        Boundary("concentration", selector=lambda p: np.isclose(p[0], 0), value=0.),
        Boundary("outflow", selector=lambda p: np.isclose(p[0], 1)),
        Boundary("closed", selector=lambda p: ~np.isclose(p[0], 0) & ~np.isclose(p[0], 1)),
    ]


def test_rotated_translated_affine_solution_with_variable_diffusion():
    d = cube()
    angle = .37
    R = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    d.geometry.x[:] = d.geometry.x@R.T + np.array([7., -3., 2.])
    original = d.geometry.x.copy()
    x = ufl.SpatialCoordinate(d)
    concentration = 1+.1*(x[0]-7)+.2*(x[1]+3)+.3*(x[2]-2)
    D = .2+.01*(x[0]-7)+.02*(x[1]+3)+.005*(x[2]-2)
    s = Solver(mesh=d, velocity=(.8, .2, -.1), source=.0835, diffusivity=D,
               boundaries=all_boundary(concentration), params=Parameters(upper_bound=2.))
    c = s.simulate()
    points = c.function_space.tabulate_dof_coordinates()
    expected = 1+.1*(points[:, 0]-7)+.2*(points[:, 1]+3)+.3*(points[:, 2]-2)
    np.testing.assert_allclose(c.x.array, expected, atol=2e-10, rtol=0)
    cells = c.function_space.dofmap.list
    centers = points[cells].mean(axis=1)
    cc = expected[cells].mean(axis=1)
    dd = .2+.01*(centers[:, 0]-7)+.02*(centers[:, 1]+3)+.005*(centers[:, 2]-2)
    exact_flux = cc[:, None]*[.8, .2, -.1]-dd[:, None]*[.1, .2, .3]
    np.testing.assert_allclose(s.cell_flux, exact_flux, atol=2e-10, rtol=0)
    assert s.diagnostics["passed"]
    np.testing.assert_array_equal(d.geometry.x, original)


@pytest.mark.parametrize("slope", [0., 1.])
def test_homogeneous_source_with_nonzero_dirichlet_data(slope):
    d = cube(); x = ufl.SpatialCoordinate(d)
    s = Solver(mesh=d, velocity=ufl.as_vector((0., 0., 0.)), source=ufl.as_ufl(0.),
               diffusivity=.2, boundaries=all_boundary(1+slope*x[0]))
    c = s.simulate()
    np.testing.assert_allclose(c.x.array, 1+slope*c.function_space.tabulate_dof_coordinates()[:, 0], atol=2e-11, rtol=0)
    np.testing.assert_allclose(s.cell_flux, np.tile([-.2*slope, 0., 0.], (len(s.cell_flux), 1)), atol=2e-11)
    assert s.diagnostics["passed"]


def test_tags_and_selectors_match_with_callback_and_ufl_coefficients(tmp_path):
    import h5py
    from scipy.spatial import cKDTree
    d = cube(4); original = d.geometry.x.copy(); x = ufl.SpatialCoordinate(d)
    exterior = dmesh.exterior_facet_indices(d.topology)
    centers = dmesh.compute_midpoints(d, 2, exterior)
    values = np.where(np.isclose(centers[:, 0], 0.), 10, np.where(np.isclose(centers[:, 0], 1.), 20, 30)).astype(np.int32)
    order = np.argsort(exterior)
    tags = dmesh.meshtags(d, 2, exterior[order], values[order])
    center = np.array([.3, .5, .5]); sigma = .3
    normal = np.prod([sigma*np.sqrt(np.pi)/2*(math.erf((1-center[i])/sigma)-math.erf(-center[i]/sigma)) for i in range(3)])
    source = ufl.exp(-sum((x[i]-center[i])**2 for i in range(3))/sigma**2)/normal
    p = Parameters(upper_bound=1., source_quadrature_degree=14)
    first = Solver(mesh=d, velocity=ufl.as_vector((1+.1*x[1]**2, 0., 0.)), source=source,
        diffusivity=.05+.01*x[0], params=p, facet_tags=tags,
        boundaries=[Boundary("concentration", tags=10, value=0.), Boundary("outflow", tags=20), Boundary("closed", tags=30)],
        output_dir=tmp_path)
    c0 = first.simulate()
    second = Solver(mesh=d, velocity=lambda p: np.vstack((1+.1*p[1]**2, np.zeros(p.shape[1]), np.zeros(p.shape[1]))),
        source=lambda p: np.exp(-np.sum((p-center[:, None])**2, axis=0)/sigma**2)/normal,
        diffusivity=lambda p: .05+.01*p[0], params=p, boundaries=three_boundaries())
    c1 = second.simulate()
    np.testing.assert_allclose(c0.x.array, c1.x.array, atol=1e-9, rtol=0)
    np.testing.assert_allclose(first.flux_moments, second.flux_moments, atol=1e-10, rtol=0)
    assert first.diagnostics["active_upper"] > 0
    assert c0.x.array.min() >= -1e-12 and c0.x.array.max() <= 1+1e-12
    assert first.diagnostics["source_total"] == pytest.approx(1., abs=1e-9)
    independent = np.sum(first.cell_face_signs*first.flux_moments[first.cell_face_indices].sum(axis=2), axis=1)-first.cell_source_integrals
    assert abs(independent).sum() < 1e-10
    assert first.diagnostics["passed"] and second.diagnostics["passed"]
    with h5py.File(tmp_path/"concentration.h5") as h:
        points = c0.function_space.tabulate_dof_coordinates()
        distance, ids = cKDTree(points).query(h["Mesh/mesh/geometry"][:])
        assert distance.max() < 1e-13
        np.testing.assert_array_equal(h["Function/concentration/0"][:, 0], c0.x.array[ids])
    report = json.loads((tmp_path/"diagnostics.json").read_text())
    assert {"_bounded_qp.py", "_bounded_kernel.py", "_bounded_assembly.py"}.issubset(report["provenance"]["numerical_source_sha256"])
    np.testing.assert_array_equal(d.geometry.x, original)


@pytest.mark.parametrize("problem", ["missing", "overlap"])
def test_boundary_coverage_is_explicit(problem):
    d = cube(); boundaries = three_boundaries()
    if problem == "missing":
        boundaries.pop()
    else:
        boundaries.append(boundaries[0])
    s = Solver(mesh=d, velocity=(1., 0., 0.), source=1., boundaries=boundaries)
    with pytest.raises(ValueError, match="unclassified|overlap"):
        s.simulate()
    assert s.solution is None


@pytest.mark.parametrize("problem", ["foreign_tags", "interior_tags"])
def test_rejects_tags_outside_the_supplied_exterior(problem):
    d = cube()
    if problem == "foreign_tags":
        other = cube()
        facets = dmesh.exterior_facet_indices(other.topology)
        tags = dmesh.meshtags(other, 2, facets, np.full(len(facets), 1, dtype=np.int32))
    else:
        d.topology.create_entities(2)
        d.topology.create_connectivity(2, 3)
        exterior = dmesh.exterior_facet_indices(d.topology)
        interior = np.setdiff1d(np.arange(d.topology.index_map(2).size_local), exterior).astype(np.int32)
        tags = dmesh.meshtags(d, 2, interior, np.full(len(interior), 1, dtype=np.int32))
    s = Solver(mesh=d, velocity=(1., 0., 0.), source=1., facet_tags=tags,
               boundaries=[Boundary("concentration", tags=1, value=0.)])
    with pytest.raises(ValueError, match="supplied mesh|exterior"):
        s.simulate()


def test_shared_concentration_nodes_reject_conflicting_data():
    d = cube()
    first = lambda p: np.isclose(p[0], 0)
    second = lambda p: np.isclose(p[1], 0)
    s = Solver(mesh=d, velocity=(1., 0., 0.), source=1., boundaries=[
        Boundary("concentration", selector=first, value=0.),
        Boundary("concentration", selector=second, value=1.),
        Boundary("concentration", selector=lambda p: ~first(p) & ~second(p), value=0.)])
    with pytest.raises(ValueError, match="conflicting"):
        s.simulate()


@pytest.mark.parametrize("problem, message", [
    ("foreign_source", "supplied mesh"), ("foreign_boundary", "supplied mesh"),
    ("negative_diffusion", "positive"), ("nonfinite_source", "finite"),
    ("bad_callback", "shape"), ("backflow", "incoming velocity"), ("bound", "violates")])
def test_invalid_physical_inputs_fail_explicitly(problem, message):
    d = cube(); boundaries = three_boundaries()
    source, velocity, D, params = 1., (1., 0., 0.), .1, Parameters()
    if problem == "foreign_source":
        source = ufl.SpatialCoordinate(cube())[0]
    elif problem == "foreign_boundary":
        boundaries[0] = Boundary("concentration", selector=boundaries[0].selector, value=ufl.SpatialCoordinate(cube())[0])
    elif problem == "negative_diffusion":
        D = lambda p: -np.ones(p.shape[1])
    elif problem == "nonfinite_source":
        source = lambda p: np.full(p.shape[1], np.nan)
    elif problem == "bad_callback":
        source = lambda p: np.ones((2, p.shape[1]))
    elif problem == "backflow":
        velocity = (-1., 0., 0.)
    else:
        params = Parameters(lower_bound=1.)
    with pytest.raises(ValueError, match=message):
        Solver(mesh=d, velocity=velocity, source=source, diffusivity=D, params=params, boundaries=boundaries).simulate()


def test_missing_mumps_is_reported_before_assembly(monkeypatch):
    import dtcc_sim.advection_diffusion.bounded_solver as implementation
    fake = SimpleNamespace(ScalarType=np.float64, Sys=SimpleNamespace(hasExternalPackage=lambda name: False))
    monkeypatch.setattr(implementation, "PETSc", fake)
    with pytest.raises(RuntimeError, match="MUMPS"):
        Solver(mesh=cube(), velocity=(1., 0., 0.), source=1., boundaries=three_boundaries())
