"""Conservative low-order research comparison; no production-method switch."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import mesh
from mpi4py import MPI
from petsc4py import PETSc
import ufl

if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Transport comparison needs real PETSc", allow_module_level=True)

from dtcc_sim.advection_diffusion import AdvectionDiffusionParameters, AdvectionDiffusionSolver

spec = importlib.util.spec_from_file_location("positivity_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_positivity.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_positive_source_without_clipping_and_conservative_graph():
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Serial graph experiment")
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 12, 8)
    x = ufl.SpatialCoordinate(domain)
    source = ufl.exp(-((x[0]-.25)**2+(x[1]-.5)**2)/.1**2)
    bc = [(lambda p: np.isclose(p[0], 0.), 0.)]
    plain = AdvectionDiffusionSolver(mesh=domain, velocity=(1., 0.),
        source=source, diffusivity=.001, dirichlet=bc,
        params=AdvectionDiffusionParameters(stabilization="none"))
    plain.simulate()
    _, diagnostic = verification.graph_solve(domain, (1., 0.), .001, source, bc)
    assert plain.diagnostics["concentration_min"] < -1e-4
    assert diagnostic["concentration_min"] >= -1e-12
    assert diagnostic["minimum_reduced_rhs"] >= 0.
    assert diagnostic["maximum_free_offdiagonal"] < 1e-12
    assert diagnostic["minimum_free_column_sum"] > -1e-12
    assert diagnostic["graph_row_sum_max"] < 1e-12
    assert diagnostic["graph_column_sum_max"] < 1e-12
    assert diagnostic["graph_energy"] >= -1e-12


def test_graph_method_refines_against_independent_smooth_solution():
    if MPI.COMM_WORLD.size != 1:
        pytest.skip("Serial graph experiment")
    coarse, fine = (verification.manufactured(n) for n in (8, 16))
    assert coarse["l2_error"]/fine["l2_error"] > 1.5


def test_graph_experiment_does_not_claim_parallel_support():
    if MPI.COMM_WORLD.size == 1:
        pytest.skip("Explicit distributed rejection check")
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    with pytest.raises(RuntimeError, match="one MPI rank"):
        verification.graph_solve(domain, (1., 0.), .01, 0., [])
