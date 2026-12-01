"""Real source-balanced, smooth and active-bound flux-correction checks."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import fem, mesh
from mpi4py import MPI
from petsc4py import PETSc
import ufl

if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Limited transport requires real PETSc", allow_module_level=True)

spec = importlib.util.spec_from_file_location("limited_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_limited.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]
serial = pytest.mark.skipif(MPI.COMM_WORLD.size != 1, reason="Serial flux-correction experiment")


@serial
def test_advection_dominated_linear_source_balance():
    report = verification.reference(8, linear=True, cfl=.05)
    assert report["low_l2_error"] > 1e-5
    assert report["l2_error"] < 1e-8
    assert report["relative_nonlinear_residual"] <= 1e-10
    assert report["concentration_min"] >= -1e-12


@serial
def test_smooth_accuracy_recovers_second_order():
    coarse, fine = (verification.reference(n) for n in (8, 16))
    assert coarse["l2_error"]/fine["l2_error"] > 3.5
    assert fine["l2_error"] < .1*fine["low_l2_error"]


@serial
def test_active_limiter_is_positive_conservative_and_relaxation_independent():
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 12, 8)
    x = ufl.SpatialCoordinate(domain)
    source = ufl.exp(-((x[0]-.25)**2+(x[1]-.5)**2)/.1**2)
    low, _, system = verification.graph_solve(domain, (1., 0.), .003, source,
        [(lambda p: np.isclose(p[0], 0.), 0.)], return_system=True)
    original = low.x.array.copy()
    a, da = verification.limited_solve(low, system, cfl=.05)
    b, db = verification.limited_solve(low, system, cfl=.025)
    np.testing.assert_array_equal(low.x.array, original)
    for report in (da, db):
        assert report["limited_edge_count"] > 0
        assert report["concentration_min"] >= -1e-12
        assert report["relative_nonlinear_residual"] <= 1e-10
        assert abs(report["conservative_flux_sum"]) < 1e-12
    np.testing.assert_allclose(a.x.array, b.x.array, rtol=1e-7, atol=1e-9)


def test_parallel_scope_is_explicit():
    if MPI.COMM_WORLD.size == 1:
        pytest.skip("Distributed rejection check")
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    initial = fem.Function(fem.functionspace(domain, ("Lagrange", 1)))
    with pytest.raises(RuntimeError, match="one MPI rank"):
        verification.limited_solve(initial, {})
