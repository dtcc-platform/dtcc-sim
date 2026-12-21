"""Real computed-wind coupling checks, separate from physical validation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from petsc4py import PETSc
if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Wind transport requires real PETSc", allow_module_level=True)

from dtcc_sim.advection_diffusion import AdvectionDiffusionSolver

spec = importlib.util.spec_from_file_location(
    "wind_transport_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_wind.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_computed_p2_wind_drives_convergent_transport():
    coarse, fine = (verification.manufactured(n) for n in (3, 6))
    for report in (coarse, fine):
        assert report["velocity_degree"] == 2
        assert report["velocity_l2_error"] < 1e-7
        assert report["pressure_l2_error"] < 1e-7
        assert report["wind_stop_reason"] == "converged"
    assert coarse["l2_error"]/fine["l2_error"] > 3.


def test_positive_emission_budget_improves_with_refinement():
    coarse, fine = (verification.emission(n, (.7,))["emissions"][0] for n in (4, 8))
    assert abs(fine["emission_rate"]-1.) < 1e-10
    assert fine["relative_flux_defect"] < coarse["relative_flux_defect"]
    assert fine["relative_flux_defect"] < .02
    assert fine["solid_advective_leakage"] < 1e-9
    # SUPG is not positivity preserving; unresolved undershoots must shrink.
    assert max(0., -fine["concentration_min"]) < max(0., -coarse["concentration_min"])


def test_wind_from_different_mesh_is_rejected():
    from dolfinx import fem, mesh
    from mpi4py import MPI
    domain = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    other = mesh.create_unit_cube(MPI.COMM_WORLD, 1, 1, 1)
    velocity = fem.Function(fem.functionspace(other, ("Lagrange", 2, (3,))))
    with pytest.raises(ValueError, match="supplied mesh"):
        AdvectionDiffusionSolver(mesh=domain, velocity=velocity, source=0.,
                                dirichlet=[(lambda x: np.isclose(x[0], 0.), 0.)])
