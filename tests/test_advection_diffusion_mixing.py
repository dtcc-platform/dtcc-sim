"""Variable scalar diffusion, accepted closure snapshots and failure contracts."""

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
    pytest.skip("Variable mixing requires real PETSc", allow_module_level=True)

from dtcc_sim import NavierStokesParameters, NavierStokesSolver
from dtcc_sim.advection_diffusion import AdvectionDiffusionSolver

spec = importlib.util.spec_from_file_location(
    "variable_mixing_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_mixing.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_variable_diffusion_gradient_and_mesh_accuracy():
    assert verification.linear_reference()["l2_error"] < 1e-10
    coarse, fine = (verification.manufactured(n) for n in (8, 16))
    assert coarse["l2_error"]/fine["l2_error"] > 3.2


@pytest.mark.parametrize("closure", ["abl", "mixing_length"])
def test_accepted_closure_drives_variable_mixing(closure):
    report = verification.closure_case(closure)
    assert report["wind_stop_reason"] == "converged"
    assert report["closure_relative_mean_difference"] < 1e-3
    assert report["snapshot_mean_difference"] < 1e-12
    assert report["transport"]["diffusivity_sample_max"] > 1.05*report["transport"]["diffusivity_sample_min"]
    assert report["relative_flux_defect"] < .02
    assert report["solid_advective_leakage"] < 1e-9


def transport(domain, coefficient):
    return AdvectionDiffusionSolver(mesh=domain, velocity=(0., 0.), source=0.,
        diffusivity=coefficient,
        dirichlet=[(lambda x: np.ones(x.shape[1], dtype=bool), 1.)])


@pytest.mark.parametrize("value", [-.1, 0., float("nan")])
def test_invalid_field_diffusivity_rejected(value):
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    solver = transport(domain, fem.Constant(domain, value))
    with pytest.raises(ValueError, match="finite and strictly positive"):
        solver.simulate()
    assert solver.solution is None


def test_diffusivity_revalidated_on_repeated_solve():
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    coefficient = fem.Constant(domain, .1)
    solver = transport(domain, coefficient)
    solver.simulate()
    coefficient.value = -.1
    with pytest.raises(ValueError, match="strictly positive"):
        solver.simulate()
    assert solver.solution is None


def test_wrong_mesh_and_tensor_diffusivity_rejected():
    domain = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    other = mesh.create_unit_square(MPI.COMM_WORLD, 1, 1)
    with pytest.raises(ValueError, match="supplied mesh"):
        transport(domain, fem.Constant(other, .1))
    with pytest.raises(ValueError, match="must be scalar"):
        transport(domain, ufl.as_vector((.1, .1)))


def test_failed_wind_rerun_clears_previous_closure():
    domain, tags = verification.flat_box(2., 1., 1., .5)
    wind = NavierStokesSolver(mesh=domain, markers=tags,
        params=NavierStokesParameters(wind_speed=0., nu_t=.03, side_top_boundary="slip"))
    assert wind.eddy_viscosity is None
    wind.simulate()
    assert wind.eddy_viscosity is not None
    assert float(wind.eddy_viscosity.value) == pytest.approx(.03)
    wind.params = object()
    with pytest.raises(TypeError):
        wind.simulate()
    assert wind.eddy_viscosity is None
