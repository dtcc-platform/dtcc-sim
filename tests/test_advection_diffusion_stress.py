"""Independent inlet reference and explicit regression coverage of a known upper-bound defect."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("dolfinx")
from mpi4py import MPI
from petsc4py import PETSc
import numpy as np

if np.dtype(PETSc.ScalarType) != np.dtype("float64") or MPI.COMM_WORLD.size != 1:
    pytest.skip("Serial real-PETSc stress study", allow_module_level=True)

spec = importlib.util.spec_from_file_location("stress_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_stress.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


@pytest.fixture(scope="module")
def sharp():
    return verification.sharp_inlet(16, diffusivity=.001, cfl=.05)


def test_exact_inlet_reference_matches_independent_ode():
    reference = verification.inlet_reference()
    independent = verification.reference_check(reference)
    assert reference["inlet_outward_flux"] > 0
    assert independent["passed"]


def test_sharp_front_converges_and_retains_lower_bound(sharp):
    assert sharp["status"] == "converged"
    assert sharp["limited"]["concentration_min"] >= -1e-12
    assert sharp["limited"]["relative_nonlinear_residual"] <= 1e-10


@pytest.mark.xfail(strict=True, reason="Positivity-only prototype does not enforce the upper bound")
def test_sharp_front_respects_physical_upper_bound(sharp):
    assert sharp["limited"]["concentration_max"] <= 1+1e-6


def test_targeted_inlet_refinement_matches_physical_flux():
    reference = verification.inlet_reference()
    case = verification.boundary_case(64, 32, reference, grading=4.)
    assert case["inlet_reaction_outward_flux"] > 0
    assert case["inlet_reaction_relative_error"] < .01
    assert case["inlet_gradient_relative_error"] < .05
    assert case["assembled_reaction_budget_error"] < 1e-8


def test_coarse_budget_discrepancy_tracks_source_quadrature():
    case = verification.boundary_case(12, 8, verification.inlet_reference())
    assert case["source_quadrature_relative_error"] > 1e-6
    assert case["assembled_reaction_budget_error"] < 1e-8
    assert abs(case["relative_reaction_budget_error"]-case["source_quadrature_relative_error"]) < 1e-8
