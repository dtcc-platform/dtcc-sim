"""Known-invariant upper bounds and guarded-acceleration numerical regressions."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import mesh
from mpi4py import MPI
from petsc4py import PETSc

if np.dtype(PETSc.ScalarType) != np.dtype("float64") or MPI.COMM_WORLD.size != 1:
    pytest.skip("Serial real-PETSc bounded experiment", allow_module_level=True)

spec = importlib.util.spec_from_file_location("bounded_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_bounded.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


@pytest.mark.parametrize("diffusivity", [.001, .0001])
def test_known_bound_front_converges_without_clipping(diffusivity):
    report = verification.front(16, diffusivity)
    assert report["relaxation_l2_difference"] < 1e-8
    for case in report["cases"]:
        assert case["status"] == "converged"
        assert case["lower_bound_passed"] and case["upper_bound_passed"]
        assert case["relative_nonlinear_residual"] <= 1e-10
        assert abs(case["conservative_flux_sum"]) < 1e-12


def test_uncapped_source_accuracy_is_retained():
    coarse, fine = (verification.reference(n, cfl=.45, acceleration="anderson") for n in (8,16))
    assert coarse["l2_error"]/fine["l2_error"] > 3.5


def test_source_balanced_affine_state_with_known_cap():
    report = verification.reference(8, linear=True, cfl=.45, upper_bound=1., acceleration="anderson")
    assert report["l2_error"] < 1e-8
    assert report["concentration_min"] >= -1e-12
    assert report["concentration_max"] <= 1+1e-12


def test_incompatible_source_predictor_is_rejected():
    with pytest.raises(RuntimeError, match="predictor exceeds"):
        verification.reference(16, cfl=.45, upper_bound=2., acceleration="anderson")


def test_initial_data_above_cap_is_not_clipped():
    domain = mesh.create_unit_square(MPI.COMM_WORLD,2,2)
    low, _, system = verification.graph_solve(domain,(1.,0.),.01,0.,
        [(lambda p: np.isclose(p[0],0.),1.)],return_system=True)
    original = low.x.array.copy()
    with pytest.raises(ValueError, match="initial data"):
        verification.limited_solve(low,system,upper_bound=.5)
    np.testing.assert_array_equal(low.x.array,original)

def test_coarse_capped_source_is_not_misclassified():
    report = verification.reference(8,cfl=.45,upper_bound=2.,acceleration="anderson")
    assert report["relative_nonlinear_residual"] <= 1e-10
    assert report["concentration_max"] <= 2+1e-12
