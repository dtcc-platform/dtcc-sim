"""Numerical checks for optional source-aware graph stabilization."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import mesh
from mpi4py import MPI
from petsc4py import PETSc

if np.dtype(PETSc.ScalarType) != np.dtype("float64") or MPI.COMM_WORLD.size != 1:
    pytest.skip("Serial real-PETSc source-bound experiment", allow_module_level=True)

from tools.verification.advection_diffusion_limited import reference, limited_solve
from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_source_bounds import source_case
from tools.verification.advection_diffusion_bounded import front

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_capped_source_refinement_and_relaxation_independence():
    coarse, fine = source_case(16), source_case(32)
    assert coarse["cases"][0]["l2_error"]/fine["cases"][0]["l2_error"] > 3.5
    assert fine["cases"][0]["raw_boundary_relative_error"] < coarse["cases"][0]["raw_boundary_relative_error"]/2
    for report in (coarse, fine):
        assert report["relaxation_l2_difference"] < 1e-8
        for case in report["cases"]:
            assert case["source_augmented_edges"] > 0
            assert case["concentration_min"] >= 1-1e-10
            assert case["concentration_max"] <= 2+1e-12
            assert case["relative_nonlinear_residual"] <= 1e-10
            assert case["reaction_budget_relative_error"] < 1e-8
            assert abs(case["conservative_flux_sum"]) < 1e-12


def test_source_free_front_does_not_acquire_extra_diffusion():
    baseline = front(16, .0001)
    augmented = front(16, .0001, source_augmentation=True)
    for a,b in zip(baseline["cases"], augmented["cases"]):
        assert a["status"] == b["status"] == "converged"
        assert b["source_augmented_edges"] == 0
        assert b["source_augmentation_max"] == 0.
        assert b["lower_bound_passed"] and b["upper_bound_passed"]
        np.testing.assert_allclose(a["section_integrals"],b["section_integrals"],atol=1e-8,rtol=0.)
    assert augmented["relaxation_l2_difference"] < 1e-8


def test_source_augmentation_retains_affine_balance_and_uncapped_accuracy():
    affine=reference(8,linear=True,cfl=.45,upper_bound=1.,
                     acceleration="anderson",source_augmentation=True)
    assert affine["l2_error"] < 1e-8
    assert affine["reaction_budget_relative_error"] < 1e-8
    cases=[reference(n,cfl=.45,acceleration="anderson",source_augmentation=True)
           for n in (8,16)]
    assert cases[0]["l2_error"]/cases[1]["l2_error"] > 3.5
    assert all(c["source_augmented_edges"]==0 for c in cases)


def test_incompatible_source_cap_rejects_without_changing_inputs():
    domain=mesh.create_unit_square(MPI.COMM_WORLD,4,4)
    low,_,system=graph_solve(domain,(1.,0.),.01,1.,
        [(lambda p: np.isclose(p[0],0.),1.)],return_system=True)
    low.x.array[:]=1.
    source=system["b"].copy()
    matrix=system["low"].copy()
    with pytest.raises(RuntimeError,match="no available neighbour capacity"):
        limited_solve(low,system,upper_bound=1.,source_augmentation=True)
    np.testing.assert_array_equal(low.x.array,1.)
    np.testing.assert_array_equal(system["b"],source)
    assert (system["low"]!=matrix).nnz == 0
