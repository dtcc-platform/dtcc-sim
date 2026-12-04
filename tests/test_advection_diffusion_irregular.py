"""Real distorted-mesh source-bound and affine-balance regressions."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from mpi4py import MPI
from petsc4py import PETSc
import ufl

if np.dtype(PETSc.ScalarType) != np.dtype("float64") or MPI.COMM_WORLD.size != 1:
    pytest.skip("Serial real-PETSc distorted-mesh experiment",allow_module_level=True)

from tools.verification.advection_diffusion_irregular import case, make_domain
from tools.verification.advection_diffusion_limited import limited_solve
from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_obstacle import integral

pytestmark=[pytest.mark.fenics,pytest.mark.simulation,pytest.mark.slow]


@pytest.mark.parametrize("profile",["smooth","sharp"])
def test_distorted_source_refinement_preserves_bounds_and_budget(profile):
    coarse,fine=(case(n,profile) for n in (16,32))
    for report in (coarse,fine):
        assert report["geometry"]["minimum_quality"]>.2
        assert report["relaxation_l2_difference"] is not None
        assert report["relaxation_l2_difference"]<1e-8
        for result in report["cases"]:
            assert result["status"]=="converged",result
            assert result["concentration_min"]>=-1e-12
            assert result["concentration_max"]<=2+1e-12
            assert result["relative_nonlinear_residual"]<=1e-10
            assert result["numerical_budget_normalized_error"]<1e-8
            assert abs(result["conservative_flux_sum"])<1e-12
    assert coarse["cases"][0]["l2_error"]/fine["cases"][0]["l2_error"]>3.
    assert fine["source_quadrature_normalized_error"]<1e-7


def test_distorted_mesh_retains_two_dimensional_affine_source_balance():
    domain,_=make_domain(16)
    x=ufl.SpatialCoordinate(domain)
    low,_,system=graph_solve(domain,(1.,.4),.001+.002*x[0]+.001*x[1],.998,
        [(lambda p: np.ones(p.shape[1],dtype=bool),x[0])],return_system=True)
    original=low.x.array.copy()
    result,diagnostic=limited_solve(low,system,cfl=.45,upper_bound=1.,
                                   acceleration="anderson",source_augmentation=True)
    error=np.sqrt(integral(domain,(result-x[0])**2*ufl.dx))
    assert error<1e-8
    assert diagnostic["relative_nonlinear_residual"]<=1e-10
    assert diagnostic["concentration_min"]>=-1e-12
    assert diagnostic["concentration_max"]<=1+1e-12
    np.testing.assert_array_equal(low.x.array,original)


def test_signed_source_zero_background_failure_is_explicit():
    report=case(16,"sharp",background=0.,relaxations=(.45,))
    assert report["low_order"]["concentration_min"]<-.05
    assert report["cases"][0]["status"]=="failed"
    assert report["cases"][0]["error_type"]=="ValueError"
    assert "initial data" in report["cases"][0]["error"]
