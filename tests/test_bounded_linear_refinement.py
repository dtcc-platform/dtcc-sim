"""Linear corrections preserve KKT equations and improve solve accuracy."""
import numpy as np
import pytest
pytest.importorskip("scipy")
from scipy import sparse
from dtcc_sim.advection_diffusion._bounded_qp import _refine_linear_solution


def test_correction_reduces_residual_without_modifying_inputs():
    A=sparse.csr_matrix([[2.,1.,1.],[1.,3.,-1.],[1.,-1.,0.]])
    exact=np.array([.2,.4,-.1]);rhs=A@exact
    original=A.copy();saved=rhs.copy()
    initial=exact+np.array([1e-4,-2e-4,3e-4])
    def inexact_solve(r):return .9*np.linalg.solve(A.toarray(),r)
    result,report=_refine_linear_solution(A,rhs,initial,inexact_solve)
    np.testing.assert_allclose(result,exact,atol=4e-7,rtol=0.)
    assert report["final_componentwise_backward_error"]<report["initial_componentwise_backward_error"]*.002
    np.testing.assert_array_equal(A.data,original.data)
    np.testing.assert_array_equal(rhs,saved)


def test_nonfinite_correction_is_rejected():
    with pytest.raises(RuntimeError,match="Nonfinite"):
        _refine_linear_solution(sparse.eye(2),np.ones(2),np.zeros(2),lambda r:r*np.nan)


@pytest.mark.fenics
@pytest.mark.simulation
def test_real_mumps_kkt_solve_keeps_equality_and_bounds():
    pytest.importorskip("dolfinx")
    from dtcc_sim.advection_diffusion._bounded_qp import solve_qp,mumps_solve
    H=sparse.diags([2.,4.,3.],format="csr")
    B=sparse.csr_matrix([[1.,1.,1.]])
    z,_,r=solve_qp(H,np.array([-1.,3.,0.]),B,np.array([1.]),
        np.array([0.,-np.inf,-np.inf]),np.array([np.inf,1.,np.inf]),linear_solve=mumps_solve)
    assert r["algebraic_converged"]
    assert r["relative_kkt_residual"]<=1e-10
    assert r["relative_balance_residual"]<=1e-10
    assert B@z==pytest.approx([1.],abs=1e-12)
    assert z[0]>=-1e-12 and z[1]<=1+1e-12
