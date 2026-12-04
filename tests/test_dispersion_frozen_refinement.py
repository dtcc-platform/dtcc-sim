"""Common-reference refinement screens and physical saved-field traces."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_frozen_refinement import changes,traces
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


@pytest.mark.parametrize("ratio",[.5,1.,2.])
def test_increment_screen_retains_noncontracting_results(ratio):
    base=np.ones((1,4));x=np.array([[0.,1.,0.,0.]])
    report=changes(base,base+x,base+(1+ratio)*x,np.array([1./6]))
    assert report["first_increment_relative_l2"]==pytest.approx(np.sqrt(.1))
    assert report["second_to_first_increment_ratio"]==pytest.approx(ratio)
    assert report["increments_contract"]==(ratio<1)
    assert report["independent_cubature_maximum_relative_disagreement"]<1e-14


def test_origin_subtracted_parent_trace_preserves_affine_fields():
    origin=np.array([319845.,6397785.,20.])
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])+origin
    c=np.array([1.,2.,3.,4.])
    q=np.column_stack((c,2*c,-c))
    saved=dict(points=vertices,cells=np.array([[0,1,2,3]]),concentration=c,
        flux=np.array([1.]),flux_ids=np.array([[0]]),basis_coefficients=q[None,:,:,None])
    bary=np.array([[1.,0.,0.,0.],[.5,.5,0.,0.],[.5,0.,.5,0.],[.5,0.,0.,.5]])
    points=(bary@vertices)[None,:,:]
    actual_c,actual_q=traces(saved,points,np.array([0]))
    np.testing.assert_allclose(actual_c[0],bary@c,atol=1e-14)
    np.testing.assert_allclose(actual_q[0],bary@q,atol=1e-14)
