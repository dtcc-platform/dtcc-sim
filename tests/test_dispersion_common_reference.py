"""Reference-normalized differences with independent exact cubature audits."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_common_reference import reference_difference
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_constant_scalar_reference_normalization_and_exact_match():
    reference=np.ones((1,4));volume=np.array([1./6])
    report=reference_difference(reference,2*reference,volume)
    assert report["relative_l2_difference"]==pytest.approx(1.)
    assert report["absolute_l2_difference"]==pytest.approx(np.sqrt(1./6))
    assert not report["true_error_estimate"]
    exact=reference_difference(reference,reference,volume)
    assert exact["relative_l2_difference"]==0.
    assert exact["independent_squared_norm_relative_disagreement"]<1e-14


def test_vector_reference_normalization_contracts_components():
    reference=np.ones((1,4,3));candidate=reference.copy()
    candidate[:,:,0]+=1
    report=reference_difference(reference,candidate,np.array([1./6]))
    assert report["relative_l2_difference"]==pytest.approx(1/np.sqrt(3))
    assert report["independent_squared_norm_relative_disagreement"]<1e-14


@pytest.mark.parametrize("value",[float("nan"),float("inf")])
def test_nonfinite_candidate_is_rejected(value):
    candidate=np.ones((1,4));candidate[0,0]=value
    with pytest.raises(ValueError,match="finite"):
        reference_difference(np.ones((1,4)),candidate,np.array([1.]))


def test_zero_reference_and_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError,match="positive"):
        reference_difference(np.zeros((1,4)),np.ones((1,4)),np.array([1.]))
    with pytest.raises(ValueError,match="shapes"):
        reference_difference(np.ones((1,4)),np.ones((2,4)),np.array([1.]))
