"""Same-mesh wind trend metrics retain noncontracting outcomes."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
pytest.importorskip("scipy")
from tools.verification.dispersion_final_wind import trend
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_known_contraction_uses_fixed_reference():
    a=np.ones((1,4))
    r=trend(a,1.2*a,1.3*a,2*a,np.array([1.]))
    assert r["first_increment_relative_l2"]==pytest.approx(.1)
    assert r["second_increment_relative_l2"]==pytest.approx(.05)
    assert r["second_to_first_increment_ratio"]==pytest.approx(.5)
    assert r["increments_contract"]
    assert not r["true_error_established"]


def test_vector_noncontraction_is_retained():
    a=np.ones((1,4,3))
    r=trend(a,1.1*a,1.4*a,a,np.array([1.]))
    assert r["second_to_first_increment_ratio"]==pytest.approx(3.)
    assert not r["increments_contract"]
    assert r["independent_squared_norm_relative_disagreement"]<1e-12


def test_equal_fields_have_zero_changes_and_no_ratio():
    a=np.ones((1,4))
    r=trend(a,a,a,a,np.array([1.]))
    assert r["first_increment_relative_l2"]==0
    assert r["second_to_first_increment_ratio"] is None
