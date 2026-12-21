"""Transport and wind comparisons retain a single physical normalization."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
pytest.importorskip("scipy")
from tools.verification.dispersion_new_wind_transport import scale_comparison
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_known_scalar_changes_and_fixed_reference():
    a=np.ones((2,4))
    r=scale_comparison(2*a,2.2*a,a,1.7*a,np.array([1.,2.]))
    assert r["transport_relative_to_baseline"]==pytest.approx(.1)
    assert r["transport_relative_to_refined"]==pytest.approx(.2/2.2)
    assert r["transport_relative_to_fixed_original_wind"]==pytest.approx(.2)
    assert r["last_wind_increment_relative_to_fixed_original_wind"]==pytest.approx(.3)
    assert r["transport_to_last_wind_increment_ratio"]==pytest.approx(2/3)
    assert r["transport_smaller_than_last_wind_increment"]
    assert not r["true_error_established"]


def test_larger_vector_change_is_retained_as_failed_working_screen():
    a=np.ones((1,4,3))
    r=scale_comparison(2*a,3*a,a,1.9*a,np.array([1.]))
    assert r["transport_to_last_wind_increment_ratio"]==pytest.approx(10.)
    assert not r["transport_smaller_than_last_wind_increment"]
    assert r["maximum_independent_squared_norm_relative_disagreement"]<1e-12


def test_zero_transport_and_wind_changes_have_no_ratio():
    a=np.ones((1,4))
    r=scale_comparison(a,a,a,a,np.array([1.]))
    assert r["absolute_l2_difference"]==0.
    assert r["transport_to_last_wind_increment_ratio"] is None
    assert not r["transport_smaller_than_last_wind_increment"]


def test_mismatched_normalizer_shape_is_rejected():
    a=np.ones((1,4))
    with pytest.raises(ValueError):
        scale_comparison(a,2*a,np.ones((2,4)),a,np.array([1.]))
