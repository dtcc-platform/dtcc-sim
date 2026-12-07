"""Independent normalizations and exact affine exterior error integrals."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_residual_exact import exact_norms,exact_errors
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_exact_profile_norm_matches_closed_form_and_flux_converges():
    a=exact_norms(32);b=exact_norms(48)
    assert b["concentration_squared"]==pytest.approx((35/128)**3,rel=1e-13)
    assert a["flux_squared"]==pytest.approx(b["flux_squared"],rel=1e-13)


def test_exact_exterior_error_integrates_constant_fields_analytically():
    points=np.array([[3.,0.,0.],[4.,0.,0.],[3.,1.,0.],[3.,0.,1.]])
    values=dict(points=points,cells=np.array([[0,1,2,3]]),volumes=np.array([1./6]),
        concentration=np.full(4,2.),flux_vertices=np.ones((1,4,3)))
    result=exact_errors(values,20)
    assert result["analytic_exterior_cells"]==1
    assert result["concentration_squared_error"]==pytest.approx(4./6)
    assert result["flux_squared_error"]==pytest.approx(.5)
    assert result["exact_exterior_concentration_squared_error"]==pytest.approx(4./6)
