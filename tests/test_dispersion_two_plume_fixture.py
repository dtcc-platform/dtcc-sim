"""Independent derivative and normalization checks for weak-diffusion lobes."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_two_plume_fixture import exact_data,CONCENTRATION_SQUARED_NORM,exterior_mask
from tools.verification.dispersion_residual_two_plume import exact_norms
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_lobe_centres_amplitudes_and_zero_exterior():
    p=np.array([[1.,1.,.5],[4.5,1.,.5],[3.5,1.,.5]])
    c,q,s=exact_data(p)
    assert c==pytest.approx([.6,.9,0.])
    assert q[-1]==pytest.approx([0.,0.,0.])
    assert s[-1]==0.


def test_forcing_matches_finite_difference_flux_divergence():
    p=np.array([[.82,.94,.41],[4.34,1.12,.63],[3.4,.8,.4]])
    eps=2e-6;div=np.zeros(3)
    for a in range(3):
        shift=np.eye(3)[a]*eps
        div+=(exact_data(p+shift)[1][:,a]-exact_data(p-shift)[1][:,a])/(2*eps)
    assert exact_data(p)[2]==pytest.approx(div,rel=2e-8,abs=2e-9)


def test_normalizations_match_analytic_value_and_converge():
    a,b=exact_norms(32),exact_norms(48)
    assert b["concentration_squared"]==pytest.approx(CONCENTRATION_SQUARED_NORM,rel=1e-13)
    assert a["flux_squared"]==pytest.approx(b["flux_squared"],rel=1e-13)


def test_crossing_support_cell_is_rejected():
    v=np.array([[[.4,.6,.1],[.6,.6,.1],[.6,.7,.1],[.6,.6,.2]]])
    with pytest.raises(RuntimeError,match="cuts"):
        exterior_mask(v)
