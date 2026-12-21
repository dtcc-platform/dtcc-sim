"""Coarse-only constitutive scores with known constant residual integrals."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_residual_refinement import residual_scores
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def inputs():
    return dict(q=np.zeros((1,1,3)),beta=np.zeros((1,1,3)),c=np.ones((1,1)),
        gradient=np.zeros((1,3)),D=np.full((1,1),2.),volumes=np.array([1./6]),
        weights=np.array([1./6]),diameters=np.array([1.]))


def test_zero_constitutive_residual_has_zero_score():
    a=inputs();a["beta"][:]=3.;a["gradient"][:]=1.;a["q"][:]=1.
    np.testing.assert_array_equal(residual_scores(**a),[0.])


def test_constant_residual_weighting_and_mesh_size_scaling():
    a=inputs();a["q"][0,0,0]=1.
    assert residual_scores(**a)[0]==pytest.approx(1./12)
    a["diameters"]*=2
    assert residual_scores(**a)[0]==pytest.approx(1./3)


def test_emission_scale_preserves_relative_marking_scores():
    a=inputs();a["q"][0,0,0]=1.;first=residual_scores(**a)
    a["q"]*=10;a["c"]*=10;a["gradient"]*=10
    np.testing.assert_allclose(residual_scores(**a),100*first)


@pytest.mark.parametrize("key,value",[("D",0.),("D",-1.),("q",float("nan")),("q",float("inf")),("volumes",0.)])
def test_invalid_residual_inputs_are_rejected(key,value):
    a=inputs();a[key][:]=value
    with pytest.raises(ValueError):
        residual_scores(**a)
