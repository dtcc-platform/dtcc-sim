"""Two-factor attribution preserves interactions and audits affine integrals."""
import numpy as np
import pytest
from tools.verification.dispersion_factor_effects import factorial_effects


def test_additive_scalar_changes_have_zero_interaction():
    a=np.ones((2,4));v=np.full_like(a,.2);m=np.full_like(a,.3)
    r=factorial_effects(a,a+v,a+m,a+v+m,np.array([1.,2.]))
    z=r["relative_l2_changes"]
    assert z["velocity_at_original_mixing"]==pytest.approx(.2)
    assert z["mixing_at_original_velocity"]==pytest.approx(.3)
    assert z["combined"]==pytest.approx(.5)
    assert z["interaction"]<1e-14
    assert r["independent_cubature_maximum_relative_disagreement"]<1e-12
    assert not r["additive_norm_percentages"]


def test_interaction_and_symmetric_attribution_for_vector_fields():
    a=np.ones((1,4,3));v=np.zeros_like(a);m=np.zeros_like(a)
    v[:,:,0]=.2;m[:,:,1]=.3;i=np.zeros_like(a);i[:,:,2]=.4
    r=factorial_effects(a,a+v,a+m,a+v+m+i,np.array([1.]))
    z=r["relative_l2_changes"]
    assert z["interaction"]==pytest.approx(.4/np.sqrt(3))
    assert z["symmetric_velocity"]==pytest.approx(np.sqrt(.2**2+.2**2)/np.sqrt(3))
    assert z["symmetric_mixing"]==pytest.approx(np.sqrt(.3**2+.2**2)/np.sqrt(3))
    assert r["decomposition_field_relative_defect"]<1e-14


def test_nonconstant_affine_fields_agree_with_independent_cubature():
    rng=np.random.default_rng(42);a=rng.random((5,4));v=rng.normal(size=a.shape)*.1
    m=rng.normal(size=a.shape)*.1;i=rng.normal(size=a.shape)*.01
    r=factorial_effects(a,a+v,a+m,a+v+m+i,np.arange(1.,6.))
    assert r["independent_cubature_maximum_relative_disagreement"]<1e-12
    assert r["squared_norm_identity_relative_defect"]<1e-12


@pytest.mark.parametrize("bad",["zero_reference","negative_volume","nan","shape"])
def test_invalid_inputs_are_rejected(bad):
    a=np.ones((1,4));b=a.copy();v=np.ones(1)
    if bad=="zero_reference":a*=0
    elif bad=="negative_volume":v*=-1
    elif bad=="nan":b[0,0]=np.nan
    else:b=np.ones((1,3))
    with pytest.raises(ValueError):factorial_effects(a,b,a,a,v)
