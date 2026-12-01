"""Frozen coefficient restriction and physical cross-mesh field checks."""
import numpy as np
import pytest
pytest.importorskip('dolfinx')
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype('float64'):
    pytest.skip('Serial real-valued frozen-wind study',allow_module_level=True)
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_local import refine_core,certify_nesting
from tools.verification.advection_diffusion_constrained_wind_local import Locator,restrict_coefficients,nested_difference,sampled_difference
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_nonlinear_closure_restriction_preserves_piecewise_gradients():
    domain,_=obstacle_mesh(2)
    V=fem.functionspace(domain,('Lagrange',2,(3,)))
    W=fem.functionspace(domain,('Lagrange',1))
    rng=np.random.default_rng(6723)
    u=fem.Function(V);u.x.array[:]=rng.normal(size=len(u.x.array))*.01
    distance=fem.Function(W);distance.interpolate(lambda x:.1+x[2]*.2)
    strain=ufl.sym(ufl.grad(u))
    D=.01+distance**2*ufl.sqrt(2*ufl.inner(strain,strain)+1e-8)/.7
    refined,_,links=refine_core(domain)
    before=u.x.array.copy();before_d=distance.x.array.copy()
    _,_,audit=restrict_coefficients(u,D,refined,links['parent_certified'],domain)
    assert max(audit['maximum_errors'].values())<1e-10
    np.testing.assert_array_equal(u.x.array,before)
    np.testing.assert_array_equal(distance.x.array,before_d)
    with pytest.raises(RuntimeError):
        restrict_coefficients(u,D,refined,np.zeros_like(links['parent_certified']),domain)


def test_nested_affine_difference_has_analytic_norm():
    coarse,_=obstacle_mesh(2);fine,_,links=refine_core(coarse)
    class Affine(Locator):
        def __init__(self,domain,scale):
            super().__init__(domain);self.scale=scale
            self.saved=dict(cells=self.data['cells'],concentration=scale*(1+self.data['points'][:,0]))
            self.q=scale*(1+self.data['vertices'])
        def evaluate(self,p,cells=None):
            return self.scale*(1+p[:,0]),self.scale*(1+p)
    a=Affine(coarse,1.);b=Affine(fine,2.)
    exact=nested_difference(a,b,links['parent_certified'])
    approximate=sampled_difference(a,b,6)
    for key in ('concentration_relative_l2_difference','flux_relative_l2_difference'):
        assert exact[key]==pytest.approx(.5,rel=1e-12)
        assert approximate[key]==pytest.approx(exact[key],rel=1e-12)
    with pytest.raises(RuntimeError):a.locate(np.array([[2.5,1.,.5]]))


def test_uniform_mesh_is_certifiably_nested():
    coarse,_=obstacle_mesh(2);fine,_=obstacle_mesh(4)
    parents,worst,volume=certify_nesting(coarse,fine)
    assert len(parents)==fine.topology.index_map(3).size_local
    assert worst<1e-10 and volume<1e-10


def test_saved_piecewise_fields_match_native_cells(tmp_path):
    from tools.verification.advection_diffusion_constrained_local import mesh_data
    from tools.verification.advection_diffusion_constrained_building import geometry
    from tools.verification.advection_diffusion_constrained_wind_local import SavedField
    domain,_=obstacle_mesh(2);data=mesh_data(domain);g=geometry(data['points'],data['cells'])
    rng=np.random.default_rng(4401);c=rng.normal(size=len(data['points']));q=rng.normal(size=3*len(g['faces']))
    path=tmp_path/'random.npz'
    np.savez(path,points=data['points'],cells=data['cells'],concentration=c,flux=q,basis_coefficients=g['coeff'],flux_ids=g['ids'])
    field=SavedField(domain,path)
    ids=rng.integers(0,len(data['cells']),1000)
    bary=rng.uniform(.05,1.,(len(ids),4));bary/=bary.sum(axis=1)[:,None]
    p=np.einsum('qv,qva->qa',bary,data['vertices'][ids])
    actual_c,actual_q=field.evaluate(p)
    expected_c=np.einsum('qv,qv->q',bary,c[data['cells'][ids]])
    expected_q=np.einsum('qv,qva->qa',bary,field.q[ids])
    np.testing.assert_allclose(actual_c,expected_c,atol=1e-13)
    np.testing.assert_allclose(actual_q,expected_q,atol=1e-11)
