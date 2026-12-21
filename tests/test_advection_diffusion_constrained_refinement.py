"""Independent exact-source and physical field-location checks."""

import numpy as np
import pytest
pytest.importorskip('dolfinx')
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype('float64'):
    pytest.skip('Serial real-valued refinement study',allow_module_level=True)
from tools.verification.advection_diffusion_constrained_refinement import exact_data,Field,compare,manufactured
from tools.verification.advection_diffusion_constrained_building import geometry,rule
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_expanded_source_matches_independent_numerical_flux_divergence():
    p=np.random.default_rng(1933).uniform([.6,.6,.1],[1.4,1.4,.9],size=(30,3))
    _,_,source=exact_data(p)
    divergence=np.zeros(len(p));step=2e-6
    for k in range(3):
        e=np.eye(3)[k]*step
        divergence+=(exact_data(p+e)[1][:,k]-exact_data(p-e)[1][:,k])/(2*step)
    np.testing.assert_allclose(source,divergence,rtol=2e-7,atol=2e-8)
    for p in (np.array([[0.,1.,.5],[2.,1.,.5],[1.,0.,.5],[1.,2.,.5],[1.,1.,2.]]),):
        c,q,s=exact_data(p)
        np.testing.assert_array_equal(c,0.)
        np.testing.assert_array_equal(q,0.)
        np.testing.assert_array_equal(s,0.)


def test_saved_field_evaluation_preserves_affine_concentration_and_flux(tmp_path):
    domain,_=obstacle_mesh(2)
    V=fem.functionspace(domain,('Lagrange',1));points=V.tabulate_dof_coordinates();cells=V.dofmap.list
    m=geometry(points,cells)
    A=np.array([[.3,.2,-.1],[.4,-.2,.7],[-.5,.6,.2]]);b=np.array([.1,.5,-.2])
    q=np.zeros(3*len(m['faces']))
    for f,vertices in enumerate(m['faces']):
        t=m['owners'][f];k=int(np.flatnonzero(m['face_ids'][t]==f)[0])
        q[3*f:3*f+3]=(points[vertices]@A.T+b)@m['normals'][t,k]*m['areas'][t,k]/3
    c=.7+points@np.array([.2,.1,.3])
    path=tmp_path/'affine.npz'
    np.savez(path,points=points,cells=cells,concentration=c,flux=q,flux_ids=m['ids'],basis_coefficients=m['coeff'])
    field=Field(path,2)
    _,lam,_=rule(2)
    samples=np.einsum('qv,tva->tqa',lam,points[cells[:12]]).reshape(-1,3)
    boundary_probes=np.array([[2-1e-8,1.,.5],[3+1e-8,1.,.5],[1e-8,1.,.5],[6-1e-8,1.,.5],[4.,1e-8,.5],[4.,2-1e-8,.5]])
    samples=np.vstack([samples,boundary_probes])
    cv,qv=field.evaluate(samples)
    np.testing.assert_allclose(cv,.7+samples@np.array([.2,.1,.3]),atol=2e-13)
    np.testing.assert_allclose(qv,samples@A.T+b,atol=2e-13)
    # Random nodal and face values distinguish individual native tetrahedra.
    rng=np.random.default_rng(771)
    field.data['concentration']=rng.normal(size=len(points))
    random_q=rng.normal(size=len(q))
    field.qcoeff=np.einsum('tvai,ti->tva',m['coeff'],random_q[m['ids']])
    chosen=rng.choice(len(cells),size=150,replace=False)
    weights=rng.dirichlet(np.ones(4)*2,size=len(chosen))
    probes=np.einsum('tv,tva->ta',weights,points[cells[chosen]])
    internal=np.flatnonzero(m['incidence']==2)[:30]
    probes=np.vstack([probes,points[m['faces'][internal]].mean(axis=1)])
    fast=field.evaluate(probes);reference=field.evaluate(probes,reference=True)
    np.testing.assert_allclose(fast[0],reference[0],atol=1e-12)
    np.testing.assert_allclose(fast[1],reference[1],atol=1e-12)
    r=compare(path,2,path,2,degree=2)
    assert r['concentration_l2_difference']==0.
    assert r['flux_l2_difference']==0.


@pytest.mark.slow
def test_coarse_manufactured_solve_has_independent_accuracy_and_balance(tmp_path):
    r=manufactured(2,tmp_path)
    assert r['passed']
    assert r['concentration_l2_error']==pytest.approx(.09363176752097649,rel=1e-8)
    assert r['flux_l2_error']==pytest.approx(.10612238747136545,rel=1e-8)
    assert r['concentration_l2_error']<.11
    assert r['flux_l2_error']<.12
    assert r['relative_kkt_residual']<1e-10
    assert r['relative_balance_residual']<1e-10


def test_certified_common_refinement_matches_an_analytic_quadratic_integral(tmp_path):
    from tools.verification.advection_diffusion_constrained_refinement import common_refinement_comparison
    paths=[]
    for n in (2,4):
        domain,_=obstacle_mesh(n)
        V=fem.functionspace(domain,('Lagrange',1));points=V.tabulate_dof_coordinates();cells=V.dofmap.list
        m=geometry(points,cells)
        c=np.ones(len(points)) if n==2 else 1+points[:,0]
        q=np.zeros(3*len(m['faces']))
        for f,vertices in enumerate(m['faces']):
            t=m['owners'][f];k=int(np.flatnonzero(m['face_ids'][t]==f)[0])
            q[3*f:3*f+3]=c[vertices]*m['normals'][t,k,0]*m['areas'][t,k]/3
        path=tmp_path/f'affine-n{n}.npz'
        np.savez(path,points=points,cells=cells,concentration=c,flux=q,flux_ids=m['ids'],basis_coefficients=m['coeff'])
        paths.append(path)
    r=common_refinement_comparison(paths[0],2,paths[1],4)
    assert r['all_parent_cells_certified']
    # Integral x^2 over box minus cube is 845/3; integral (1+x)^2 is 1331/3.
    for key in ('concentration_l2_difference','flux_l2_difference'):
        assert r[key]==pytest.approx(np.sqrt(845/3),rel=1e-12)
    for key in ('concentration_relative_l2_difference','flux_relative_l2_difference'):
        assert r[key]==pytest.approx(np.sqrt(845/1331),rel=1e-12)
