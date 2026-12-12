"""Independent tetrahedral flux geometry and computed-coefficient assembly checks."""

import numpy as np
import pytest
pytest.importorskip('dolfinx')
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype('float64'):
    pytest.skip('Serial real-valued mixed reference',allow_module_level=True)

from tools.verification.advection_diffusion_constrained_building import geometry,assemble,rule,source_values
from tools.verification.advection_diffusion_obstacle import obstacle_mesh,integral
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_tetrahedral_normal_continuity_and_divergence_theorem():
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
    cells=np.array([[0,1,2,3],[4,1,3,2]])
    m=geometry(points,cells)
    rng=np.random.default_rng(1725)
    q=rng.normal(size=3*len(m['faces']))
    coefficients=np.einsum('tvai,ti->tva',m['coeff'],q[m['ids']])
    div=np.einsum('tva,tva->t',coefficients,m['gradients'])
    balance=(m['signs']*q[m['ids']]).sum(axis=1)
    np.testing.assert_allclose(div*m['volumes'],balance,atol=1e-12)
    shared=int(np.flatnonzero(m['incidence']==2)[0])
    traces=[]
    for t in range(2):
        face=int(np.flatnonzero(m['face_ids'][t]==shared)[0])
        vertices=m['faces'][shared]
        local=[int(np.flatnonzero(cells[t]==v)[0]) for v in vertices]
        traces.append(coefficients[t,local]@m['normals'][t,face])
    np.testing.assert_allclose(traces[0],-traces[1],atol=1e-12)


def test_bdm1_exactly_reproduces_an_arbitrary_affine_vector_field():
    points=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[1.,1.,1.]])
    cells=np.array([[0,1,2,3],[4,1,3,2]])
    m=geometry(points,cells)
    A=np.array([[.3,.2,-.1],[.4,-.2,.7],[-.5,.6,.2]])
    b=np.array([.1,.5,-.2])
    q=np.zeros(3*len(m['faces']))
    for f,vertices in enumerate(m['faces']):
        t=m['owners'][f];k=int(np.flatnonzero(m['face_ids'][t]==f)[0])
        q[3*f:3*f+3]=(points[vertices]@A.T+b)@m['normals'][t,k]*m['areas'][t,k]/3
    coefficients=np.einsum('tvai,ti->tva',m['coeff'],q[m['ids']])
    np.testing.assert_allclose(coefficients,points[cells]@A.T+b,atol=1e-13)
    np.testing.assert_allclose(np.einsum('tva,tva->t',coefficients,m['gradients']),np.trace(A),atol=1e-12)


def test_full_quadratic_wind_enters_objective_and_outlet_moments():
    domain,_=obstacle_mesh(2)
    W=fem.functionspace(domain,('Lagrange',2,(3,)))
    x=ufl.SpatialCoordinate(domain)
    expr=ufl.as_vector((1+.2*x[1]**2,.1*x[0]*x[2],.1*x[0]*x[1]))
    velocity=fem.Function(W);velocity.interpolate(fem.Expression(expr,W.element.interpolation_points))
    original=velocity.x.array.copy()
    D=fem.Constant(domain,.2)
    m=assemble(domain,velocity,D,degree=6)
    _,lam,_=rule(6)
    physical=np.einsum('qv,tva->tqa',lam,m['points'][m['cells']])
    expected=np.stack([1+.2*physical[:,:,1]**2,.1*physical[:,:,0]*physical[:,:,2],.1*physical[:,:,0]*physical[:,:,1]],axis=2)
    np.testing.assert_allclose(m['wind_samples'],expected,atol=2e-14)
    z=np.r_[np.ones(m['N']),np.zeros(len(m['g'])-m['N'])]
    energy=z@(m['H']@z)
    dx=ufl.Measure('dx',domain=domain,metadata={'quadrature_degree':6})
    independent=integral(domain,ufl.dot(expr,expr)/D*dx)
    assert abs(energy-independent)/independent<1e-12
    np.testing.assert_array_equal(velocity.x.array,original)
    # Zero diffusive outlet flux means the nonzero advective trace is retained.
    assert np.linalg.norm(m['outlet']@z)>0.


def test_analytic_source_normalization_matches_independent_volume_quadrature():
    domain,_=obstacle_mesh(2)
    V=fem.functionspace(domain,('Lagrange',1));points=V.tabulate_dof_coordinates();cells=V.dofmap.list
    m=geometry(points,cells)
    _,lam,w=rule(18)
    total=sum(w@source_values(lam@points[cell])*6*m['volumes'][t] for t,cell in enumerate(cells))
    assert abs(total-1.)<1e-10


def test_mumps_solves_the_bounded_conservative_qp_without_relaxation():
    from scipy import sparse
    from tools.verification.advection_diffusion_constrained import solve_qp
    from tools.verification.advection_diffusion_constrained_building import mumps_solve
    H=sparse.eye(3,format='csr');B=sparse.csr_matrix([[1.,1.,1.]])
    z,_,r=solve_qp(H,np.array([-1.,3.,0.]),B,np.array([1.]),
        np.array([0.,-np.inf,-np.inf]),np.array([np.inf,1.,np.inf]),linear_solve=mumps_solve)
    np.testing.assert_allclose(z,[0.,1.,0.],atol=1e-13)
    assert r['relative_kkt_residual']<1e-12
    assert r['relative_balance_residual']<1e-12


def test_collapsed_wind_checkpoint_preserves_the_physical_quadratic_field():
    import basix.ufl
    from tools.verification.advection_diffusion_constrained_building import restore_velocity,samples
    domain,_=obstacle_mesh(2)
    ve=basix.ufl.element('Lagrange',domain.basix_cell(),2,shape=(3,))
    pe=basix.ufl.element('Lagrange',domain.basix_cell(),1)
    mixed=fem.functionspace(domain,basix.ufl.mixed_element([ve,pe]))
    V,_=mixed.sub(0).collapse()
    velocity=fem.Function(V)
    x=ufl.SpatialCoordinate(domain)
    expr=ufl.as_vector((1+.2*x[1]**2,.1*x[0]*x[2],.1*x[0]*x[1]))
    velocity.interpolate(fem.Expression(expr,V.element.interpolation_points))
    saved=dict(coordinates=domain.geometry.x.copy(),velocity_coefficients=velocity.x.array.copy(),
        velocity_dof_coordinates=V.tabulate_dof_coordinates(),velocity_cell_dofs=V.dofmap.list)
    restored=restore_velocity(domain,saved)
    xref,_,_=rule(6)
    values=samples(restored,domain,xref)
    np.testing.assert_allclose(values,samples(expr,domain,xref),atol=2e-14)
    np.testing.assert_array_equal(restored.x.array,velocity.x.array)
