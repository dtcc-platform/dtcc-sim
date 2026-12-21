"""Independent geometry, optimization and manufactured transport checks."""

import numpy as np
import pytest
from scipy import sparse
from tools.verification.advection_diffusion_constrained import assemble,solve_qp,reference


@pytest.mark.parametrize("ordering",["COLAMD","MMD_AT_PLUS_A"])
def test_qp_has_correct_active_bound_signs_and_exact_balance(ordering):
    H=sparse.eye(3,format='csr')
    g=np.array([-1.,3.,0.])
    B=sparse.csr_matrix([[1.,1.,1.]])
    lower=np.array([0.,-np.inf,-np.inf])
    upper=np.array([np.inf,1.,np.inf])
    for start in (None,np.array([-1,1,0])):
        x,_,r=solve_qp(H,g,B,np.array([1.]),lower,upper,initial_active=start,permc_spec=ordering)
        np.testing.assert_allclose(x,[0.,1.,0.],atol=1e-13)
        assert r['relative_kkt_residual']<1e-12
        assert r['relative_balance_residual']<1e-12
        assert r['active_lower']==1 and r['active_upper']==1


def test_invalid_infinite_active_bound_is_rejected():
    with pytest.raises(ValueError,match='finite'):
        solve_qp(sparse.eye(1),np.zeros(1),sparse.csr_matrix([[1.]]),np.zeros(1),
                 np.array([-np.inf]),np.array([np.inf]),initial_active=[-1])


@pytest.mark.parametrize('flux_space',['RT0','BDM1'])
def test_flux_normal_continuity_and_divergence_theorem(flux_space):
    pytest.importorskip('basix')
    points=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    # Include both triangle orientations.
    cells=np.array([[0,1,2],[3,1,2]])
    m=assemble(points,cells,'sharp',True,flux_space=flux_space)
    q=np.random.default_rng(1901).normal(size=m['E'])
    outward=[]
    for t,cell in enumerate(cells):
        p=points[cell]
        Q=m['basis_coefficients'][t]
        coefficients=np.einsum('vai,i->va',Q,q[m['edge_ids'][t]])
        grad=np.linalg.inv(np.c_[np.ones(3),p])[1:,:].T
        div=float(np.einsum('va,va->',coefficients,grad))
        integrated=0.
        values={}
        for i,ends in enumerate(((1,2),(2,0),(0,1))):
            a,b=p[list(ends)]
            normal=np.array([(b-a)[1],-(b-a)[0]])
            if normal@((a+b)/2-p[i])<0:normal=-normal
            # Two-point Gauss is independent of the assembly's triangle rule.
            roots=(.5-1/np.sqrt(12),.5+1/np.sqrt(12))
            edge_values=[]
            for r in roots:
                edge_values.append(((1-r)*coefficients[ends[0]]+r*coefficients[ends[1]])@normal)
            integrated+=np.mean(edge_values)
            values[tuple(sorted(cell[list(ends)]))]=np.array(edge_values)
        np.testing.assert_allclose(integrated,div*m['areas'][t],atol=1e-12)
        np.testing.assert_allclose(integrated,(m['B']@np.r_[np.zeros(m['N']),q])[t],atol=1e-12)
        outward.append(values)
    # Same physical edge endpoints, with opposite outward normals.
    np.testing.assert_allclose(outward[0][(1,2)],-outward[1][(1,2)],atol=1e-12)


@pytest.mark.parametrize('distorted,variable',[(False,False),(True,True)])
@pytest.mark.fenics
@pytest.mark.simulation
def test_affine_concentration_and_flux_are_exact(distorted,variable):
    pytest.importorskip('dolfinx')
    r,_,_,_,_=reference(8,'affine',distorted,variable)
    assert r['l2_error']<1e-10
    assert r['affine_flux_l2_error']<1e-10
    assert r['constitutive_l2_defect']<1e-10
    assert r['sum_absolute_cell_defects_normalized']<1e-10


@pytest.mark.fenics
@pytest.mark.simulation
@pytest.mark.slow
def test_original_signed_source_case_bounds_balance_and_accuracy():
    pytest.importorskip('dolfinx')
    r,_,m,_,_=reference(32,'sharp',True,True)
    assert r['physical_bounds_passed']
    assert r['l2_error']<.002
    assert r['relative_kkt_residual']<1e-10
    assert r['relative_balance_residual']<1e-10
    assert r['sum_absolute_cell_defects_normalized']<1e-8
    assert r['source_quadrature_normalized_error']<1e-8
    assert r['nodal_source_baseline_max_difference']<1e-15
    assert not r['source_modified'] and not r['concentration_clipped']
    assert np.min(m['source_cells'])<0.


@pytest.mark.fenics
@pytest.mark.simulation
def test_coarse_quadrature_error_is_reported_even_when_bounds_pass():
    pytest.importorskip('dolfinx')
    r,_,_,_,_=reference(8,'sharp',True,True)
    assert r['physical_bounds_passed']
    assert r['source_quadrature_normalized_error']>1e-8


@pytest.mark.fenics
@pytest.mark.simulation
def test_cell_sources_match_independent_dolfinx_assembly():
    pytest.importorskip('dolfinx')
    from dolfinx import fem
    import ufl
    from tools.verification.advection_diffusion_well_balanced import prepare
    model,low,_,problem=prepare(8,'sharp',True,True)
    domain=low.function_space.mesh
    Q=fem.functionspace(domain,('DG',0))
    test=ufl.TestFunction(Q)
    dx=ufl.Measure('dx',domain=domain,metadata={'quadrature_degree':6})
    source=fem.assemble_vector(fem.form(problem['source']*test*dx)).array[Q.dofmap.list[:,0]]
    m=assemble(model.points,low.function_space.dofmap.list,'sharp',True)
    np.testing.assert_allclose(m['source_cells'],source,atol=1e-16,rtol=1e-12)
