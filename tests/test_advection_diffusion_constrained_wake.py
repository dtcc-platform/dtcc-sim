"""Independent mixing formula and frozen polynomial restriction checks."""
import numpy as np
import pytest
pytest.importorskip('dolfinx')
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
import ufl
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype('float64'):
    pytest.skip('Serial real-valued wake verification',allow_module_level=True)
from dtcc_sim import NavierStokesParameters
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_local import refine_marked,refine_core,certify_nesting,statistics
from tools.verification.advection_diffusion_constrained_wind_local import restrict_coefficients
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing,wake_mesh,mixing_formula,wall_distance_formula,exact_gradient
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def problem(domain,limit=None):
    V=fem.functionspace(domain,('Lagrange',2,(3,)))
    W=fem.functionspace(domain,('Lagrange',2))
    u=fem.Function(V);u.x.array[:]=np.random.default_rng(7462).normal(size=len(u.x.array))*.01
    wall=fem.Function(W);wall.interpolate(lambda x:.1+.2*x[2]+.03*x[0]**2)
    p=NavierStokesParameters(nu=.5,turbulence_model='mixing_length',inlet_profile='log_law',wall_model='log_law',side_top_boundary='slip',wall_function_height=.1,z0=.05,wind_speed=1.,u_ref_height=1.,mixing_length_limit=limit)
    potential=ufl.max_value(wall,0.)
    slope=ufl.sqrt(ufl.dot(ufl.grad(wall),ufl.grad(wall)))
    distance=2*potential/ufl.max_value(ufl.sqrt(slope**2+2*potential)+slope,6e-12)
    length=.41*(distance+p.wall_offset)
    if limit is not None:length=length/(1+length/limit)
    floor=max(1e-6*p.friction_velocity/(.41*p.wall_offset),1e-10)
    strain=ufl.sym(ufl.grad(u))
    D=.01+length**2*ufl.sqrt(2*ufl.inner(strain,strain)+floor**2)/.7
    return u,wall,D,p


def test_fast_restriction_matches_original_per_map_audit():
    domain,_=obstacle_mesh(2);u,wall,D,p=problem(domain)
    refined,_,links=refine_marked(domain,np.array([0,100],dtype=np.int32))
    original_u=u.x.array.copy();original_wall=wall.x.array.copy()
    fast_u,_,fast=restrict_mixing(u,D,refined,links['parent_certified'],domain,p)
    old_u,_,old=restrict_coefficients(u,D,refined,links['parent_certified'],domain)
    np.testing.assert_array_equal(fast_u.x.array,old_u.x.array)
    assert max(fast['maximum_errors'].values())<1e-10
    assert max(old['maximum_errors'].values())<1e-10
    np.testing.assert_array_equal(u.x.array,original_u)
    np.testing.assert_array_equal(wall.x.array,original_wall)
    with pytest.raises(RuntimeError):
        restrict_mixing(u,D,refined,np.zeros_like(links['parent_certified']),domain,p)


def test_blackadar_closure_uses_exact_piecewise_gradient():
    domain,_=obstacle_mesh(2);u,_,D,p=problem(domain,limit=.4)
    cells=np.arange(domain.topology.index_map(3).size_local,dtype=np.int32)
    _,_,audit=restrict_mixing(u,D,domain,cells,domain,p)
    assert audit['maximum_errors']['native_closure_formula']<1e-12
    assert max(audit['maximum_errors'].values())<1e-10
    grad=exact_gradient(u)
    assert grad.function_space.ufl_element().discontinuous
    assert grad.function_space.ufl_element().degree==1


def test_wake_mesh_preserves_physical_boundaries():
    domain,_=obstacle_mesh(2);source,_,_=refine_core(domain)
    refined,audit,_=wake_mesh(source);d=statistics(refined)
    assert audit['geometric_parents_certified']
    assert audit['maximum_parent_volume_relative_error']<1e-10
    assert d['fluid_volume']==pytest.approx(23.)
    assert d['total_exterior_area']==pytest.approx(60.)
    assert d['building_area']==pytest.approx(5.)
    assert d['artificial_exterior_facets']==0


def test_factor_three_uniform_mesh_has_certified_parents():
    coarse,_=obstacle_mesh(2);fine,_=obstacle_mesh(6)
    parents,worst,volume=certify_nesting(coarse,fine)
    assert len(parents)==fine.topology.index_map(3).size_local
    assert worst<1e-10 and volume<1e-10


def test_poisson_distance_formula_preserves_zero_potential_and_floor():
    potential=np.array([-1e-15,0.,.5])
    gradients=np.array([[0.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
    actual=wall_distance_formula(potential,gradients,6.)
    np.testing.assert_allclose(actual,[0.,0.,1/(np.sqrt(2)+1)],atol=1e-15)
