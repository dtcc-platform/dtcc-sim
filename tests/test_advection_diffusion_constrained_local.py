"""Local refinement geometry and independent exact-exterior error integration."""

import numpy as np
import pytest
pytest.importorskip('dolfinx')
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype('float64'):
    pytest.skip('Serial real-valued local refinement',allow_module_level=True)
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_building import geometry
from tools.verification.advection_diffusion_constrained_refinement import audit_reference_solution
from tools.verification import advection_diffusion_constrained_local as local
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_local_refinement_uses_certified_geometric_parents(monkeypatch):
    domain,_=obstacle_mesh(2)
    before=local.statistics(domain)
    original=local.mesh.refine
    def mismatched_numbering(*args,**kwargs):
        refined,parent,facets=original(*args,**kwargs)
        return refined,np.zeros_like(parent),facets
    monkeypatch.setattr(local.mesh,'refine',mismatched_numbering)
    refined,audit,links=local.refine_core(domain)
    after=local.statistics(refined)
    assert audit['geometric_parents_certified']
    assert not audit['reported_parent_ids_used']
    assert audit['reported_parent_id_mismatch_count']>0
    assert audit['parent_containment_violation']<1e-10
    assert audit['maximum_parent_volume_relative_error']<1e-10
    assert after['cells']>before['cells']
    assert after['core_max_edge']<before['core_max_edge']
    assert after['global_max_edge']==pytest.approx(before['global_max_edge'])
    assert after['fluid_volume']==pytest.approx(23.)
    assert after['core_volume']==pytest.approx(1.)
    assert after['total_exterior_area']==pytest.approx(60.)
    assert after['building_area']==pytest.approx(5.)
    assert after['artificial_exterior_facets']==0
    assert len(links['parent_certified'])==after['cells']
    data=local.mesh_data(refined)
    assert local.exact_exterior_error(data,np.ones(len(data['points'])))**2==pytest.approx(22.,rel=1e-12)


def test_exact_exterior_mass_formula_matches_full_error_quadrature():
    domain,_=obstacle_mesh(2)
    V=fem.functionspace(domain,('Lagrange',1))
    points=V.tabulate_dof_coordinates();cells=V.dofmap.list
    g=geometry(points,cells)
    model=dict(points=points,cells=cells,geometry=g)
    rng=np.random.default_rng(2823)
    c=rng.normal(size=len(points));q=rng.normal(size=3*len(g['faces']))
    source_c=c.copy();source_q=q.copy()
    full=audit_reference_solution(model,c,q,False)
    fast=audit_reference_solution(model,c,q,True)
    for key in ('concentration_squared_error','flux_squared_error','bbox_exterior_concentration_squared_error','source_l1'):
        assert fast[key]==pytest.approx(full[key],rel=1e-11,abs=1e-11)
    np.testing.assert_allclose(fast['source_audit'],full['source_audit'],atol=1e-14,rtol=1e-12)
    assert 0<fast['analytic_exterior_cells']<len(cells)
    np.testing.assert_array_equal(c,source_c);np.testing.assert_array_equal(q,source_q)
