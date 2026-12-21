"""Higher-order checkpoint replay and certified nested physical tags."""
import json
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from dolfinx import fem,mesh as dm
from mpi4py import MPI
from petsc4py import PETSc
from dtcc_sim import NavierStokesParameters
from tools.verification.dispersion_wind_state import save,load,closure,geometric_tags
from tools.verification.advection_diffusion_constrained_local import certify_nesting
if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype("float64"):
    pytest.skip("Serial real wind replay",allow_module_level=True)
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def setup():
    d=dm.create_unit_cube(MPI.COMM_WORLD,2,2,2)
    d.topology.create_connectivity(2,3)
    exterior=dm.exterior_facet_indices(d.topology)
    mid=dm.compute_midpoints(d,2,exterior)
    values=np.where(np.isclose(mid[:,0],0),10,np.where(np.isclose(mid[:,0],1),20,30)).astype(np.int32)
    tags=dm.meshtags(d,2,exterior,values)
    V=fem.functionspace(d,("Lagrange",2,(3,)))
    u=fem.Function(V,name="closure_velocity")
    u.interpolate(lambda x:np.vstack((x[0]**2+.2*x[1],x[1]**2+.1*x[2],.3*x[2]**2)))
    P=fem.functionspace(d,("Lagrange",2));p=fem.Function(P,name="wall_potential")
    p.interpolate(lambda x:1+.2*x[0]**2+.1*x[1])
    params=NavierStokesParameters(turbulence_model="mixing_length",inlet_profile="log_law")
    return d,tags,u,p,params


def test_full_quadratic_fields_gradients_and_closure_survive_replay(tmp_path):
    d,tags,u,p,params=setup()
    path=tmp_path/"state.npz"
    save(path,d,tags,u,closure(u,p,params,1.),params,origin=(319845.,6397785.,20.))
    u.x.array[:]=0;p.x.array[:]=0
    restored=load(path)
    assert restored[-1]["passed"]
    assert max(restored[-1]["maximum_replay_errors"].values())<1e-12
    assert restored[-1]["metadata"]["origin"]==[319845.,6397785.,20.]
    assert restored[2].function_space.ufl_element().degree==2
    points=restored[2].function_space.tabulate_dof_coordinates()
    expected=np.column_stack((points[:,0]**2+.2*points[:,1],points[:,1]**2+.1*points[:,2],.3*points[:,2]**2))
    np.testing.assert_allclose(restored[2].x.array.reshape(-1,3),expected,atol=1e-13)


@pytest.mark.parametrize("field",["velocity_values","potential_values"])
def test_corrupted_coefficient_hash_is_rejected(tmp_path,field):
    d,tags,u,p,params=setup();path=tmp_path/"state.npz"
    save(path,d,tags,u,closure(u,p,params,1.),params,origin=(0.,0.,0.))
    with np.load(path,allow_pickle=False) as a:data={k:a[k].copy() for k in a.files}
    data[field][0]+=1
    np.savez_compressed(path,**data)
    with pytest.raises(ValueError,match="hash mismatch"):
        load(path)


def areas(domain,tags):
    faces=dm.entities_to_geometry(domain,2,tags.indices)
    p=domain.geometry.x[faces]
    a=np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)/2
    return {int(t):float(a[tags.values==t].sum()) for t in np.unique(tags.values)}


def test_geometric_tags_preserve_exterior_area_without_reported_parents():
    d,tags,u,p,params=setup()
    d.topology.create_entities(1);d.topology.create_connectivity(3,1)
    edges=dm.compute_incident_entities(d.topology,np.array([0],dtype=np.int32),3,1)
    fine,_,_=dm.refine(d,edges,option=dm.RefinementOption.parent_cell_and_facet)
    parent,worst,volume=certify_nesting(d,fine)
    recovered=geometric_tags(d,tags,fine,parent)
    assert len(recovered.indices)==len(dm.exterior_facet_indices(fine.topology))
    for tag,area in areas(d,tags).items():
        assert areas(fine,recovered)[tag]==pytest.approx(area,abs=1e-12)
    assert worst<1e-10 and volume<1e-10


def test_locator_handles_roundoff_at_boundary_and_rejects_outside():
    from tools.verification.advection_diffusion_constrained_wind_local import Locator
    d=dm.create_unit_cube(MPI.COMM_WORLD,1,1,1)
    locator=Locator(d)
    points=np.array([[np.nextafter(0.,-1.),.5,.5],[np.nextafter(1.,2.),.5,.5]])
    assert len(locator.locate(points))==2
    with pytest.raises(RuntimeError,match="outside physical"):
        locator.locate(np.array([[1.+1e-6,.5,.5]]))


def test_exact_effects_keep_cancelling_cross_term():
    from tools.verification.dispersion_city_separation import effects,inner
    vertices=np.array([[0.,1.,0.,0.]])
    volume=np.array([1./6])
    assert inner(vertices,vertices,volume)==pytest.approx(1./60)
    base=np.ones((1,4));frozen=2*base;new=1.5*base
    report=effects(base,frozen,new,volume)
    assert report["transport_relative_l2"]==pytest.approx(1.)
    assert report["wind_and_closure_relative_l2"]==pytest.approx(.5)
    assert report["total_relative_l2"]==pytest.approx(.5)
    assert report["cross_cosine"]==pytest.approx(-1.)
    assert report["squared_norm_decomposition_relative_defect"]<1e-14
    assert not report["additive_percentages"]


@pytest.mark.parametrize("tolerance",[-1.,float("nan"),float("inf")])
def test_transfer_rejects_invalid_relative_tolerances(tolerance):
    from tools.verification.advection_diffusion_constrained_wake import restrict_mixing
    with pytest.raises(ValueError,match="finite and nonnegative"):
        restrict_mixing(None,None,None,None,None,None,relative_tolerance=tolerance)


def test_replay_survives_node_and_cell_renumbering(tmp_path):
    d,tags,u,p,params=setup();path=tmp_path/"renumbered.npz"
    save(path,d,tags,u,closure(u,p,params,1.),params,origin=(0.,0.,0.))
    with np.load(path,allow_pickle=False) as archive:
        data={k:archive[k].copy() for k in archive.files}
    permutation=np.arange(len(data["coordinates"]))[::-1]
    inverse=np.argsort(permutation)
    data["coordinates"]=data["coordinates"][permutation]
    data["cells"]=inverse[data["cells"][::-1]]
    data["faces"]=inverse[data["faces"]]
    for key in data:
        if key.startswith("certificate_"):
            data[key]=data[key][::-1]
    np.savez_compressed(path,**data)
    replay=load(path)[-1]
    assert replay["passed"]
    assert max(replay["maximum_replay_errors"].values())<1e-12
