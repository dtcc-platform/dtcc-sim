"""Data-only P2 mixing-length wind checkpoints with numerical replay audits."""

import hashlib,json
from pathlib import Path
import basix.ufl
import numpy as np
import ufl
from scipy.spatial import cKDTree
from dolfinx import fem,mesh as dm
from mpi4py import MPI
from petsc4py import PETSc
import dolfinx
from dtcc_sim import NavierStokesParameters
from dtcc_sim.advection_diffusion._bounded_kernel import rule
from tools.verification.advection_diffusion_constrained_local import mesh_data


def runtime():
    if MPI.COMM_WORLD.size!=1 or np.dtype(PETSc.ScalarType)!=np.dtype("float64") or not dolfinx.__version__.startswith("0.11."):
        raise RuntimeError("Wind checkpoints require serial real Float64 DOLFINx 0.11")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def match(source,target):
    error,ids=cKDTree(source).query(target)
    if len(source)!=len(target) or len(np.unique(ids))!=len(source) or error.max(initial=0.)>1e-11:
        raise ValueError("Checkpoint nodes must match bijectively")
    return ids


def closure(velocity,potential,params,scale,molecular=.01,schmidt=.7):
    """Rebuild the declared Poisson-potential mixing-length expression."""
    if params.turbulence_model!="mixing_length":
        raise ValueError("Checkpoint replay supports mixing_length only")
    p=ufl.max_value(potential,0.)
    slope=ufl.sqrt(ufl.dot(ufl.grad(potential),ufl.grad(potential)))
    distance=2*p/ufl.max_value(ufl.sqrt(slope**2+2*p)+slope,1e-12*max(scale,1.))
    length=.41*(distance+params.wall_offset)
    if params.mixing_length_limit is not None:
        length=length/(1+length/params.mixing_length_limit)
    strain=ufl.sym(ufl.grad(velocity))
    floor=max(1e-6*params.friction_velocity/(.41*params.wall_offset),1e-10)
    return molecular+length**2*ufl.sqrt(2*ufl.inner(strain,strain)+floor**2)/schmidt


def save(path,domain,markers,velocity,diffusivity,params,*,origin,molecular=.01,schmidt=.7):
    """Store full nodal coefficients and certificate samples without pickle."""
    runtime()
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    coefficients=list(ufl.algorithms.extract_coefficients(diffusivity))
    potential=next((f for f in coefficients if isinstance(f,fem.Function) and f.name=="wall_potential"),None)
    frozen=next((f for f in coefficients if isinstance(f,fem.Function) and f.name=="closure_velocity"),None)
    if potential is None or frozen is None or len(coefficients)!=2:
        raise ValueError("Expected the accepted wall potential and frozen closure velocity")
    for f in (velocity,potential,frozen):
        if f.function_space.ufl_element().degree!=2:
            raise ValueError("Checkpoint requires full continuous P2 coefficients")
    np.testing.assert_array_equal(velocity.x.array,frozen.x.array)
    scale=float(np.ptp(domain.geometry.x,axis=0).max())
    rebuilt=closure(velocity,potential,params,scale,molecular,schmidt)
    ref,_,_=rule(6)
    cells=np.arange(domain.topology.index_map(3).size_local,dtype=np.int32)
    expressions=dict(velocity=velocity,velocity_gradient=ufl.grad(velocity),
        potential=potential,potential_gradient=ufl.grad(potential),diffusivity=diffusivity)
    data=dict(coordinates=domain.geometry.x.copy(),cells=np.asarray(domain.geometry.dofmaps[0]).copy(),
        faces=dm.entities_to_geometry(domain,2,markers.indices),markers=markers.values.copy(),
        velocity_values=velocity.x.array.copy(),velocity_points=velocity.function_space.tabulate_dof_coordinates(),
        potential_values=potential.x.array.copy(),potential_points=potential.function_space.tabulate_dof_coordinates(),
        reference_points=ref)
    for name,expr in expressions.items():
        data["certificate_"+name]=fem.Expression(expr,ref).eval(domain,cells).copy()
    rebuilt_values=fem.Expression(rebuilt,ref).eval(domain,cells)
    error=float(abs(rebuilt_values-data["certificate_diffusivity"]).max())
    if error>1e-10:
        raise ValueError("Declared checkpoint closure does not reproduce accepted diffusivity")
    metadata=dict(schema="dtcc-wind-p2-mixing-v1",params=params.model_dump(mode="json"),origin=list(origin),
        scalar="float64",molecular=molecular,schmidt=schmidt,scale=scale,closure_rebuild_error=error,
        velocity_sha256=digest(data["velocity_values"]),potential_sha256=digest(data["potential_values"]),
        note="Full continuous P2 coefficients; potential is Poisson phi, not wall distance")
    data["metadata"]=np.array(json.dumps(metadata))
    np.savez_compressed(path,**data)
    return metadata


def load(path):
    """Reconstruct the mesh/fields and check value, gradient and closure samples."""
    runtime()
    with np.load(path,allow_pickle=False) as a:
        state={k:a[k].copy() for k in a.files}
    meta=json.loads(str(state["metadata"]))
    if np.asarray(meta["origin"]).shape!=(3,) or not np.isfinite(meta["origin"]).all():
        raise ValueError("Checkpoint origin must contain three finite values")
    if meta["schema"]!="dtcc-wind-p2-mixing-v1" or meta["scalar"]!="float64":
        raise ValueError("Unsupported wind checkpoint")
    if digest(state["velocity_values"])!=meta["velocity_sha256"] or digest(state["potential_values"])!=meta["potential_sha256"]:
        raise ValueError("Checkpoint coefficient hash mismatch")
    coordinate_element=basix.ufl.element("Lagrange","tetrahedron",1,shape=(3,))
    domain=dm.create_mesh(MPI.COMM_WORLD,state["cells"].astype(np.int64),ufl.Mesh(coordinate_element),state["coordinates"])
    geometry_to_saved=match(state["coordinates"],domain.geometry.x)
    raw=np.asarray(domain.geometry.dofmaps[0])
    lookup={tuple(sorted(cell)):i for i,cell in enumerate(state["cells"])}
    parent=np.array([lookup[tuple(sorted(cell))] for cell in geometry_to_saved[raw]],dtype=np.int32)
    inverse=np.argsort(parent)
    def restore(label,shape):
        V=fem.functionspace(domain,("Lagrange",2,shape)) if shape else fem.functionspace(domain,("Lagrange",2))
        f=fem.Function(V,name="closure_velocity" if shape else "wall_potential")
        ids=match(state[label+"_points"],V.tabulate_dof_coordinates())
        f.x.array[:]=state[label+"_values"].reshape(len(ids),-1)[ids].ravel()
        return f
    velocity=restore("velocity",(3,))
    potential=restore("potential",())
    params=NavierStokesParameters.model_validate(meta["params"])
    D=closure(velocity,potential,params,meta["scale"],meta["molecular"],meta["schmidt"])
    domain.topology.create_connectivity(2,3)
    exterior=dm.exterior_facet_indices(domain.topology)
    faces=geometry_to_saved[dm.entities_to_geometry(domain,2,exterior)]
    tags={tuple(sorted(face)):int(value) for face,value in zip(state["faces"],state["markers"])}
    if len(exterior)!=len(tags):
        raise ValueError("Checkpoint boundary changed")
    values=np.array([tags[tuple(sorted(face))] for face in faces],dtype=np.int32)
    order=np.argsort(exterior)
    markers=dm.meshtags(domain,2,exterior[order],values[order])
    ref=state["reference_points"];lam=np.c_[1-ref.sum(axis=1),ref]
    permutations=np.array([[int(np.flatnonzero(geometry_to_saved[raw[inverse[t]]]==v)[0]) for v in cell]
                           for t,cell in enumerate(state["cells"])])
    groups=np.unique(permutations,axis=0)
    expressions=dict(velocity=velocity,velocity_gradient=ufl.grad(velocity),
        potential=potential,potential_gradient=ufl.grad(potential),diffusivity=D)
    errors={name:0. for name in expressions}
    for permutation in groups:
        old_cells=np.flatnonzero(np.all(permutations==permutation,axis=1))
        target_lam=np.zeros_like(lam);target_lam[:,permutation]=lam
        for name,expr in expressions.items():
            values=fem.Expression(expr,target_lam[:,1:]).eval(domain,inverse[old_cells].astype(np.int32))
            errors[name]=max(errors[name],float(abs(values-state["certificate_"+name][old_cells]).max()))
    if max(errors.values())>1e-10:
        raise ValueError(f"Checkpoint replay changed coefficients: {errors}")
    return domain,markers,velocity,D,params,dict(metadata=meta,maximum_replay_errors=errors,
        original_cell_for_loaded=parent,passed=True)


def geometric_tags(parent_domain,parent_tags,child,parent):
    """Recover exterior tags from certified physical coarse boundary triangles."""
    old=mesh_data(parent_domain);new=mesh_data(child)
    V=fem.functionspace(parent_domain,("Lagrange",1))
    face_tags={tuple(sorted(fem.locate_dofs_topological(V,2,np.array([f],dtype=np.int32)))):int(tag)
               for f,tag in zip(parent_tags.indices,parent_tags.values)}
    child.topology.create_entities(2);child.topology.create_connectivity(2,3)
    exterior=dm.exterior_facet_indices(child.topology)
    W=fem.functionspace(child,("Lagrange",1))
    inverse=np.linalg.inv(np.concatenate([np.ones(old["vertices"].shape[:2]+(1,)),old["vertices"]],axis=2))
    values=[]
    for f in exterior:
        owner=int(child.topology.connectivity(2,3).links(int(f))[0])
        nodes=fem.locate_dofs_topological(W,2,np.array([f],dtype=np.int32))
        pts=new["points"][nodes];p=int(parent[owner])
        bary=np.c_[np.ones(3),pts]@inverse[p]
        zeros=np.flatnonzero(abs(bary).max(axis=0)<1e-10)
        if len(zeros)!=1:
            raise ValueError("Refined exterior is not a certified original boundary")
        key=tuple(sorted(np.delete(old["cells"][p],zeros[0])))
        if key not in face_tags:
            raise ValueError("Refinement introduced an artificial exterior")
        values.append(face_tags[key])
    order=np.argsort(exterior)
    return dm.meshtags(child,2,exterior[order],np.asarray(values,dtype=np.int32)[order])
