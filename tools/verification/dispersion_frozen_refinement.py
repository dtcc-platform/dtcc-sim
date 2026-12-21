"""Additional source/plume transport refinement with the original city wind fixed."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
import numpy as np
import basix.ufl
import ufl
from dolfinx import mesh as dm
from mpi4py import MPI
from dtcc_core.datasets import load_model_package
from dtcc_sim.coordinates import MeshCoordinateFrame
from dtcc_sim._flow.solver import classify_lateral_faces,categorize_boundary,infer_num_buildings
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary
from dtcc_sim.advection_diffusion.emissions import EmissionInventory
from dtcc_sim.advection_diffusion._bounded_kernel import geometry
from tools.verification.dispersion_wind_state import load,match,geometric_tags
from tools.verification.dispersion_city_separation import state,area_by_tag,inner
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing

REFERENCE=Path("output/verification/dispersion-separation")
SOURCE=Path("output/verification/dispersion-city/point-scenario.json")


def read(path):
    with np.load(path,allow_pickle=False) as a:
        return {k:a[k].copy() for k in a.files}


def create(points,cells):
    return dm.create_mesh(MPI.COMM_WORLD,cells.astype(np.int64),
        ufl.Mesh(basix.ufl.element("Lagrange","tetrahedron",1,shape=(3,))),points)


def cell_mapping(saved,domain):
    data=mesh_data(domain)
    ids=match(saved["points"],data["points"])
    lookup={tuple(sorted(cell)):i for i,cell in enumerate(saved["cells"])}
    mapping=np.array([lookup[tuple(sorted(cell))] for cell in ids[data["cells"]]],dtype=np.int32)
    if len(np.unique(mapping))!=len(mapping):
        raise RuntimeError("Saved scalar cell mapping is not bijective")
    return ids,mapping


def prepare(output):
    output.mkdir(parents=True,exist_ok=True)
    old=read(REFERENCE/"geometry.npz")
    previous=create(old["refined_coordinates"],old["refined_cells"])
    saved=read(REFERENCE/"frozen_wind-state.npz")
    data=mesh_data(previous)
    ids,_=cell_mapping(saved,previous)
    c=saved["concentration"][ids]
    g=geometry(data["points"],data["cells"])
    gradient=np.einsum("tv,tva->ta",c[data["cells"]],g["gradients"])
    diameter=np.max(np.stack([np.linalg.norm(data["vertices"][:,i]-data["vertices"][:,j],axis=1)
        for i in range(4) for j in range(i)],axis=1),axis=1)
    score=data["volumes"]*diameter**2*np.sum(gradient**2,axis=1)
    order=np.argsort(score)[::-1]
    marked=order[:np.searchsorted(np.cumsum(score[order]),.5*score.sum())+1]
    base=read(REFERENCE/"base-state.npz")
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-base["origin"]
    near=np.flatnonzero(np.linalg.norm(data["vertices"].mean(axis=1)-center,axis=1)<=40.)
    marked=np.unique(np.r_[marked,near]).astype(np.int32)
    previous.topology.create_entities(1);previous.topology.create_connectivity(3,1)
    edges=dm.compute_incident_entities(previous.topology,marked,3,1)
    child,reported,_=dm.refine(previous,edges,option=dm.RefinementOption.parent_cell_and_facet)
    parent,worst,volume=certify_nesting(previous,child)
    np.savez_compressed(output/"geometry.npz",coordinates=child.geometry.x,
        cells=np.asarray(child.geometry.dofmaps[0]),marked=marked,edges=edges)
    report=dict(previous_cells=len(data["cells"]),new_cells=len(parent),marked_cells=len(marked),
        source_region_marked_cells=len(near),containment_violation=worst,
        parent_volume_relative_error=volume,reported_parent_mismatch=int(np.count_nonzero(parent!=reported)),
        previous_state_sha256=hashlib.sha256((REFERENCE/"frozen_wind-state.npz").read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        selection="40 m source-centroid neighbourhood plus 50% of volume*h^2*|grad c|^2 from the accepted preceding frozen-wind concentration; controlled marking, not a certified estimator")
    (output/"preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Prepared",json.dumps(report),flush=True)


def traces(saved,vertices,parent):
    old=saved["points"][saved["cells"][parent]]
    xi=np.linalg.solve((old[:,1:]-old[:,:1]).transpose(0,2,1),
        (vertices-old[:,:1]).transpose(0,2,1)).transpose(0,2,1)
    bary=np.concatenate([1-xi.sum(axis=2,keepdims=True),xi],axis=2)
    if bary.min()<-1e-10 or bary.max()>1+1e-10:
        raise RuntimeError("Saved field is outside its certified parent")
    c=np.einsum("tvi,ti->tv",bary,saved["concentration"][saved["cells"][parent]])
    q=np.einsum("tvai,ti->tva",saved["basis_coefficients"],saved["flux"][saved["flux_ids"]])
    return c,np.einsum("tvi,tia->tva",bary,q[parent])


def changes(base,previous,new,volumes):
    norm=lambda x:np.sqrt(inner(x,x,volumes))
    reference=norm(base)
    first=norm(previous-base);second=norm(new-previous)
    a=(5+3*np.sqrt(5))/20;b=(5-np.sqrt(5))/20
    lam=np.full((4,4),b);np.fill_diagonal(lam,a)
    def cubature(x):
        values=np.einsum("qv,tv...->tq...",lam,x)
        squared=values*values
        if squared.ndim==3:squared=squared.sum(axis=2)
        return np.sqrt(np.sum(volumes[:,None]*squared/4))
    vectors=[base,previous-base,new-previous,new-base]
    disagreement=max(abs(norm(x)-cubature(x))/max(norm(x),1e-300) for x in vectors)
    if not np.isfinite(disagreement) or disagreement>1e-10:
        raise RuntimeError("Independent cubature disagreement")
    return dict(first_increment_relative_l2=float(first/reference),
        second_increment_relative_l2=float(second/reference),
        new_to_coarse_relative_l2=float(norm(new-base)/reference),
        second_to_first_increment_ratio=float(second/first),
        increments_contract=bool(second<first),
        reference="fixed original coarse-field L2 norm on the new certified common tetrahedra",
        independent_cubature_maximum_relative_disagreement=float(disagreement))


def study(output):
    output.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    prep=json.loads((output/"preparation.json").read_text())
    for path,key in [(REFERENCE/"frozen_wind-state.npz","previous_state_sha256"),(SOURCE,"source_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=prep[key]:
            raise RuntimeError("Prepared refinement inputs changed")
    coarse,raw,u0,D0,params,replay=load(REFERENCE/"coarse-wind.npz")
    oldgeometry=read(REFERENCE/"geometry.npz")
    previous=create(oldgeometry["refined_coordinates"],oldgeometry["refined_cells"])
    data=read(output/"geometry.npz");child=create(data["coordinates"],data["cells"])
    previous_parent,_,_=certify_nesting(coarse,previous)
    parent_previous,worst_previous,volume_previous=certify_nesting(previous,child)
    parent,worst,volume=certify_nesting(coarse,child)
    np.testing.assert_array_equal(parent,previous_parent[parent_previous])
    tags=geometric_tags(coarse,raw,child,parent)
    before,after=area_by_tag(coarse,raw),area_by_tag(child,tags)
    area_error=max(abs(before[t]-after[t])/max(1.,before[t]) for t in before)
    if set(before)!=set(after) or area_error>1e-10:
        raise RuntimeError("Physical boundary areas changed")
    u,D,transfer=restrict_mixing(u0,D0,child,parent,coarse,params,relative_tolerance=1e-10)
    frame=MeshCoordinateFrame(tuple(replay["metadata"]["origin"]),"EPSG:3006")
    base_report=json.loads((REFERENCE/"base-phase.json").read_text())
    source=EmissionInventory(SOURCE,crs="EPSG:3006")
    source.normalize_on_mesh(load_model_package("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg"),degree=18)
    if source.report["normalization_factors"]!=base_report["source"]["normalization_factors"]:
        raise RuntimeError("Source normalization changed")
    inlet,outlet=classify_lateral_faces(params)
    categories=categorize_boundary(child,tags,infer_num_buildings(child,tags),inlet,outlet)
    boundaries=[TransportBoundary("concentration",tags=4,value=0.),TransportBoundary("open",tags=5,value=0.)]
    closed=sorted(set(map(int,categories.values))-{4,5})
    if closed:boundaries.append(TransportBoundary("closed",tags=closed))
    report=dict(status="in_progress",passed=False,preparation=prep,transfer=transfer,
        geometry=dict(containment_previous=worst_previous,parent_volume_error_previous=volume_previous,
            containment_coarse=worst,parent_volume_error_coarse=volume,maximum_relative_boundary_area_change=area_error),
        wind_recomputed=False,source_function_and_normalization_unchanged=True,
        geometry_unchanged=True,numerical_solver_code_changed=False,mesh_convergence_established=False)
    def progress():
        (output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress();print("Frozen coefficients and geometry accepted",len(parent),flush=True)
    fields=[(f,f.x.array.copy()) for f in list(ufl.algorithms.extract_coefficients(D))+[u]]
    coordinates=child.geometry.x.copy();solve_start=time.perf_counter()
    solver=BoundedAdvectionDiffusionSolver(mesh=child,velocity=u,diffusivity=D,
        source=frame.input_callback(source),boundaries=boundaries,facet_tags=categories,
        params=BoundedAdvectionDiffusionParameters(**base_report["scalar"]["parameters"]),output_dir=output/"transport-local")
    solver.simulate()
    np.testing.assert_array_equal(coordinates,child.geometry.x)
    for field,values in fields:np.testing.assert_array_equal(field.x.array,values)
    if abs(solver.diagnostics["source_total"]-base_report["scalar"]["source_total"])/1e-6>1e-8:
        raise RuntimeError("Integrated source changed")
    current=state(solver);np.savez_compressed(output/"state.npz",**current)
    report.update(solve_elapsed_s=time.perf_counter()-solve_start,diagnostics=solver.diagnostics)
    progress();print("Transport accepted",report["solve_elapsed_s"],flush=True)
    saved_previous=read(REFERENCE/"frozen_wind-state.npz")
    _,previous_to_saved=cell_mapping(saved_previous,previous)
    previous_cells=previous_to_saved[parent_previous]
    coarse_cells=replay["original_cell_for_loaded"][parent]
    np.savez_compressed(output/"certified-links.npz",parent_previous_saved=previous_cells,parent_original=coarse_cells)
    vertices=current["points"][current["cells"]]
    c0,q0=traces(read(REFERENCE/"base-state.npz"),vertices,coarse_cells)
    c1,q1=traces(saved_previous,vertices,previous_cells)
    c2=current["concentration"][current["cells"]]
    report["concentration"]=changes(c0,c1,c2,current["volumes"])
    report["flux"]=changes(q0,q1,current["flux_vertices"],current["volumes"])
    region=np.linalg.norm(vertices.mean(axis=1)-frame.to_local(source.checkpoints[0]),axis=1)<=40.
    report["source_region_concentration"]=changes(c0[region],c1[region],c2[region],current["volumes"][region])
    report.update(status="completed",passed=True,elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        frozen_coefficients_unchanged=True,source_region_fluid_volume_m3=float(current["volumes"][region].sum()))
    progress();(output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Refinement increments",json.dumps({k:report[k] for k in ["concentration","flux","source_region_concentration"]}),flush=True)


def localize(output):
    """Locate the squared concentration increment without labeling it true error."""
    current=read(output/"state.npz")
    links=read(output/"certified-links.npz")
    vertices=current["points"][current["cells"]]
    previous,_=traces(read(REFERENCE/"frozen_wind-state.npz"),vertices,links["parent_previous_saved"])
    delta=current["concentration"][current["cells"]]-previous
    energy=current["volumes"]*(delta.sum(1)**2+(delta*delta).sum(1))/20
    origin=read(REFERENCE/"base-state.npz")["origin"]
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-origin
    radius=np.linalg.norm(vertices.mean(1)-center,axis=1)
    bins={}
    for low,high in [(0.,20.),(20.,40.),(40.,80.),(80.,float("inf"))]:
        mask=(radius>=low)&(radius<high)
        bins[f"{low:g}_to_{high:g}_m"]=dict(cells=int(mask.sum()),
            squared_change_fraction=float(energy[mask].sum()/energy.sum()))
    order=np.argsort(energy)[::-1]
    count=int(np.searchsorted(np.cumsum(energy[order]),.8*energy.sum())+1)
    report=dict(quantity="exact squared L2 concentration increment between the last two fixed-wind levels",
        bins=bins,cells_covering_80_percent_of_squared_change=count,total_cells=len(energy),
        outside_40m_squared_change_fraction=float(energy[radius>=40].sum()/energy.sum()))
    (output/"change-localization.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-frozen-refinement"))
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--localize",action="store_true")
    args=parser.parse_args()
    if args.localize:localize(args.output)
    elif args.prepare_only:prepare(args.output)
    else:study(args.output)
