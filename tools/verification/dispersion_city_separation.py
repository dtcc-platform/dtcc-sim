"""Fixed-geometry city attribution using exact frozen P2 coefficient restriction."""

import argparse,json,time,resource
from pathlib import Path
import numpy as np
import ufl
from dolfinx import fem,mesh as dm
from mpi4py import MPI
import basix.ufl
from dtcc_core.datasets import load_model_package
from dtcc_sim import NavierStokesSolver
from dtcc_sim.coordinates import MeshCoordinateFrame
from dtcc_sim._flow.solver import infer_num_buildings,classify_lateral_faces,categorize_boundary
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary
from dtcc_sim.advection_diffusion.emissions import EmissionInventory
from dtcc_sim.advection_diffusion._bounded_kernel import geometry
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing
from tools.verification.dispersion_wind_state import load,save,geometric_tags


def area_by_tag(domain,tags):
    points=domain.geometry.x[dm.entities_to_geometry(domain,2,tags.indices)]
    areas=np.linalg.norm(np.cross(points[:,1]-points[:,0],points[:,2]-points[:,0]),axis=1)/2
    return {int(t):float(areas[tags.values==t].sum()) for t in np.unique(tags.values)}


def state(solver):
    V=solver.solution.function_space
    points=V.tabulate_dof_coordinates().copy();cells=V.dofmap.list.copy()
    g=geometry(points,cells)
    flux=np.einsum("tvai,ti->tva",g["coeff"],solver.flux_moments.ravel()[g["ids"]])
    return dict(points=points,cells=cells,concentration=solver.solution.x.array.copy(),
                flux_vertices=flux,flux=solver.flux_moments.ravel().copy(),
                volumes=g["volumes"],flux_ids=g["ids"],basis_coefficients=g["coeff"])


def inner(a,b,volumes):
    product=a.sum(axis=1)*b.sum(axis=1)+(a*b).sum(axis=1)
    if product.ndim>1:product=product.sum(axis=1)
    return float(np.sum(volumes*product/20))


def effects(base,frozen,new,volumes):
    transport=frozen-base;wind=new-frozen;total=new-base
    reference=np.sqrt(inner(base,base,volumes))
    t2=inner(transport,transport,volumes);w2=inner(wind,wind,volumes)
    cross=inner(transport,wind,volumes);total2=inner(total,total,volumes)
    defect=abs(total2-t2-w2-2*cross)/max(total2+t2+w2,1e-300)
    if defect>1e-12:raise RuntimeError("Error decomposition identity failed")
    return dict(transport_relative_l2=np.sqrt(t2)/reference,
                wind_and_closure_relative_l2=np.sqrt(w2)/reference,
                total_relative_l2=np.sqrt(total2)/reference,
                cross_cosine=cross/np.sqrt(t2*w2) if t2*w2>0 else None,
                squared_norm_decomposition_relative_defect=defect,
                reference="same coarse-field L2 norm on certified refined tetrahedra",
                additive_percentages=False)


def study(output):
    output=Path(output);started=time.perf_counter()
    base_report=json.loads((output/"base-phase.json").read_text())
    if not base_report["passed"]:raise RuntimeError("Accepted baseline required")
    coarse,raw,u0,D0,params,replay=load(output/"coarse-wind.npz")
    frame=MeshCoordinateFrame(tuple(replay["metadata"]["origin"]),"EPSG:3006")
    with np.load(output/"geometry.npz",allow_pickle=False) as data:
        child=dm.create_mesh(MPI.COMM_WORLD,data["refined_cells"].astype(np.int64),
            ufl.Mesh(basix.ufl.element("Lagrange","tetrahedron",1,shape=(3,))),data["refined_coordinates"])
    parent,worst,volume=certify_nesting(coarse,child)
    tags=geometric_tags(coarse,raw,child,parent)
    before,after=area_by_tag(coarse,raw),area_by_tag(child,tags)
    if set(before)!=set(after) or max(abs(before[t]-after[t])/max(1.,before[t]) for t in before)>1e-10:
        raise RuntimeError("Physical boundary areas changed")
    parent_original=replay["original_cell_for_loaded"][parent]
    np.savez_compressed(output/"certified-links.npz",parent_loaded=parent,parent_original=parent_original)
    uf,Df,transfer=restrict_mixing(u0,D0,child,parent,coarse,params,relative_tolerance=1e-10)
    geometry_report=dict(coarse_cells=coarse.topology.index_map(3).size_local,
        refined_cells=child.topology.index_map(3).size_local,
        containment_violation=worst,parent_volume_relative_error=volume,
        coarse_boundary_area=before,refined_boundary_area=after,
        boundary_tags_recovered_geometrically=True,
        coordinates="local throughout numerical solves; origin in checkpoint maps to input")
    report=dict(passed=False,status="in_progress",geometry=geometry_report,
        transfer=transfer,cases={},origin=list(frame.origin),
        scope="controlled local refinement of the original city geometry; not attribution of the previous nonnested remeshing change")
    def progress():
        (output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress();print("Nested geometry and frozen restriction passed",json.dumps(geometry_report),flush=True)
    model=load_model_package("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")
    source=EmissionInventory("output/verification/dispersion-city/point-scenario.json",crs="EPSG:3006")
    source.normalize_on_mesh(model,degree=18)
    if source.report["normalization_factors"]!=base_report["source"]["normalization_factors"]:
        raise RuntimeError("Source normalization changed")
    p=BoundedAdvectionDiffusionParameters(**base_report["scalar"]["parameters"])
    inlet,outlet=classify_lateral_faces(params)
    categories=categorize_boundary(child,tags,infer_num_buildings(child,tags),inlet,outlet)
    closed=sorted(set(map(int,categories.values))-{4,5})
    boundaries=[TransportBoundary("concentration",tags=4,value=0.),TransportBoundary("open",tags=5,value=0.)]
    if closed:boundaries.append(TransportBoundary("closed",tags=closed))
    snapshots=[(f,f.x.array.copy()) for f in list(ufl.algorithms.extract_coefficients(Df))+[uf]]
    states={}
    def transport(name,u,D):
        start=time.perf_counter()
        solver=BoundedAdvectionDiffusionSolver(mesh=child,velocity=u,diffusivity=D,
            source=frame.input_callback(source),boundaries=boundaries,
            facet_tags=categories,params=p,output_dir=output/name)
        solver.simulate()
        values=state(solver)
        np.savez_compressed(output/(name+"-state.npz"),**values)
        if abs(solver.diagnostics["source_total"]-base_report["scalar"]["source_total"])/1e-6>1e-8:
            raise RuntimeError("Integrated source changed")
        states[name]=values
        report["cases"][name]=dict(passed=True,elapsed_s=time.perf_counter()-start,diagnostics=solver.diagnostics)
        progress();print(name,"accepted",report["cases"][name]["elapsed_s"],flush=True)
    transport("frozen_wind",uf,Df)
    coords=child.geometry.x.copy();wind_start=time.perf_counter()
    wind=NavierStokesSolver(mesh=child,markers=tags,params=params,output_dir=output/"recomputed-wind-local")
    u1,_=wind.simulate()
    np.testing.assert_array_equal(child.geometry.x,coords)
    for field,values in snapshots:np.testing.assert_array_equal(field.x.array,values)
    if wind.diagnostics["stop_reason"]!="converged":raise RuntimeError("Refined wind rejected")
    np.testing.assert_array_equal(wind.category_markers.indices,categories.indices)
    np.testing.assert_array_equal(wind.category_markers.values,categories.values)
    D1=p.diffusivity+wind.eddy_viscosity/.7
    save(output/"refined-wind.npz",child,tags,u1,D1,params,origin=frame.origin)
    replay_fine=load(output/"refined-wind.npz")[-1];replay_fine.pop("original_cell_for_loaded")
    report["recomputed_wind"]=dict(passed=True,elapsed_s=time.perf_counter()-wind_start,
                                   diagnostics=wind.diagnostics,checkpoint_replay=replay_fine)
    progress()
    transport("recomputed_wind",u1,D1)
    for field,values in snapshots:np.testing.assert_array_equal(field.x.array,values)
    with np.load(output/"base-state.npz",allow_pickle=False) as data:
        original={k:data[k].copy() for k in data.files}
    fine=states["frozen_wind"];other=states["recomputed_wind"]
    np.testing.assert_array_equal(fine["points"],other["points"])
    np.testing.assert_array_equal(fine["cells"],other["cells"])
    vertices=fine["points"][fine["cells"]]
    parent_vertices=original["points"][original["cells"][parent_original]]
    inverse=np.linalg.inv(np.concatenate([np.ones(parent_vertices.shape[:2]+(1,)),parent_vertices],axis=2))
    bary=np.einsum("tvi,tij->tvj",np.concatenate([np.ones(vertices.shape[:2]+(1,)),vertices],axis=2),inverse)
    if bary.min()<-1e-10 or bary.max()>1+1e-10:raise RuntimeError("Baseline field containment failed")
    cbase=np.einsum("tvi,ti->tv",bary,original["concentration"][original["cells"][parent_original]])
    qbase=np.einsum("tvai,ti->tva",original["basis_coefficients"],original["flux"][original["flux_ids"]])
    qbase=np.einsum("tvi,tia->tva",bary,qbase[parent_original])
    cf=fine["concentration"][fine["cells"]];cn=other["concentration"][other["cells"]]
    report["concentration_effects"]=effects(cbase,cf,cn,fine["volumes"])
    report["flux_effects"]=effects(qbase,fine["flux_vertices"],other["flux_vertices"],fine["volumes"])
    source_local=frame.to_local(source.checkpoints[0])
    region=np.linalg.norm(vertices.mean(axis=1)-source_local,axis=1)<=40.
    report["source_region_concentration_effects"]=effects(cbase[region],cf[region],cn[region],fine["volumes"][region])
    report.update(passed=True,status="completed",elapsed_s=time.perf_counter()-started,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        numerical_solver_code_changed=False,source_function_and_normalization_unchanged=True,
        geometry_unchanged=True,old_frozen_fields_unchanged=True,mesh_convergence_established=False)
    progress()
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Controlled decomposition",json.dumps({k:report[k] for k in ("concentration_effects","flux_effects","source_region_concentration_effects")}),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-separation"))
    args=parser.parse_args()
    study(args.output)
