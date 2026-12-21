"""Transport refinement with the latest full city wind and closure frozen."""
import argparse,hashlib,json,resource,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import ufl
from dtcc_core.datasets import load_model_package
from dtcc_sim.coordinates import MeshCoordinateFrame
from dtcc_sim._flow.solver import classify_lateral_faces,categorize_boundary,infer_num_buildings
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary
from dtcc_sim.advection_diffusion.emissions import EmissionInventory
from tools.verification.dispersion_wind_state import load,runtime,geometric_tags
from tools.verification.dispersion_frozen_refinement import read,create,cell_mapping,traces
from tools.verification.dispersion_city_separation import state,area_by_tag
from tools.verification.dispersion_common_reference import reference_difference
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing

BASE=Path("output/verification/dispersion-wind-refinement-corrected")
COMMON=Path("output/verification/dispersion-plume-refinement/common-geometry.npz")
SOURCE=Path("output/verification/dispersion-city/point-scenario.json")
PACKAGE=Path("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")
SOURCE_REPORT=Path("output/verification/dispersion-separation/base-phase.json")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def scale_comparison(coarse,refined,original,middle,volumes):
    """Compare transport and wind increments using one unchanged field norm."""
    primary=reference_difference(coarse,refined,volumes)
    fixed=reference_difference(original,coarse,volumes)
    wind=reference_difference(middle,coarse,volumes)
    fine=reference_difference(refined,coarse,volumes)
    change=primary["absolute_l2_difference"];scale=fixed["reference_l2_norm"]
    previous=wind["absolute_l2_difference"]
    return dict(transport_relative_to_baseline=primary["relative_l2_difference"],
        transport_relative_to_refined=fine["relative_l2_difference"],
        transport_relative_to_fixed_original_wind=change/scale,
        last_wind_increment_relative_to_fixed_original_wind=previous/scale,
        transport_to_last_wind_increment_ratio=change/previous if previous>0 else None,
        transport_smaller_than_last_wind_increment=bool(change<previous),
        maximum_independent_squared_norm_relative_disagreement=max(
            r["independent_squared_norm_relative_disagreement"] for r in [primary,fixed,wind,fine]),
        absolute_l2_difference=change,fixed_original_wind_l2_norm=scale,
        true_error_established=False,mesh_convergence_established=False)


def study(output):
    runtime();output.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    old=json.loads((BASE/"summary.json").read_text())
    baseline=json.loads((BASE/"fine-summary.json").read_text())
    preparation=json.loads((BASE/"preparation.json").read_text())
    validation=json.loads(Path("docs/validation/dispersion-wind-refinement.json").read_text())
    if not old["passed"] or old["status"]!="completed" or not baseline["passed"]:
        raise RuntimeError("Accepted fine wind and transport evidence required")
    if not all(baseline["diagnostics"]["checks"].values()):
        raise RuntimeError("Baseline numerical acceptance failed")
    inputs=[BASE/n for n in ["summary.json","fine-summary.json","preparation.json",
        "fine-wind.npz","fine-state.npz","original-state.npz","middle-state.npz"]]
    inputs += [COMMON,SOURCE,PACKAGE,SOURCE_REPORT,Path("docs/validation/dispersion-wind-refinement.json")]
    for name,value in baseline["diagnostics"]["provenance"]["numerical_source_sha256"].items():
        p=Path("dtcc_sim/advection_diffusion")/name
        if sha(p)!=value:raise RuntimeError("Baseline numerical backend changed")
        inputs.append(p)
    for name,value in validation["verification_source_sha256"].items():
        if sha(Path(name))!=value:raise RuntimeError("Verified field-transfer source changed")
        inputs.append(Path(name))
    if sha(BASE/"fine-wind.npz")!=old["wind"]["checkpoint_sha256"]:
        raise RuntimeError("Accepted wind checkpoint changed")
    if sha(BASE/"fine-state.npz")!=validation["generated_sha256"]["fine-state.npz"]:
        raise RuntimeError("Accepted scalar state changed")
    hashes={str(p):sha(p) for p in inputs}
    parent,raw,u,D,windparams,replay=load(BASE/"fine-wind.npz")
    np.testing.assert_array_equal(replay["metadata"]["origin"],preparation["origin"])
    g=read(COMMON);child=create(g["coordinates"],g["cells"])
    links,worst,volume=certify_nesting(parent,child)
    tags=geometric_tags(parent,raw,child,links)
    before,after=area_by_tag(parent,raw),area_by_tag(child,tags)
    area_error=max(abs(before[t]-after.get(t,0.))/max(1.,before[t]) for t in before)
    if set(before)!=set(after) or area_error>1e-10:raise RuntimeError("Physical boundary areas changed")
    uf,Df,transfer=restrict_mixing(u,D,child,links,parent,windparams,relative_tolerance=1e-10)
    source=EmissionInventory(SOURCE,crs="EPSG:3006")
    source.normalize_on_mesh(load_model_package(PACKAGE),degree=18)
    source_report=json.loads(SOURCE_REPORT.read_text())
    if source.report["normalization_factors"]!=source_report["source"]["normalization_factors"]:
        raise RuntimeError("Source normalization changed")
    params=BoundedAdvectionDiffusionParameters(**preparation["scalar_parameters"])
    if asdict(params)!=baseline["diagnostics"]["parameters"]:raise RuntimeError("Scalar settings changed")
    inlet,outlet=classify_lateral_faces(windparams)
    categories=categorize_boundary(child,tags,infer_num_buildings(child,tags),inlet,outlet)
    boundaries=[TransportBoundary("concentration",tags=4,value=0.),TransportBoundary("open",tags=5,value=0.)]
    closed=sorted(set(map(int,categories.values))-{4,5})
    if closed:boundaries.append(TransportBoundary("closed",tags=closed))
    fields=[(f,f.x.array.copy()) for f in [u,uf,*ufl.algorithms.extract_coefficients(D),
        *ufl.algorithms.extract_coefficients(Df)] if hasattr(f,"x")]
    coordinates=child.geometry.x.copy();frame=MeshCoordinateFrame(tuple(preparation["origin"]),"EPSG:3006")
    data=mesh_data(child)
    np.savez_compressed(output/"geometry.npz",coordinates=child.geometry.x,cells=np.asarray(child.geometry.dofmaps[0]))
    report=dict(passed=False,status="in_progress",input_sha256=hashes,
        geometry=dict(baseline_cells=parent.topology.index_map(3).size_local,
            refined_cells=len(links),containment_violation=worst,parent_volume_relative_error=volume,
            maximum_relative_boundary_area_change=area_error),transfer=transfer,
        geometry_sha256=sha(output/"geometry.npz"),numerical_solver_changed=False,
        wind_recomputed=False,source_changed=False,physical_geometry_changed=False,
        baseline_parameters=asdict(params),origin=list(frame.origin))
    def progress():(output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress();print("New wind frozen and restricted",report["geometry"],flush=True)
    solve_start=time.perf_counter()
    solver=BoundedAdvectionDiffusionSolver(mesh=child,velocity=uf,diffusivity=Df,
        source=frame.input_callback(source),boundaries=boundaries,facet_tags=categories,
        params=params,output_dir=output/"transport-local")
    solver.simulate()
    if not solver.diagnostics["passed"] or not all(solver.diagnostics["checks"].values()):
        raise RuntimeError("Refined transport numerical acceptance failed")
    np.testing.assert_array_equal(coordinates,child.geometry.x)
    for f,value in fields:np.testing.assert_array_equal(f.x.array,value)
    if abs(solver.diagnostics["source_total"]-baseline["diagnostics"]["source_total"])/1e-6>1e-8:
        raise RuntimeError("Integrated source changed")
    current=state(solver);np.savez_compressed(output/"state.npz",**current)
    report.update(diagnostics=solver.diagnostics,solve_elapsed_s=time.perf_counter()-solve_start)
    progress();print("Refined transport accepted",report["solve_elapsed_s"],flush=True)
    np.testing.assert_array_equal(current["points"],data["points"])
    np.testing.assert_array_equal(current["cells"],data["cells"])
    vertices=current["points"][current["cells"]]
    arrays=[];maps={}
    for name in ["fine","original","middle"]:
        saved=read(BASE/(name+"-state.npz"))
        _,mapping=cell_mapping(saved,parent)
        parent_saved=mapping[links]
        arrays.append(traces(saved,vertices,parent_saved));maps[name]=parent_saved
    np.savez_compressed(output/"certified-links.npz",parent_wind=links,**maps)
    center=frame.to_local(source.checkpoints[0])
    region=np.linalg.norm(vertices.mean(1)-center,axis=1)<=40.
    refined_fields=[current["concentration"][current["cells"]],current["flux_vertices"]]
    for name,index in [("concentration",0),("flux",1)]:
        for prefix,mask in [("",np.ones(len(links),dtype=bool)),("source_region_",region)]:
            report[prefix+name]=scale_comparison(arrays[0][index][mask],refined_fields[index][mask],
                arrays[1][index][mask],arrays[2][index][mask],current["volumes"][mask])
    expected=old["concentration"]["second_increment_relative_l2"]
    actual=report["concentration"]["last_wind_increment_relative_to_fixed_original_wind"]
    replay_error=abs(actual-expected)/expected
    if replay_error>1e-9:raise RuntimeError("Global wind increment did not replay on the certified common mesh")
    if any(sha(Path(p))!=h for p,h in hashes.items()):raise RuntimeError("Frozen inputs changed")
    report["working_screens"]={k:report[k]["transport_smaller_than_last_wind_increment"]
        for k in ["concentration","flux","source_region_concentration","source_region_flux"]}
    report.update(passed=True,status="completed",working_screens_all_passed=all(report["working_screens"].values()),
        wind_increment_replay_relative_disagreement=replay_error,old_arrays_preserved=True,
        input_hashes_preserved=True,true_error_established=False,mesh_convergence_established=False,
        elapsed_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    progress();(output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Frozen-new-wind transport change",json.dumps({k:report[k] for k in [
        "concentration","source_region_concentration","working_screens"]}),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-new-wind-transport"))
    study(parser.parse_args().output)
