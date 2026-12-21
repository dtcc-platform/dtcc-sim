"""Fixed-city-mesh four-case attribution of wind and mixing-field changes."""
import argparse,hashlib,json,resource,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import ufl
from dtcc_core.datasets import load_model_package
from dtcc_sim.coordinates import MeshCoordinateFrame
from dtcc_sim._flow.solver import classify_lateral_faces,categorize_boundary,infer_num_buildings
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary
from dtcc_sim.advection_diffusion.emissions import EmissionInventory
from tools.verification.dispersion_wind_state import load,runtime
from tools.verification.dispersion_frozen_refinement import read,cell_mapping,traces
from tools.verification.dispersion_city_separation import state,area_by_tag
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing
from tools.verification.dispersion_factor_effects import factorial_effects

REFERENCE=Path("output/verification/dispersion-separation")
SOURCE=Path("output/verification/dispersion-city/point-scenario.json")
PACKAGE=Path("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def mapped_fields(saved,domain):
    data=mesh_data(domain);ids,parent=cell_mapping(saved,domain)
    c,q=traces(saved,data["vertices"],parent)
    error=float(abs(c-saved["concentration"][ids][data["cells"]]).max())
    scale=max(float(abs(c).max()),1e-300)
    if error/scale>1e-10:raise RuntimeError("Saved concentration changed on same-mesh remapping")
    return (c,q),dict(bijective_mapping=True,maximum_relative_trace_error=error,
        full_affine_flux_preserved=True,raw_face_indices_reused=False)


def study(output):
    runtime();output.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    old=json.loads((REFERENCE/"summary.json").read_text())
    base=json.loads((REFERENCE/"base-phase.json").read_text())
    if not old["passed"] or not base["passed"] or old["status"]!="completed":
        raise RuntimeError("Completed accepted city decomposition required")
    for case in old["cases"].values():
        if not case["passed"] or not all(case["diagnostics"]["checks"].values()):
            raise RuntimeError("Saved scalar endpoint failed numerical acceptance")
    inputs=[REFERENCE/name for name in ["summary.json","base-phase.json","coarse-wind.npz",
        "refined-wind.npz","frozen_wind-state.npz","recomputed_wind-state.npz"]]+[SOURCE,PACKAGE]
    hashes={str(p):sha(p) for p in inputs}
    coarse,raw,u0,D0,p0,replay0=load(REFERENCE/"coarse-wind.npz")
    child,tags,u1,D1,p1,replay1=load(REFERENCE/"refined-wind.npz")
    if p0.model_dump(mode="json")!=p1.model_dump(mode="json"):
        raise RuntimeError("Wind physical or numerical parameters changed")
    np.testing.assert_array_equal(replay0["metadata"]["origin"],replay1["metadata"]["origin"])
    parent,worst,volume=certify_nesting(coarse,child)
    uf,Df,transfer=restrict_mixing(u0,D0,child,parent,coarse,p0,relative_tolerance=1e-10)
    before,after=area_by_tag(coarse,raw),area_by_tag(child,tags)
    if set(before)!=set(after) or max(abs(before[t]-after[t])/max(1.,before[t]) for t in before)>1e-10:
        raise RuntimeError("Boundary geometry changed")
    data=mesh_data(child)
    saved0=read(REFERENCE/"frozen_wind-state.npz");saved1=read(REFERENCE/"recomputed_wind-state.npz")
    fields0,map0=mapped_fields(saved0,child);fields1,map1=mapped_fields(saved1,child)
    frame=MeshCoordinateFrame(tuple(replay0["metadata"]["origin"]),"EPSG:3006")
    inventory=EmissionInventory(SOURCE,crs="EPSG:3006")
    inventory.normalize_on_mesh(load_model_package(PACKAGE),degree=18)
    if inventory.report["normalization_factors"]!=base["source"]["normalization_factors"]:
        raise RuntimeError("Source normalization changed")
    params=BoundedAdvectionDiffusionParameters(**base["scalar"]["parameters"])
    for case in old["cases"].values():
        if case["diagnostics"]["parameters"]!=asdict(params):
            raise RuntimeError("Saved endpoint scalar parameters differ")
    inlet,outlet=classify_lateral_faces(p0)
    categories=categorize_boundary(child,tags,infer_num_buildings(child,tags),inlet,outlet)
    boundaries=[TransportBoundary("concentration",tags=4,value=0.),TransportBoundary("open",tags=5,value=0.)]
    closed=sorted(set(map(int,categories.values))-{4,5})
    if closed:boundaries.append(TransportBoundary("closed",tags=closed))
    coefficients=[]
    for expr in [uf,Df,u1,D1]:
        coefficients.extend(f for f in ufl.algorithms.extract_coefficients(expr) if hasattr(f,"x"))
    snapshots=[(f,f.x.array.copy()) for f in coefficients]
    coordinates=child.geometry.x.copy()
    report=dict(passed=False,status="in_progress",cases={},input_sha256=hashes,
        geometry=dict(cells=len(data["cells"]),containment_violation=worst,parent_volume_relative_error=volume),
        transfer=transfer,mapping=dict(original=map0,refined=map1),
        reused_cases=dict(original=old["cases"]["frozen_wind"],refined=old["cases"]["recomputed_wind"]),
        wind_recomputed=False,numerical_solver_changed=False,mesh_changed=False,
        source_function_and_normalization_unchanged=True,origin=list(frame.origin),
        scope="four-case diagnostic intervention on saved coarse/refined wind and mixing; no accuracy or convergence claim")
    def progress():(output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress();print("Four-case inputs and field transfers accepted",flush=True)
    fields={}
    for name,velocity,diffusion in [("velocity_only",u1,Df),("mixing_only",uf,D1)]:
        start=time.perf_counter()
        solver=BoundedAdvectionDiffusionSolver(mesh=child,velocity=velocity,diffusivity=diffusion,
            source=frame.input_callback(inventory),boundaries=boundaries,facet_tags=categories,
            params=params,output_dir=output/name)
        solver.simulate()
        if not solver.diagnostics["passed"] or not all(solver.diagnostics["checks"].values()):
            raise RuntimeError("Cross-case numerical checks failed")
        if abs(solver.diagnostics["source_total"]-base["scalar"]["source_total"])/1e-6>1e-8:
            raise RuntimeError("Integrated source changed")
        for f,values in snapshots:np.testing.assert_array_equal(f.x.array,values)
        np.testing.assert_array_equal(child.geometry.x,coordinates)
        values=state(solver);np.savez_compressed(output/(name+"-state.npz"),**values)
        fields[name],mapping=mapped_fields(values,child)
        report["cases"][name]=dict(passed=True,elapsed_s=time.perf_counter()-start,
            diagnostics=solver.diagnostics,mapping=mapping)
        progress();print("Cross case accepted",name,report["cases"][name]["elapsed_s"],flush=True)
    center=frame.to_local(inventory.checkpoints[0])
    region=np.linalg.norm(data["vertices"].mean(1)-center,axis=1)<=40.
    for label,index in [("concentration",0),("flux",1)]:
        arrays=[fields0[index],fields["velocity_only"][index],fields["mixing_only"][index],fields1[index]]
        report[label+"_effects"]=factorial_effects(*arrays,data["volumes"])
        report["source_region_"+label+"_effects"]=factorial_effects(
            *(v[region] for v in arrays),data["volumes"][region])
    if any(sha(p)!=hashes[str(p)] for p in inputs):
        raise RuntimeError("Saved inputs changed during the experiment")
    report.update(passed=True,status="completed",input_hashes_unchanged=True,old_coefficients_unchanged=True,
        elapsed_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        city_accuracy_established=False,mesh_convergence_established=False)
    progress();(output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Concentration attribution",json.dumps(report["concentration_effects"]),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-wind-mixing"))
    study(parser.parse_args().output)
