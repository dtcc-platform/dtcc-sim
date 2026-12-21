"""Three saved/computed city wind levels on a fixed fine transport mesh."""
import argparse,hashlib,json,resource,time,shutil
from dataclasses import asdict
from pathlib import Path
import numpy as np
import ufl
from dtcc_core.datasets import load_model_package
from dtcc_sim import NavierStokesSolver
from dtcc_sim.coordinates import MeshCoordinateFrame
from dtcc_sim._flow.solver import classify_lateral_faces,categorize_boundary,infer_num_buildings
from dtcc_sim.advection_diffusion import BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary
from dtcc_sim.advection_diffusion.emissions import EmissionInventory
from tools.verification.dispersion_wind_state import load,save,runtime,geometric_tags
from tools.verification.dispersion_city_separation import state,area_by_tag
from tools.verification.dispersion_frozen_refinement import read,create,changes
from tools.verification.dispersion_wind_mixing import mapped_fields
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing

REFERENCE=Path("output/verification/dispersion-separation")
PLUME=Path("output/verification/dispersion-plume-refinement")
SOURCE=Path("output/verification/dispersion-city/point-scenario.json")
PACKAGE=Path("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,data):path.write_text(json.dumps(data,indent=2)+"\n")


def accepted(path):
    s=json.loads(path.read_text())
    if not s["passed"]:raise RuntimeError("Accepted numerical evidence required: "+str(path))
    return s


def check_inputs(output):
    p=json.loads((output/"preparation.json").read_text())
    if sha(output/"geometry.npz")!=p["geometry_sha256"]:
        raise RuntimeError("Prepared common geometry changed")
    if any(sha(Path(name))!=value for name,value in p["input_sha256"].items()):
        raise RuntimeError("Prepared input or numerical source changed")
    return p


def common(output):
    p=check_inputs(output)
    coarse,raw,_,_,params,info=load(REFERENCE/"coarse-wind.npz")
    g=read(output/"geometry.npz");child=create(g["coordinates"],g["cells"])
    parent,worst,volume=certify_nesting(coarse,child)
    tags=geometric_tags(coarse,raw,child,parent)
    areas={str(k):v for k,v in area_by_tag(child,tags).items()}
    if set(areas)!=set(p["boundary_areas"]) or max(
        abs(areas[t]-p["boundary_areas"][t])/max(1.,areas[t]) for t in areas)>1e-10:
        raise RuntimeError("Physical boundary areas changed")
    return child,tags,params,info,p


def prepare(output):
    runtime();output.mkdir(parents=True,exist_ok=True)
    old=accepted(REFERENCE/"summary.json");base=accepted(REFERENCE/"base-phase.json")
    plume=accepted(PLUME/"summary.json")
    if old["status"]!="completed" or plume["status"]!="completed":
        raise RuntimeError("Completed input studies required")
    scalar_cases=[base["scalar"],plume["diagnostics"],*[c["diagnostics"] for c in old["cases"].values()]]
    paths=[REFERENCE/n for n in ["summary.json","base-phase.json","coarse-wind.npz","refined-wind.npz"]]
    paths += [PLUME/n for n in ["summary.json","geometry.npz","state.npz","preparation.json"]]+[SOURCE,PACKAGE]
    for d in scalar_cases:
        if not d["passed"] or not all(d["checks"].values()):raise RuntimeError("Input scalar checks failed")
        if d["parameters"]!=base["scalar"]["parameters"]:raise RuntimeError("Input scalar parameters differ")
        for name,value in d["provenance"]["numerical_source_sha256"].items():
            path=Path("dtcc_sim/advection_diffusion")/name
            if sha(path)!=value:raise RuntimeError("Numerical backend changed")
            paths.append(path)
    for directory in ["dtcc_sim/_flow","dtcc_sim/navierstokes"]:
        paths.extend(Path(directory).rglob("*.py"))
    paths.append(Path("dtcc_sim/coordinates.py"))
    hashes={str(p):sha(p) for p in paths}
    coarse,raw,_,_,params,info=load(REFERENCE/"coarse-wind.npz")
    middle,_,_,_,params1,info1=load(REFERENCE/"refined-wind.npz")
    if params.model_dump(mode="json")!=params1.model_dump(mode="json"):
        raise RuntimeError("Saved wind settings differ")
    np.testing.assert_array_equal(info["metadata"]["origin"],info1["metadata"]["origin"])
    g=read(PLUME/"geometry.npz");child=create(g["coordinates"],g["cells"])
    p0,w0,v0=certify_nesting(coarse,child);p1,w1,v1=certify_nesting(middle,child)
    pm,_,_=certify_nesting(coarse,middle);np.testing.assert_array_equal(p0,pm[p1])
    tags=geometric_tags(coarse,raw,child,p0)
    areas=area_by_tag(child,tags);oldareas=area_by_tag(coarse,raw)
    if set(areas)!=set(oldareas) or max(abs(areas[t]-oldareas[t])/max(1.,areas[t]) for t in areas)>1e-10:
        raise RuntimeError("Common mesh physical boundary changed")
    _,mapping=mapped_fields(read(PLUME/"state.npz"),child)
    np.savez_compressed(output/"geometry.npz",coordinates=child.geometry.x,cells=np.asarray(child.geometry.dofmaps[0]))
    report=dict(passed=True,input_sha256=hashes,geometry_sha256=sha(output/"geometry.npz"),
        wind_cells=[coarse.topology.index_map(3).size_local,middle.topology.index_map(3).size_local,len(p0)],
        transport_cells=len(p0),nesting=dict(coarse_containment=w0,coarse_volume=v0,middle_containment=w1,middle_volume=v1),
        boundary_areas=areas,origin=info["metadata"]["origin"],baseline_mapping=mapping,
        scalar_parameters=base["scalar"]["parameters"],wind_parameters=params.model_dump(mode="json"),
        molecular=info["metadata"]["molecular"],schmidt=info["metadata"]["schmidt"],
        selection="Existing retrospective plume mesh; no prospective wind-error-estimator claim")
    # JSON object keys are strings after reloading.
    report["boundary_areas"]={str(k):v for k,v in areas.items()}
    write(output/"preparation.json",report)
    print("Common fine transport mesh prepared",report["wind_cells"],flush=True)


def same_areas(domain,tags,p):
    a={str(k):v for k,v in area_by_tag(domain,tags).items()}
    if set(a)!=set(p["boundary_areas"]) or max(abs(a[k]-p["boundary_areas"][k])/max(1.,a[k]) for k in a)>1e-10:
        raise RuntimeError("Boundary areas differ from preparation")


def wind(output):
    start=time.perf_counter();child,tags,params,info,p=common(output)
    coords=child.geometry.x.copy()
    solver=NavierStokesSolver(mesh=child,markers=tags,params=params,output_dir=output/"wind-local")
    u,_=solver.simulate()
    np.testing.assert_array_equal(child.geometry.x,coords)
    if solver.diagnostics["stop_reason"]!="converged":raise RuntimeError("New wind rejected")
    D=p["molecular"]+solver.eddy_viscosity/p["schmidt"]
    checkpoint=save(output/"fine-wind.npz",child,tags,u,D,params,origin=p["origin"],
        molecular=p["molecular"],schmidt=p["schmidt"])
    check_inputs(output)
    report=dict(passed=True,diagnostics=solver.diagnostics,checkpoint=checkpoint,
        checkpoint_sha256=sha(output/"fine-wind.npz"),elapsed_s=time.perf_counter()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(output/"wind-summary.json",report);print("Fine wind accepted",report["elapsed_s"],flush=True)


def transport(output,level):
    start=time.perf_counter();p=check_inputs(output);runtime()
    if level in ["original","middle"]:
        child,tags,params,_,p=common(output)
        checkpoint="coarse-wind.npz" if level=="original" else "refined-wind.npz"
        parent,_,u,D,windparams,info=load(REFERENCE/checkpoint)
        if params.model_dump(mode="json")!=windparams.model_dump(mode="json"):raise RuntimeError("Wind settings differ")
        links,worst,volume=certify_nesting(parent,child)
        u,D,transfer=restrict_mixing(u,D,child,links,parent,params,relative_tolerance=1e-10)
    else:
        windreport=accepted(output/"wind-summary.json")
        if sha(output/"fine-wind.npz")!=windreport["checkpoint_sha256"]:raise RuntimeError("Fine checkpoint changed")
        child,tags,u,D,params,info=load(output/"fine-wind.npz")
        info.pop("original_cell_for_loaded")
        transfer=dict(checkpoint_replay=info)
        g=read(output/"geometry.npz");prepared=create(g["coordinates"],g["cells"])
        links,worst,volume=certify_nesting(prepared,child)
        if len(links)!=len(g["cells"]) or len(np.unique(links))!=len(links):
            raise RuntimeError("Fine checkpoint mesh is not the common mesh")
    same_areas(child,tags,p)
    if params.model_dump(mode="json")!=p["wind_parameters"]:raise RuntimeError("Wind settings changed")
    base=accepted(REFERENCE/"base-phase.json")
    source=EmissionInventory(SOURCE,crs="EPSG:3006")
    source.normalize_on_mesh(load_model_package(PACKAGE),degree=18)
    if source.report["normalization_factors"]!=base["source"]["normalization_factors"]:
        raise RuntimeError("Source normalization changed")
    inlet,outlet=classify_lateral_faces(params)
    categories=categorize_boundary(child,tags,infer_num_buildings(child,tags),inlet,outlet)
    b=[TransportBoundary("concentration",tags=4,value=0.),TransportBoundary("open",tags=5,value=0.)]
    closed=sorted(set(map(int,categories.values))-{4,5})
    if closed:b.append(TransportBoundary("closed",tags=closed))
    scalarparams=BoundedAdvectionDiffusionParameters(**p["scalar_parameters"])
    if asdict(scalarparams)!=base["scalar"]["parameters"]:raise RuntimeError("Scalar settings differ")
    fields=[(f,f.x.array.copy()) for f in [u,*ufl.algorithms.extract_coefficients(D)] if hasattr(f,"x")]
    coords=child.geometry.x.copy();frame=MeshCoordinateFrame(tuple(p["origin"]),"EPSG:3006")
    print("Transport inputs accepted",level,flush=True);solve_start=time.perf_counter()
    solver=BoundedAdvectionDiffusionSolver(mesh=child,velocity=u,diffusivity=D,
        source=frame.input_callback(source),boundaries=b,facet_tags=categories,params=scalarparams,output_dir=output/(level+"-transport"))
    solver.simulate()
    if not solver.diagnostics["passed"] or not all(solver.diagnostics["checks"].values()):
        raise RuntimeError("Transport numerical acceptance failed")
    np.testing.assert_array_equal(child.geometry.x,coords)
    for f,x in fields:np.testing.assert_array_equal(f.x.array,x)
    if abs(solver.diagnostics["source_total"]-base["scalar"]["source_total"])/1e-6>1e-8:
        raise RuntimeError("Integrated source changed")
    np.savez_compressed(output/(level+"-state.npz"),**state(solver))
    check_inputs(output)
    report=dict(passed=True,diagnostics=solver.diagnostics,transfer=transfer,
        containment_violation=worst,parent_volume_relative_error=volume,
        solve_elapsed_s=time.perf_counter()-solve_start,elapsed_s=time.perf_counter()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    write(output/(level+"-summary.json"),report);print("Transport accepted",level,report["solve_elapsed_s"],flush=True)


def compare(output):
    p=check_inputs(output)
    recovered=p.get("linear_solver_recovery") is not None
    baseline=output/"original-summary.json" if recovered else PLUME/"summary.json"
    reports=[accepted(baseline),accepted(output/"middle-summary.json"),accepted(output/"fine-summary.json")]
    windreport=accepted(output/"wind-summary.json")
    g=read(output/"geometry.npz");domain=create(g["coordinates"],g["cells"]);data=mesh_data(domain)
    fields=[];mapping=[]
    baseline_state=output/"original-state.npz" if recovered else PLUME/"state.npz"
    for path in [baseline_state,output/"middle-state.npz",output/"fine-state.npz"]:
        values,audit=mapped_fields(read(path),domain);fields.append(values);mapping.append(audit)
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-np.asarray(p["origin"])
    region=np.linalg.norm(data["vertices"].mean(1)-center,axis=1)<=40.
    s=dict(passed=True,status="completed",preparation=p,wind=windreport,
        scalar_reports=reports,mapping=mapping,wind_levels=p["wind_cells"],transport_cells=len(data["cells"]),
        numerical_solver_changed=recovered,geometry_changed=False,source_changed=False,
        true_error_established=False,mesh_convergence_established=False,city_accuracy_established=False)
    for name,index in [("concentration",0),("flux",1)]:
        arrays=[f[index] for f in fields]
        for prefix,mask in [("",np.ones(len(region),dtype=bool)),("source_region_",region)]:
            result=changes(*(a[mask] for a in arrays),data["volumes"][mask])
            result["reference"]="fixed original-wind field on the common fine transport mesh"
            s[prefix+name]=result
    if recovered:
        from tools.verification.dispersion_common_reference import reference_difference
        previous=Path(p["linear_solver_recovery"]["previous_study_root"])
        controls={}
        for name,oldpath,index in [("original",PLUME/"state.npz",0),("middle",previous/"middle-state.npz",1)]:
            oldfields,_=mapped_fields(read(oldpath),domain)
            controls[name]={label:reference_difference(oldfields[j],fields[index][j],data["volumes"])
                for j,label in enumerate(["concentration","flux"])}
        s["linear_recovery_controls"]=controls
        s["linear_recovery_controls_passed"]=all(v["relative_l2_difference"]<=1e-8
            for row in controls.values() for v in row.values())
        if not s["linear_recovery_controls_passed"]:
            raise RuntimeError("Linear correction materially changed an accepted transport control")
    s["contraction_screens"]={k:s[k]["increments_contract"] for k in [
        "concentration","flux","source_region_concentration","source_region_flux"]}
    s["all_contraction_screens_passed"]=all(s["contraction_screens"].values())
    check_inputs(output);write(output/"summary.json",s)
    print("Wind refinement increments",json.dumps({k:s[k] for k in ["concentration","source_region_concentration","contraction_screens"]}),flush=True)


def recover(output,previous):
    """Prepare three recomputed scalar controls with one linear-accuracy change."""
    runtime();output.mkdir(parents=True,exist_ok=True)
    old=json.loads((previous/"preparation.json").read_text())
    changed=[name for name,value in old["input_sha256"].items() if sha(Path(name))!=value]
    qp="dtcc_sim/advection_diffusion/_bounded_qp.py"
    if changed!=[qp]:raise RuntimeError("Recovery permits only the declared KKT linear accuracy change")
    if not (previous/"wind-summary.json").exists() or not (previous/"middle-summary.json").exists():
        raise RuntimeError("Accepted saved wind and middle transport controls required")
    p=json.loads(json.dumps(old))
    oldhash=p["input_sha256"][qp];p["input_sha256"][qp]=sha(Path(qp))
    for name in ["preparation.json","middle-summary.json","middle-state.npz","wind-summary.json","fine-wind.npz"]:
        path=previous/name;p["input_sha256"][str(path)]=sha(path)
    p["linear_solver_recovery"]=dict(previous_study_root=str(previous),
        changed_file=qp,previous_sha256=oldhash,current_sha256=sha(Path(qp)),
        modification="MUMPS factor reuse for three extended-residual corrections",
        equations_changed=False,acceptance_thresholds_changed=False,
        all_three_scalar_levels_recomputed=True,control_relative_l2_tolerance=1e-8)
    for name in ["geometry.npz","fine-wind.npz","wind-summary.json"]:
        shutil.copyfile(previous/name,output/name)
    if sha(output/"geometry.npz")!=p["geometry_sha256"]:raise RuntimeError("Recovery geometry changed")
    write(output/"preparation.json",p)
    print("Recovery protocol prepared; all three scalar levels must be recomputed",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","wind","original","middle","fine","compare","recover"])
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-wind-refinement"))
    parser.add_argument("--previous",type=Path,default=Path("output/verification/dispersion-wind-refinement"))
    args=parser.parse_args()
    if args.phase=="recover":recover(args.output,args.previous)
    elif args.phase=="prepare":prepare(args.output)
    elif args.phase=="wind":wind(args.output)
    elif args.phase in ["original","middle","fine"]:transport(args.output,args.phase)
    else:compare(args.output)
