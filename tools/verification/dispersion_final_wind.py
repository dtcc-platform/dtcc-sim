"""Final same-transport-mesh wind comparison for experimental handoff."""
import argparse,hashlib,json,shutil
from pathlib import Path
import numpy as np
from tools.verification.dispersion_wind_refinement import wind,transport,check_inputs
from tools.verification.dispersion_frozen_refinement import read,create,cell_mapping,traces
from tools.verification.dispersion_wind_mixing import mapped_fields
from tools.verification.dispersion_common_reference import reference_difference
from tools.verification.dispersion_wind_state import runtime
from tools.verification.advection_diffusion_constrained_local import mesh_data

BASE=Path("output/verification/dispersion-new-wind-transport")
WINDS=Path("output/verification/dispersion-wind-refinement-corrected")
REFERENCE=Path("output/verification/dispersion-separation")
SOURCE=Path("output/verification/dispersion-city/point-scenario.json")
PACKAGE=Path("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,s):p.write_text(json.dumps(s,indent=2)+"\n")


def trend(previous,current,new,reference,volumes):
    """Measure two wind steps on one fixed field norm with independent audits."""
    first=reference_difference(previous,current,volumes)
    second=reference_difference(current,new,volumes)
    scale=reference_difference(reference,current,volumes)
    total=reference_difference(previous,new,volumes)
    n=scale["reference_l2_norm"];a=first["absolute_l2_difference"];b=second["absolute_l2_difference"]
    return dict(first_increment_relative_l2=a/n,second_increment_relative_l2=b/n,
        second_to_first_increment_ratio=b/a if a>0 else None,increments_contract=bool(b<a),
        latest_change_relative_to_current=second["relative_l2_difference"],
        combined_increment_relative_l2=total["absolute_l2_difference"]/n,
        fixed_reference_l2_norm=n,
        independent_squared_norm_relative_disagreement=max(x["independent_squared_norm_relative_disagreement"]
            for x in [first,second,scale,total]),
        true_error_established=False,mesh_convergence_established=False)


def prepare(output):
    runtime();output.mkdir(parents=True,exist_ok=True)
    old=json.loads((BASE/"summary.json").read_text())
    p0=json.loads((WINDS/"preparation.json").read_text())
    val=json.loads(Path("docs/validation/dispersion-new-wind-transport.json").read_text())
    if not old["passed"] or old["status"]!="completed" or not all(old["diagnostics"]["checks"].values()):
        raise RuntimeError("Accepted latest fixed-wind transport evidence required")
    inputs=[BASE/n for n in ["summary.json","state.npz","geometry.npz","certified-links.npz"]]
    inputs += [WINDS/n for n in ["preparation.json","original-state.npz","fine-wind.npz"]]
    inputs += [REFERENCE/n for n in ["coarse-wind.npz","refined-wind.npz","base-phase.json"]]
    inputs += [SOURCE,PACKAGE,Path("docs/validation/dispersion-new-wind-transport.json")]
    for name,value in old["diagnostics"]["provenance"]["numerical_source_sha256"].items():
        p=Path("dtcc_sim/advection_diffusion")/name
        if sha(p)!=value:raise RuntimeError("Accepted scalar numerical backend changed")
        inputs.append(p)
    for name,value in p0["input_sha256"].items():
        if name.startswith("dtcc_sim/"):
            if sha(Path(name))!=value:raise RuntimeError("Accepted wind numerical backend changed")
            inputs.append(Path(name))
    for name,value in val["verification_source_sha256"].items():
        if sha(Path(name))!=value:raise RuntimeError("Verified transfer/comparison source changed")
        inputs.append(Path(name))
    for name in ["state.npz","geometry.npz","certified-links.npz"]:
        if sha(BASE/name)!=val["generated_sha256"][name]:raise RuntimeError("Accepted scalar/geometry changed")
    shutil.copyfile(BASE/"geometry.npz",output/"geometry.npz")
    p=dict(passed=True,input_sha256={str(p):sha(p) for p in inputs},
        geometry_sha256=sha(output/"geometry.npz"),boundary_areas=p0["boundary_areas"],
        origin=p0["origin"],wind_parameters=p0["wind_parameters"],
        scalar_parameters=p0["scalar_parameters"],molecular=p0["molecular"],schmidt=p0["schmidt"],
        wind_cells=[35951,169218,226411],transport_cells=226411,
        fixed_reference="original-wind169218 scalar field represented exactly on common226411 mesh",
        scope="One final same-mesh wind step and experimental handoff; no accuracy/convergence guarantee")
    write(output/"preparation.json",p);check_inputs(output)
    print("Final common-mesh comparison prepared",p["wind_cells"],flush=True)


def compare(output):
    runtime();p=check_inputs(output)
    baseline=json.loads((BASE/"summary.json").read_text())
    middle=json.loads((output/"middle-summary.json").read_text())
    fine=json.loads((output/"fine-summary.json").read_text())
    windreport=json.loads((output/"wind-summary.json").read_text())
    for r in [baseline,middle,fine]:
        if not r["passed"] or not all(r["diagnostics"]["checks"].values()):raise RuntimeError("Scalar checks failed")
        if r["diagnostics"]["parameters"]!=p["scalar_parameters"]:raise RuntimeError("Scalar parameters changed")
    if not windreport["passed"] or sha(output/"fine-wind.npz")!=windreport["checkpoint_sha256"]:
        raise RuntimeError("New accepted wind checkpoint required")
    g=read(output/"geometry.npz");domain=create(g["coordinates"],g["cells"]);data=mesh_data(domain)
    saved=read(BASE/"state.npz")
    current,mapping=mapped_fields(saved,domain)
    _,to_saved=cell_mapping(saved,domain)
    oldlinks=read(BASE/"certified-links.npz")["original"][to_saved]
    original=traces(read(WINDS/"original-state.npz"),data["vertices"],oldlinks)
    previous,previous_mapping=mapped_fields(read(output/"middle-state.npz"),domain)
    new,new_mapping=mapped_fields(read(output/"fine-state.npz"),domain)
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-np.asarray(p["origin"])
    region=np.linalg.norm(data["vertices"].mean(1)-center,axis=1)<=40.
    s=dict(passed=True,status="completed",preparation=p,wind=windreport,
        scalar_reports=dict(previous=middle,current=baseline,new=fine),
        mapping=dict(previous=previous_mapping,current=mapping,new=new_mapping),
        wind_cells=p["wind_cells"],transport_cells=len(region),
        numerical_solver_changed=False,geometry_changed=False,source_changed=False,
        true_error_established=False,mesh_convergence_established=False,
        experimental_scope=True,additional_meshes_launched=False)
    for name,index in [("concentration",0),("flux",1)]:
        for prefix,mask in [("",np.ones(len(region),dtype=bool)),("source_region_",region)]:
            s[prefix+name]=trend(previous[index][mask],current[index][mask],new[index][mask],
                original[index][mask],data["volumes"][mask])
    s["contraction_screens"]={k:s[k]["increments_contract"] for k in [
        "concentration","flux","source_region_concentration","source_region_flux"]}
    s["all_contraction_screens_passed"]=all(s["contraction_screens"].values())
    check_inputs(output);write(output/"summary.json",s)
    print("Final wind comparison",json.dumps({k:s[k] for k in [
        "concentration","source_region_concentration","contraction_screens"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["prepare","wind","middle","fine","compare"])
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-final-wind"))
    args=parser.parse_args()
    if args.phase=="prepare":prepare(args.output)
    elif args.phase=="wind":wind(args.output)
    elif args.phase in ["middle","fine"]:transport(args.output,args.phase)
    else:compare(args.output)
