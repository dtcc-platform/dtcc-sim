"""Initial two-step exact-error trend for unchanged coarse-only residual marking."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
import numpy as np
from tools.verification.dispersion_residual_exact import (
    solve_case,marking_scores,exact_norms,exact_errors)
from tools.verification.dispersion_frozen_refinement import read,create,cell_mapping,traces
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.dispersion_plume_refinement import refined
from tools.verification.dispersion_wind_state import runtime

BASELINE=Path("output/verification/dispersion-residual-exact")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scoring_state(saved,domain):
    """Restore nodal c and per-cell affine q on a reconstructed mesh."""
    data=mesh_data(domain);ids,mapping=cell_mapping(saved,domain)
    c,q=traces(saved,data["vertices"],mapping)
    concentration=saved["concentration"][ids]
    error=float(abs(c-concentration[data["cells"]]).max())
    if error>1e-12:
        raise RuntimeError("Remapping changed the preceding concentration field")
    return dict(points=data["points"],cells=data["cells"],concentration=concentration,
        flux_vertices=q,volumes=data["volumes"]),dict(
        maximum_nodal_trace_difference=error,saved_cells=len(saved["cells"]),
        bijective_node_and_cell_mapping=True,full_affine_flux_preserved=True)


def trend_metrics(adaptive_errors,uniform_errors):
    a=np.asarray(adaptive_errors,dtype=float);u=np.asarray(uniform_errors,dtype=float)
    if a.ndim!=1 or u.shape!=a.shape or len(a)<3:
        raise ValueError("Use matching errors for at least three levels")
    if not np.isfinite(a).all() or not np.isfinite(u).all() or np.any(a<=0) or np.any(u<=0):
        raise ValueError("Exact errors must be finite and positive")
    return dict(adaptive_successive_error_ratios=(a[1:]/a[:-1]).tolist(),
        uniform_successive_error_ratios=(u[1:]/u[:-1]).tolist(),
        adaptive_errors_decrease=bool(np.all(a[1:]<a[:-1])),
        uniform_errors_decrease=bool(np.all(u[1:]<u[:-1])),
        adaptive_to_uniform_error_ratios=(a/u).tolist(),
        adaptive_beats_uniform_at_refined_levels=bool(np.all(a[1:]<u[1:])),
        formal_mesh_order_claimed=False,asymptotic_convergence_established=False)


def study(output):
    runtime();output.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    old=json.loads((BASELINE/"summary.json").read_text())
    if not old["passed"] or old["status"]!="completed":
        raise RuntimeError("Accepted first exact benchmark required")
    for name in ["base","residual","uniform"]:
        if not old["cases"][name]["passed"] or not all(old["cases"][name]["diagnostics"]["checks"].values()):
            raise RuntimeError("Prior benchmark numerical checks failed")
    report=dict(passed=False,status="in_progress",cases={},rule_changed=False,
        exact_errors_used_for_selection=False,city_fields_used=False,numerical_solver_changed=False,
        baseline_summary_sha256=sha(BASELINE/"summary.json"),
        baseline_l1_state_sha256=sha(BASELINE/"residual-state.npz"),
        target_cells=70656,planned_adaptive_levels=2)
    def progress():
        (output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress()
    oldmesh=read(BASELINE/"selection.npz")
    domain=create(oldmesh["coordinates"],oldmesh["cells"])
    previous=read(BASELINE/"residual-state.npz")
    mapped,map_audit=scoring_state(previous,domain)
    report["preceding_field_mapping"]=map_audit
    scores,audit=marking_scores(domain,mapped)
    ranking=np.argsort(-scores[10],kind="stable").astype(np.int32)
    domain.topology.create_entities(1);domain.topology.create_connectivity(3,1)
    target=70656;low,high=1,len(ranking);count=max(1,len(ranking)//8);best=None;trials=[]
    for _ in range(15):
        candidate,edges=refined(domain,ranking[:count])
        size=candidate.topology.index_map(3).size_local
        trials.append(dict(marked_cells=count,cells=size))
        difference=abs(size-target)
        if best is None or difference<best[0]:best=(difference,count)
        print("Convergence budget trial",count,size,flush=True)
        if difference/target<=.005:break
        if size<target:low=count+1
        else:high=count-1
        if low>high:break
        count=(low+high)//2
    count=best[1];candidate,edges=refined(domain,ranking[:count])
    parent,worst,volume_error=certify_nesting(domain,candidate)
    if abs(len(parent)-target)/target>.005:
        raise RuntimeError("Second-level matched budget missed")
    np.savez_compressed(output/"selection-L2.npz",scores=scores[10],audit_scores=scores[14],
        marked=ranking[:count],edges=edges,parent=parent,
        coordinates=candidate.geometry.x,cells=np.asarray(candidate.geometry.dofmaps[0]))
    frozen=sha(output/"selection-L2.npz")
    report["selection"]=dict(candidate_cells=len(parent),target_cells=target,marked_cells=count,
        score_audit=audit,trials=trials,containment_violation=worst,parent_volume_relative_error=volume_error,
        frozen_sha256=frozen,exact_errors_available_at_selection=False,
        selected_score_fraction=float(scores[10][ranking[:count]].sum()/scores[10].sum()))
    progress()
    adaptive,new_report=solve_case(candidate,output,"residual-L2")
    report["cases"]["residual-L2"]=new_report;progress()
    uniform,_=obstacle_mesh(8)
    control,control_report=solve_case(uniform,output,"uniform-n8")
    report["cases"]["uniform-n8"]=control_report;progress()
    if sha(output/"selection-L2.npz")!=frozen:
        raise RuntimeError("Second-level selection changed before exact-error audit")
    expected_params=old["cases"]["residual"]["diagnostics"]["parameters"]
    for value in report["cases"].values():
        if value["diagnostics"]["parameters"]!=expected_params:
            raise RuntimeError("Numerical parameters changed between refinement levels")
    norm32,norm48=exact_norms(32),exact_norms(48);analytic=(35/128)**3
    if abs(norm48["concentration_squared"]-analytic)/analytic>1e-12 or abs(norm32["flux_squared"]-norm48["flux_squared"])/norm48["flux_squared"]>1e-12:
        raise RuntimeError("Exact normalizations failed")
    for name,values in [("residual-L2",adaptive),("uniform-n8",control)]:
        a,b=exact_errors(values,20),exact_errors(values,24)
        discrepancy=max(abs(a[key]-b[key])/b[key]
            for key in ["concentration_squared_error","flux_squared_error"])
        if not np.isfinite(discrepancy) or discrepancy>1e-4:
            raise RuntimeError("Successive-level error quadrature failed")
        report["cases"][name]["exact_error"]=dict(
            relative_concentration_l2_error=float(np.sqrt(b["concentration_squared_error"]/analytic)),
            relative_flux_l2_error=float(np.sqrt(b["flux_squared_error"]/norm48["flux_squared"])),
            exterior_concentration_l2_error=float(np.sqrt(b["exact_exterior_concentration_squared_error"])),
            degree20=a,degree24=b,relative_squared_error_quadrature_disagreement=discrepancy,
            true_error_against_manufactured_solution=True)
    # Reaudit the serialized first adaptive level before combining the curve.
    replay=exact_errors(previous,24)
    old_error=old["cases"]["residual"]["exact_error"]["relative_concentration_l2_error"]
    replay_error=float(np.sqrt(replay["concentration_squared_error"]/analytic))
    if abs(replay_error-old_error)/old_error>1e-9:
        raise RuntimeError("Reused first-level exact error changed")
    report["reused_level_error_relative_disagreement"]=abs(replay_error-old_error)/old_error
    report["adaptive_sequence"]=[old["cases"]["base"],old["cases"]["residual"],report["cases"]["residual-L2"]]
    report["uniform_sequence"]=[old["cases"]["base"],old["cases"]["uniform"],report["cases"]["uniform-n8"]]
    for field in ["concentration","flux"]:
        key=f"relative_{field}_l2_error"
        report[field+"_trend"]=trend_metrics(
            [case["exact_error"][key] for case in report["adaptive_sequence"]],
            [case["exact_error"][key] for case in report["uniform_sequence"]])
    report["accuracy_screens"]=dict(
        concentration_decreases=report["concentration_trend"]["adaptive_errors_decrease"],
        flux_decreases=report["flux_trend"]["adaptive_errors_decrease"],
        concentration_beats_matched_uniform=report["concentration_trend"]["adaptive_beats_uniform_at_refined_levels"],
        flux_beats_matched_uniform=report["flux_trend"]["adaptive_beats_uniform_at_refined_levels"])
    report.update(passed=True,status="completed",all_accuracy_screens_passed=all(report["accuracy_screens"].values()),
        elapsed_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        inference="Initial two-step error trend on one exact fixture; no general bound or city-accuracy claim")
    progress();(output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Convergence result",json.dumps({k:report[k] for k in ["concentration_trend","flux_trend","accuracy_screens"]}),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-residual-convergence"))
    study(parser.parse_args().output)
