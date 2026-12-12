"""Fixed residual marking on separated plumes with tenfold weaker diffusion."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path
import numpy as np
import ufl
from dolfinx import fem
from dtcc_sim.advection_diffusion import (
    BoundedAdvectionDiffusionSolver,BoundedAdvectionDiffusionParameters,TransportBoundary)
from dtcc_sim.advection_diffusion._bounded_kernel import geometry,rule,samples
from tools.verification.advection_diffusion_obstacle import obstacle_mesh
from tools.verification.dispersion_two_plume_fixture import (
    exact_data,statistics,exterior_mask,ORIGINS,AMPLITUDES,CONCENTRATION_SQUARED_NORM)
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.dispersion_residual_refinement import residual_scores
from tools.verification.dispersion_plume_refinement import refined
from tools.verification.dispersion_city_separation import state
from tools.verification.dispersion_wind_state import runtime


def coefficients(domain):
    x=ufl.SpatialCoordinate(domain)
    beta=ufl.as_vector((1+.1*x[1]**2,.05*x[2]**2,.02*x[0]**2))
    diffusion=.003+.0002*x[0]+.0001*x[1]+.0001*x[2]
    return beta,diffusion


def source_callback(x):
    return exact_data(x.T)[2]


def forcing_audit(domain):
    x=ufl.SpatialCoordinate(domain)
    beta,D=coefficients(domain)
    profile=0.
    for lo,amplitude in zip(ORIGINS,AMPLITUDES):
        hi=lo+1
        interior=ufl.And(ufl.And(ufl.And(ufl.gt(x[0],lo[0]),ufl.lt(x[0],hi[0])),
            ufl.And(ufl.gt(x[1],lo[1]),ufl.lt(x[1],hi[1]))),ufl.And(ufl.gt(x[2],lo[2]),ufl.lt(x[2],hi[2])))
        profile+=amplitude*ufl.conditional(interior,
            ufl.sin(np.pi*(x[0]-lo[0]))**4*ufl.sin(np.pi*(x[1]-lo[1]))**4*
            ufl.sin(np.pi*(x[2]-lo[2]))**4,0.)
    symbolic=ufl.div(beta*profile-D*ufl.grad(profile))
    data=mesh_data(domain);ref,lam,w=rule(8)
    physical=np.einsum("qv,tva->tqa",lam,data["vertices"])
    expanded=exact_data(physical)[2]
    independent=samples(symbolic,domain,ref).reshape(expanded.shape)
    error=float(abs(expanded-independent).max())
    scale=max(1.,float(abs(expanded).max()))
    if error/scale>1e-11:
        raise RuntimeError("Independently derived source formulas disagree")
    return dict(passed=True,maximum_absolute_difference=error,relative_difference=error/scale,
        method="NumPy expanded source versus independently differentiated UFL total-flux divergence")


def solve_case(domain,output,name):
    start=time.perf_counter()
    beta,D=coefficients(domain)
    boundaries=[TransportBoundary("concentration",selector=lambda p:np.isclose(p[0],0.),value=0.),
        TransportBoundary("outflow",selector=lambda p:np.isclose(p[0],6.)),
        TransportBoundary("closed",selector=lambda p:~(np.isclose(p[0],0.)|np.isclose(p[0],6.)))]
    params=BoundedAdvectionDiffusionParameters(lower_bound=0.,upper_bound=1.,
        quadrature_degree=8,source_quadrature_degree=18,max_iterations=100)
    solver=BoundedAdvectionDiffusionSolver(mesh=domain,velocity=beta,diffusivity=D,
        source=source_callback,boundaries=boundaries,params=params,output_dir=output/name)
    solver.simulate()
    values=state(solver)
    np.savez_compressed(output/(name+"-state.npz"),**values)
    report=dict(passed=solver.diagnostics["passed"],diagnostics=solver.diagnostics,
        elapsed_s=time.perf_counter()-start,geometry=statistics(domain))
    print("Benchmark solve accepted",name,report["elapsed_s"],flush=True)
    return values,report


def marking_scores(domain,values):
    data=mesh_data(domain)
    g=geometry(values["points"],values["cells"])
    c=values["concentration"][values["cells"]]
    gradient=np.einsum("tv,tva->ta",c,g["gradients"])
    diameter=np.max(np.stack([np.linalg.norm(data["vertices"][:,i]-data["vertices"][:,j],axis=1)
        for i in range(4) for j in range(i)],axis=1),axis=1)
    beta,D=coefficients(domain);scores={}
    for degree in (10,14):
        ref,lam,w=rule(degree)
        b=samples(beta,domain,ref).reshape(len(c),len(w),3)
        d=samples(D,domain,ref).reshape(len(c),len(w))
        cq=np.einsum("qv,tv->tq",lam,c)
        qq=np.einsum("qv,tva->tqa",lam,values["flux_vertices"])
        scores[degree]=residual_scores(qq,b,cq,gradient,d,data["volumes"],w,diameter)
    audit=float(abs(scores[10]-scores[14]).sum()/max(scores[14].sum(),1e-300))
    if not np.isfinite(audit) or audit>.01:
        raise RuntimeError("Exact-benchmark score integration failed")
    if scores[10].sum()<=0:raise RuntimeError("No residual available to mark")
    return scores,dict(degree=10,audit_degree=14,relative_l1_score_difference=audit)


def exact_norms(order):
    t,w=np.polynomial.legendre.leggauss(order)
    t=(t+1)/2;w=w/2
    concentration=flux=0.
    weights=np.einsum("i,j,k->ijk",w,w,w)
    for lo in ORIGINS:
        x,y,z=np.meshgrid(t+lo[0],t+lo[1],t+lo[2],indexing="ij")
        c,q,_=exact_data(np.stack((x,y,z),axis=-1))
        concentration+=float(np.sum(weights*c*c))
        flux+=float(np.sum(weights*np.sum(q*q,axis=-1)))
    return dict(concentration_squared=concentration,flux_squared=flux)


def exact_errors(values,degree):
    vertices=values["points"][values["cells"]]
    volume=values["volumes"]
    outside=exterior_mask(vertices)
    # Support alignment is certified separately; exterior exact fields are zero.
    cn=values["concentration"][values["cells"]];qn=values["flux_vertices"]
    cv=cn[outside];qv=qn[outside];v=volume[outside]
    ce=float(np.sum(v*(cv.sum(1)**2+(cv*cv).sum(1))/20))
    qe=float(np.sum(v*(np.sum(qv.sum(1)**2,axis=1)+np.sum(qv*qv,axis=(1,2)))/20))
    exterior=ce
    ref,lam,w=rule(degree)
    selected=np.flatnonzero(~outside)
    for start in range(0,len(selected),128):
        ids=selected[start:start+128]
        points=np.einsum("qv,tva->tqa",lam,vertices[ids])
        truth,flux,_=exact_data(points)
        c=np.einsum("qv,tv->tq",lam,cn[ids])
        q=np.einsum("qv,tva->tqa",lam,qn[ids])
        weight=6*volume[ids,None]*w
        ce+=float(np.sum(weight*(c-truth)**2))
        qe+=float(np.sum(weight*np.sum((q-flux)**2,axis=2)))
    return dict(concentration_squared_error=ce,flux_squared_error=qe,
        exact_exterior_concentration_squared_error=exterior,quadrature_degree=degree,
        analytic_exterior_cells=int(outside.sum()))


def study(output):
    runtime();output.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    report=dict(passed=False,status="in_progress",cases={},rule_changed=False,
        city_fine_fields_used=False,exact_errors_used_for_selection=False,numerical_solver_changed=False,
        problem="two separated C3 lobes, amplitudes .6/.9; tenfold weaker affine D; prescribed polynomial beta",
        protocol=dict(base_n=4,uniform_n=6,target_cells=29808,budget_tolerance=.005,
            score_degrees=[10,14],score_audit_tolerance=.01,error_degrees=[20,24],
            origins=ORIGINS.tolist(),amplitudes=AMPLITUDES.tolist(),diffusion_scale_relative_to_single_lobe=.1),
        score_source_sha256=hashlib.sha256(Path("tools/verification/dispersion_residual_refinement.py").read_bytes()).hexdigest())
    def progress():
        (output/"progress.json").write_text(json.dumps(report,indent=2)+"\n")
    progress()
    base,_=obstacle_mesh(4)
    report["forcing_audit"]=forcing_audit(base)
    base_values,base_report=solve_case(base,output,"base")
    report["cases"]["base"]=base_report;progress()
    scores,score_audit=marking_scores(base,base_values)
    ranking=np.argsort(-scores[10],kind="stable").astype(np.int32)
    target=29808
    base.topology.create_entities(1);base.topology.create_connectivity(3,1)
    low,high=1,len(ranking);count=len(ranking)//3;best=None;trials=[]
    for _ in range(14):
        candidate,edges=refined(base,ranking[:count])
        size=candidate.topology.index_map(3).size_local
        trials.append(dict(marked_cells=count,cells=size))
        difference=abs(size-target)
        if best is None or difference<best[0]:best=(difference,count)
        print("Exact budget trial",count,size,flush=True)
        if difference/target<=.005:break
        if size<target:low=count+1
        else:high=count-1
        if low>high:break
        count=(low+high)//2
    count=best[1];candidate,edges=refined(base,ranking[:count])
    parent,worst,volume_error=certify_nesting(base,candidate)
    if abs(len(parent)-target)/target>.005:raise RuntimeError("Matched benchmark budget missed")
    np.savez_compressed(output/"selection.npz",scores=scores[10],audit_scores=scores[14],
        marked=ranking[:count],coordinates=candidate.geometry.x,cells=np.asarray(candidate.geometry.dofmaps[0]))
    frozen=hashlib.sha256((output/"selection.npz").read_bytes()).hexdigest()
    report["selection"]=dict(target_cells=target,candidate_cells=len(parent),
        marked_cells=count,trials=trials,score_audit=score_audit,
        containment_violation=worst,parent_volume_relative_error=volume_error,
        frozen_sha256=frozen,exact_errors_available_at_selection=False)
    progress()
    candidate_values,candidate_report=solve_case(candidate,output,"residual")
    report["cases"]["residual"]=candidate_report;progress()
    uniform,_=obstacle_mesh(6)
    uniform_values,uniform_report=solve_case(uniform,output,"uniform")
    report["cases"]["uniform"]=uniform_report;progress()
    if hashlib.sha256((output/"selection.npz").read_bytes()).hexdigest()!=frozen:
        raise RuntimeError("Selected mesh changed before exact-error validation")
    n32,n48=exact_norms(32),exact_norms(48)
    analytic=CONCENTRATION_SQUARED_NORM
    if abs(n48["concentration_squared"]-analytic)/analytic>1e-12:
        raise RuntimeError("Exact concentration normalization failed")
    if abs(n32["flux_squared"]-n48["flux_squared"])/n48["flux_squared"]>1e-12:
        raise RuntimeError("Exact flux normalization failed")
    report["exact_norm_audit"]=dict(analytic_concentration_squared_norm=analytic,
        tensor_order32=n32,tensor_order48=n48,passed=True)
    for name,values in [("base",base_values),("residual",candidate_values),("uniform",uniform_values)]:
        a,b=exact_errors(values,20),exact_errors(values,24)
        disagreement=max(abs(a[key]-b[key])/max(b[key],1e-300)
            for key in ["concentration_squared_error","flux_squared_error"])
        if disagreement>1e-4 or not np.isfinite(disagreement):
            raise RuntimeError("Independent exact-error quadrature failed")
        report["cases"][name]["exact_error"]=dict(
            relative_concentration_l2_error=float(np.sqrt(b["concentration_squared_error"]/analytic)),
            relative_flux_l2_error=float(np.sqrt(b["flux_squared_error"]/n48["flux_squared"])),
            exterior_concentration_l2_error=float(np.sqrt(b["exact_exterior_concentration_squared_error"])),
            degree20=a,degree24=b,relative_squared_error_quadrature_disagreement=disagreement,
            true_error_against_manufactured_solution=True)
    base_error=report["cases"]["base"]["exact_error"]["relative_concentration_l2_error"]
    candidate_error=report["cases"]["residual"]["exact_error"]["relative_concentration_l2_error"]
    uniform_error=report["cases"]["uniform"]["exact_error"]["relative_concentration_l2_error"]
    report["accuracy_screens"]=dict(candidate_improves_base=candidate_error<base_error,
        candidate_improves_matched_uniform=candidate_error<uniform_error,
        candidate_flux_improves_base=report["cases"]["residual"]["exact_error"]["relative_flux_l2_error"]<report["cases"]["base"]["exact_error"]["relative_flux_l2_error"],
        candidate_flux_improves_matched_uniform=report["cases"]["residual"]["exact_error"]["relative_flux_l2_error"]<report["cases"]["uniform"]["exact_error"]["relative_flux_l2_error"])
    report.update(passed=True,status="completed",all_accuracy_screens_passed=all(report["accuracy_screens"].values()),
        candidate_to_uniform_error_ratio=candidate_error/uniform_error,
        elapsed_s=time.perf_counter()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        inference="One additional regime of the compact-profile family; no general estimator guarantee or city accuracy claim")
    progress();(output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Two-plume accuracy screens",json.dumps(report["accuracy_screens"]),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-residual-two-plume"))
    print(json.dumps(study(parser.parse_args().output)["accuracy_screens"]),flush=True)
