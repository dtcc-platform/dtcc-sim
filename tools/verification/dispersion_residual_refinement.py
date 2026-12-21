"""Coarse-only cell-size-weighted constitutive residual transport refinement."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tools.verification.dispersion_frozen_refinement import (
    REFERENCE,SOURCE,read,create,cell_mapping,traces,study)
from tools.verification.dispersion_plume_refinement import SOURCE_FOCUSED,refined
from tools.verification.dispersion_common_reference import PLUME,require_accepted,reference_difference
from tools.verification.dispersion_wind_state import runtime,load
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.advection_diffusion_constrained_wake import restrict_mixing
from dtcc_sim.advection_diffusion._bounded_kernel import geometry,rule,samples

VALIDATION=Path("output/verification/dispersion-common-reference")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def residual_scores(q,beta,c,gradient,D,volumes,weights,diameters):
    """Integrate h^2*D^-1*|q-beta*c+D*grad(c)|^2 on each tetrahedron."""
    arrays=(q,beta,c,gradient,D,volumes,weights,diameters)
    if not all(np.isfinite(a).all() for a in arrays):
        raise ValueError("Residual inputs must be finite")
    if np.any(D<=0) or np.any(volumes<=0) or np.any(diameters<=0):
        raise ValueError("Diffusivity, cell volumes and diameters must be positive")
    residual=q-beta*c[...,None]+D[...,None]*gradient[:,None,:]
    density=np.sum(residual*residual,axis=2)/D
    return 6*volumes*diameters**2*np.einsum("q,tq->t",weights,density)


def coarse_scores():
    runtime()
    coarse,_,u0,D0,params,_=load(REFERENCE/"coarse-wind.npz")
    old=read(REFERENCE/"geometry.npz")
    domain=create(old["refined_coordinates"],old["refined_cells"])
    parent,_,_=certify_nesting(coarse,domain)
    u,D,transfer=restrict_mixing(u0,D0,domain,parent,coarse,params,relative_tolerance=1e-10)
    saved=read(REFERENCE/"frozen_wind-state.npz")
    data=mesh_data(domain)
    cvertices,qvertices=traces(saved,data["vertices"],cell_mapping(saved,domain)[1])
    g=geometry(data["points"],data["cells"])
    gradient=np.einsum("tv,tva->ta",cvertices,g["gradients"])
    diameter=np.max(np.stack([np.linalg.norm(data["vertices"][:,i]-data["vertices"][:,j],axis=1)
        for i in range(4) for j in range(i)],axis=1),axis=1)
    result={}
    for degree in (10,14):
        ref,lam,w=rule(degree)
        beta=samples(u,domain,ref).reshape(len(parent),len(w),3)
        diffusion=samples(D,domain,ref).reshape(len(parent),len(w))
        cq=np.einsum("qv,tv->tq",lam,cvertices)
        qq=np.einsum("qv,tva->tqa",lam,qvertices)
        result[degree]=residual_scores(qq,beta,cq,gradient,diffusion,data["volumes"],w,diameter)
    audit=float(abs(result[10]-result[14]).sum()/max(result[14].sum(),1e-300))
    if audit>.01 or not np.isfinite(audit):
        raise RuntimeError(f"Residual-score quadrature audit failed: {audit}")
    return domain,result,dict(degree=10,audit_degree=14,relative_l1_score_disagreement=audit,
        score_sum=float(result[10].sum()),transfer=transfer,
        formula="h_T^2 integral_T |q-beta*c+D*grad(c)|^2/D",
        certified_error_estimator=False,fine_scalar_fields_used=False)


def prepare(output,target):
    runtime();output.mkdir(parents=True,exist_ok=True)
    domain,scores,audit=coarse_scores()
    score=scores[10];ranking=np.argsort(-score,kind="stable").astype(np.int32)
    domain.topology.create_entities(1);domain.topology.create_connectivity(3,1)
    low,high=1,len(ranking);count=min(15000,len(ranking))
    trials=[];best=None
    for _ in range(14):
        child,edges=refined(domain,ranking[:count])
        size=child.topology.index_map(3).size_local
        trials.append(dict(marked_cells=count,cells=size))
        difference=abs(size-target)
        if best is None or difference<best[0]:best=(difference,count)
        print("Budget trial",count,size,flush=True)
        if difference/target<=.005:break
        if size<target:low=count+1
        else:high=count-1
        if low>high:break
        count=(low+high)//2
    count=best[1];child,edges=refined(domain,ranking[:count])
    parent,worst,volume_error=certify_nesting(domain,child)
    if abs(len(parent)-target)/target>.005:
        raise RuntimeError("Residual candidate missed the half-percent cell budget")
    np.savez_compressed(output/"geometry.npz",coordinates=child.geometry.x,
        cells=np.asarray(child.geometry.dofmaps[0]),marked=ranking[:count],edges=edges,
        scores=scores[10],audit_scores=scores[14])
    report=dict(new_cells=len(parent),previous_cells=len(ranking),marked_cells=count,
        target_cells=target,relative_cell_budget_difference=abs(len(parent)-target)/target,
        containment_violation=worst,parent_volume_relative_error=volume_error,
        previous_state_sha256=sha(REFERENCE/"frozen_wind-state.npz"),source_sha256=sha(SOURCE),
        coarse_wind_sha256=sha(REFERENCE/"coarse-wind.npz"),coarse_geometry_sha256=sha(REFERENCE/"geometry.npz"),
        selection="Rank h^2-weighted constitutive residual from the accepted preceding solution; fixed rule, no fine scalar data",
        fine_scalar_fields_used_for_selection=False,retrospective_indicator=False,
        residual_audit=audit,trials=trials,
        selected_score_fraction=float(score[ranking[:count]].sum()/score.sum()),
        frozen_geometry_sha256=sha(output/"geometry.npz"))
    # Persist the chosen mesh before reading comparison-only geometry.
    (output/"selection.json").write_text(json.dumps(report,indent=2)+"\n")
    source_marks=read(SOURCE_FOCUSED/"geometry.npz")["marked"]
    plume_marks=read(PLUME/"geometry.npz")["marked"]
    overlay,_=refined(domain,np.unique(np.r_[source_marks,plume_marks,ranking[:count]]).astype(np.int32))
    rg=read(VALIDATION/"geometry.npz");reference=create(rg["coordinates"],rg["cells"])
    _,wr,vr=certify_nesting(reference,overlay)
    _,wc,vc=certify_nesting(child,overlay)
    np.savez_compressed(output/"overlay-geometry.npz",coordinates=overlay.geometry.x,
        cells=np.asarray(overlay.geometry.dofmaps[0]))
    report["overlay"]=dict(cells=overlay.topology.index_map(3).size_local,
        reference_containment=wr,reference_volume_error=vr,candidate_containment=wc,candidate_volume_error=vc,
        integration_only=True)
    try:
        certify_nesting(child,reference)
    except RuntimeError:
        report["reference_uniformly_finer_than_candidate"]=False
    else:
        report["reference_uniformly_finer_than_candidate"]=True
    if sha(output/"geometry.npz")!=report["frozen_geometry_sha256"]:
        raise RuntimeError("Selection changed during comparison-only geometry work")
    (output/"preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Coarse-only preparation",json.dumps(report),flush=True)


def solve(output):
    runtime()
    prep=json.loads((output/"preparation.json").read_text())
    for path,key in [(output/"geometry.npz","frozen_geometry_sha256"),
                     (REFERENCE/"coarse-wind.npz","coarse_wind_sha256"),
                     (REFERENCE/"geometry.npz","coarse_geometry_sha256")]:
        if sha(path)!=prep[key]:raise RuntimeError("Frozen coarse-only selection inputs changed")
    return study(output)


def compare(output):
    runtime()
    current=require_accepted(output);require_accepted(VALIDATION)
    prep=json.loads((output/"preparation.json").read_text())
    overlay_data=read(output/"overlay-geometry.npz")
    overlay=create(overlay_data["coordinates"],overlay_data["cells"])
    data=mesh_data(overlay);vertices=data["vertices"];volumes=data["volumes"]
    fields={};certificates={}
    for name,directory in [("reference",VALIDATION),("candidate",output)]:
        saved=read(directory/"state.npz");g=read(directory/"geometry.npz")
        domain=create(g["coordinates"],g["cells"])
        parent,worst,error=certify_nesting(domain,overlay)
        _,mapping=cell_mapping(saved,domain)
        fields[name]=traces(saved,vertices,mapping[parent])
        certificates[name]=dict(containment_violation=worst,parent_volume_relative_error=error)
    cr,qr=fields["reference"];cc,qc=fields["candidate"]
    origin=read(REFERENCE/"base-state.npz")["origin"]
    center=np.array(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-origin
    inside=np.linalg.norm(vertices.mean(1)-center,axis=1)<=40.
    concentration=reference_difference(cr,cc,volumes)
    previous=json.loads((VALIDATION/"comparison.json").read_text())
    expected=previous["cases"]["plume_focused"]["concentration"]["reference_l2_norm"]
    error=abs(concentration["reference_l2_norm"]-expected)/expected
    if error>1e-9:raise RuntimeError("Reference norm changed under exact overlay integration")
    report=dict(passed=True,concentration=concentration,flux=reference_difference(qr,qc,volumes),
        source_region_concentration=reference_difference(cr[inside],cc[inside],volumes[inside]),
        outside_source_region_concentration=reference_difference(cr[~inside],cc[~inside],volumes[~inside]),
        geometry=certificates,reference_norm_reintegration_relative_disagreement=error,
        reference_uniformly_finer_than_candidate=prep["reference_uniformly_finer_than_candidate"],
        overlay_cells=len(volumes),fine_scalar_fields_used_for_selection=False,
        numerical_reference_exact=False,true_error_established=False,
        city_mesh_convergence_established=False,transport_elapsed_s=current["solve_elapsed_s"])
    (output/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Coarse-only comparison",json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-residual-refinement"))
    parser.add_argument("--target-cells",type=int,default=169218)
    parser.add_argument("phase",choices=("prepare","solve","compare"))
    args=parser.parse_args()
    if args.phase=="prepare":prepare(args.output,args.target_cells)
    elif args.phase=="solve":solve(args.output)
    else:compare(args.output)
