"""Matched-budget retrospective plume placement with the original wind fixed."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from dolfinx import mesh as dm
from tools.verification.dispersion_frozen_refinement import (
    REFERENCE,SOURCE,read,create,cell_mapping,traces,study)
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
from tools.verification.dispersion_wind_state import runtime
from tools.verification.dispersion_city_separation import inner

SOURCE_FOCUSED=Path("output/verification/dispersion-frozen-refinement")


def aggregate_change(parent,energy,count):
    parent=np.asarray(parent)
    energy=np.asarray(energy)
    if len(parent)!=len(energy) or np.any(parent<0) or np.any(parent>=count):
        raise ValueError("Increment parent indices are invalid")
    if not np.isfinite(energy).all() or np.any(energy<0):
        raise ValueError("Squared increment contributions must be finite and nonnegative")
    return np.bincount(parent,weights=energy,minlength=count)


def refined(domain,marked):
    edges=dm.compute_incident_entities(domain.topology,marked.astype(np.int32),3,1)
    result,_,_=dm.refine(domain,edges,option=dm.RefinementOption.parent_cell_and_facet)
    return result,edges


def prepare(output):
    runtime();output.mkdir(parents=True,exist_ok=True)
    accepted=json.loads((SOURCE_FOCUSED/"summary.json").read_text())
    if not accepted["passed"] or accepted["status"]!="completed":
        raise RuntimeError("Accepted source-focused fine solution required")
    previous_saved=read(REFERENCE/"frozen_wind-state.npz")
    source_fine=read(SOURCE_FOCUSED/"state.npz")
    links=read(SOURCE_FOCUSED/"certified-links.npz")
    vertices=source_fine["points"][source_fine["cells"]]
    c1,_=traces(previous_saved,vertices,links["parent_previous_saved"])
    delta=source_fine["concentration"][source_fine["cells"]]-c1
    energy=source_fine["volumes"]*(delta.sum(1)**2+(delta*delta).sum(1))/20
    score_saved=aggregate_change(links["parent_previous_saved"],energy,len(previous_saved["cells"]))
    old=read(REFERENCE/"geometry.npz")
    previous=create(old["refined_coordinates"],old["refined_cells"])
    _,mapping=cell_mapping(previous_saved,previous)
    score=score_saved[mapping]
    ranking=np.argsort(-score,kind="stable").astype(np.int32)
    previous.topology.create_entities(1);previous.topology.create_connectivity(3,1)
    target=len(source_fine["cells"])
    source_prep=read(SOURCE_FOCUSED/"geometry.npz")
    low,high=1,len(ranking);count=len(source_prep["marked"])
    trials=[];best=None
    for _ in range(14):
        child,edges=refined(previous,ranking[:count])
        size=child.topology.index_map(3).size_local
        difference=abs(size-target)
        trials.append(dict(marked_cells=count,cells=size))
        if best is None or difference<best[0]:
            best=(difference,count)
        print("Budget trial",count,size,flush=True)
        if difference/target<=.005:
            break
        if size<target:low=count+1
        else:high=count-1
        if low>high:break
        count=(low+high)//2
    count=best[1];child,edges=refined(previous,ranking[:count])
    parent,worst,volume=certify_nesting(previous,child)
    size=len(parent)
    if abs(size-target)/target>.01:
        raise RuntimeError("No mesh within 1% of comparison cell budget")
    np.savez_compressed(output/"geometry.npz",coordinates=child.geometry.x,
        cells=np.asarray(child.geometry.dofmaps[0]),marked=ranking[:count],edges=edges,
        previous_cell_scores=score)
    report=dict(previous_cells=len(mapping),new_cells=size,marked_cells=count,target_cells=target,
        relative_cell_budget_difference=abs(size-target)/target,
        containment_violation=worst,parent_volume_relative_error=volume,
        captured_previous_squared_change_fraction=float(score[ranking[:count]].sum()/score.sum()),
        previous_state_sha256=hashlib.sha256((REFERENCE/"frozen_wind-state.npz").read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        indicator_reference_state_sha256=hashlib.sha256((SOURCE_FOCUSED/"state.npz").read_bytes()).hexdigest(),
        selection="Rank preceding-mesh cells by summed exact squared fine-minus-preceding concentration increment; no mandatory source sphere",
        retrospective_indicator=True,certified_error_estimator=False,trials=trials)
    # A union of edge markings is accepted as a common mesh only after geometry certification.
    source_marked=source_prep["marked"].astype(np.int32)
    union_marked=np.union1d(source_marked,ranking[:count]).astype(np.int32)
    common,common_edges=refined(previous,union_marked)
    source_geometry=create(source_prep["coordinates"],source_prep["cells"])
    try:
        parent_source,ws,vs=certify_nesting(source_geometry,common)
        parent_plume,wp,vp=certify_nesting(child,common)
    except RuntimeError as error:
        report["common_geometry"]=dict(passed=False,error=str(error))
    else:
        np.savez_compressed(output/"common-geometry.npz",coordinates=common.geometry.x,
            cells=np.asarray(common.geometry.dofmaps[0]),edges=common_edges)
        report["common_geometry"]=dict(passed=True,cells=len(parent_source),
            source_containment=ws,source_volume_error=vs,plume_containment=wp,plume_volume_error=vp)
    (output/"preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Prepared placement comparison",json.dumps(report),flush=True)

def solve(output):
    runtime()
    prep=json.loads((output/"preparation.json").read_text())
    if not prep["common_geometry"]["passed"]:
        raise RuntimeError("Certified common geometry required before the placement solve")
    actual=hashlib.sha256((SOURCE_FOCUSED/"state.npz").read_bytes()).hexdigest()
    if actual!=prep["indicator_reference_state_sha256"]:
        raise RuntimeError("The indicator reference solution changed")
    return study(output)


def compare(output):
    runtime()
    for directory in (SOURCE_FOCUSED,output):
        accepted=json.loads((directory/"summary.json").read_text())
        if not accepted["passed"] or accepted["status"]!="completed":
            raise RuntimeError("Both placement solutions must be accepted before comparison")
    a=read(SOURCE_FOCUSED/"state.npz");b=read(output/"state.npz")
    prep=json.loads((output/"preparation.json").read_text())
    if not prep["common_geometry"]["passed"]:
        raise RuntimeError("A certified common mesh is required for exact placement comparison")
    geom=read(output/"common-geometry.npz");common=create(geom["coordinates"],geom["cells"])
    ga=read(SOURCE_FOCUSED/"geometry.npz");gb=read(output/"geometry.npz")
    da=create(ga["coordinates"],ga["cells"]);db=create(gb["coordinates"],gb["cells"])
    pa,wa,va=certify_nesting(da,common);pb,wb,vb=certify_nesting(db,common)
    _,mapa=cell_mapping(a,da);_,mapb=cell_mapping(b,db)
    data=mesh_data(common);vertices=data["vertices"];volume=data["volumes"]
    ca,qa=traces(a,vertices,mapa[pa]);cb,qb=traces(b,vertices,mapb[pb])
    def metrics(x,y,weights=volume):
        square=inner(x-y,x-y,weights)
        reference=inner(x,x,weights)
        a0=(5+3*np.sqrt(5))/20;b0=(5-np.sqrt(5))/20
        lam=np.full((4,4),b0);np.fill_diagonal(lam,a0)
        values=np.einsum("qv,tv...->tq...",lam,x-y)
        squared=values*values
        if squared.ndim==3:squared=squared.sum(axis=2)
        audit=float(np.sum(weights[:,None]*squared/4))
        discrepancy=abs(audit-square)/max(square,1e-300)
        if discrepancy>1e-10 or not np.isfinite(discrepancy):
            raise RuntimeError("Independent common-mesh cubature disagreement")
        return dict(relative_l2_difference=float(np.sqrt(square/reference)),
            reference="source-focused field L2 norm on the certified common mesh",
            independent_squared_norm_relative_disagreement=discrepancy)
    origin=read(REFERENCE/"base-state.npz")["origin"]
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-origin
    radius=np.linalg.norm(vertices.mean(1)-center,axis=1)
    delta=ca-cb
    energy=volume*(delta.sum(1)**2+(delta*delta).sum(1))/20
    inside=radius<=40.
    report=dict(passed=True,concentration=metrics(ca,cb),flux=metrics(qa,qb),
        source_region_concentration=metrics(ca[inside],cb[inside],volume[inside]),
        outside_source_region_concentration=metrics(ca[~inside],cb[~inside],volume[~inside]),
        common_cells=len(volume),common_geometry_certified=True,
        geometry=dict(source_containment=wa,source_volume_error=va,plume_containment=wb,plume_volume_error=vb),
        outside_40m_squared_placement_difference_fraction=float(energy[radius>=40].sum()/energy.sum()),
        true_error_reference_available=False,accuracy_improvement_established=False)
    (output/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Placement comparison",json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-plume-refinement"))
    parser.add_argument("phase",choices=("prepare","solve","compare"))
    args=parser.parse_args()
    if args.phase=="prepare":prepare(args.output)
    elif args.phase=="solve":solve(args.output)
    else:compare(args.output)
