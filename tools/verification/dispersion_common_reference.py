"""A solved common-mesh transport reference for both city refinement layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tools.verification.dispersion_frozen_refinement import (
    REFERENCE,SOURCE,read,create,cell_mapping,traces,study)
from tools.verification.dispersion_plume_refinement import SOURCE_FOCUSED
from tools.verification.dispersion_wind_state import runtime
from tools.verification.dispersion_city_separation import inner
from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting

PLUME=Path("output/verification/dispersion-plume-refinement")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require_accepted(directory):
    report=json.loads((directory/"summary.json").read_text())
    if not report["passed"] or report["status"]!="completed":
        raise RuntimeError(f"Accepted transport solution required: {directory}")
    return report


def prepare(output):
    runtime();output.mkdir(parents=True,exist_ok=True)
    require_accepted(SOURCE_FOCUSED);require_accepted(PLUME)
    comparison=json.loads((PLUME/"comparison.json").read_text())
    if not comparison["passed"] or not comparison["common_geometry_certified"]:
        raise RuntimeError("Certified comparison geometry required")
    geometry=read(PLUME/"common-geometry.npz")
    np.savez_compressed(output/"geometry.npz",coordinates=geometry["coordinates"],cells=geometry["cells"])
    report=dict(new_cells=len(geometry["cells"]),previous_cells=35951,
        previous_state_sha256=sha(REFERENCE/"frozen_wind-state.npz"),
        source_sha256=sha(SOURCE),source_layout_state_sha256=sha(SOURCE_FOCUSED/"state.npz"),
        plume_layout_state_sha256=sha(PLUME/"state.npz"),
        common_geometry_sha256=sha(PLUME/"common-geometry.npz"),
        selection="Already certified common refinement of the source-focused and plume-focused layouts",
        numerical_reference_exact=False)
    (output/"preparation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Prepared reference",json.dumps(report),flush=True)


def solve(output):
    runtime()
    prep=json.loads((output/"preparation.json").read_text())
    for path,key in [(SOURCE_FOCUSED/"state.npz","source_layout_state_sha256"),
                     (PLUME/"state.npz","plume_layout_state_sha256"),
                     (PLUME/"common-geometry.npz","common_geometry_sha256")]:
        if sha(path)!=prep[key]:
            raise RuntimeError("Common-reference inputs changed")
    return study(output)


def reference_difference(reference,candidate,volumes):
    if reference.shape!=candidate.shape or reference.shape[0]!=len(volumes):
        raise ValueError("Reference/candidate shapes do not match the common cells")
    if (not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or not np.isfinite(volumes).all() or np.any(volumes<=0)):
        raise ValueError("Comparison fields and positive volumes must be finite")
    delta=candidate-reference
    norm2=inner(reference,reference,volumes)
    difference2=inner(delta,delta,volumes)
    if not np.isfinite(norm2) or norm2<=0:
        raise ValueError("Reference norm must be finite and positive")
    a=(5+3*np.sqrt(5))/20;b=(5-np.sqrt(5))/20
    lam=np.full((4,4),b);np.fill_diagonal(lam,a)
    def cubature(value):
        samples=np.einsum("qv,tv...->tq...",lam,value)
        square=samples*samples
        if square.ndim==3:square=square.sum(axis=2)
        return float(np.sum(volumes[:,None]*square/4))
    discrepancy=max(abs(cubature(x)-actual)/max(actual,1e-300)
        for x,actual in [(reference,norm2),(delta,difference2)])
    if not np.isfinite(discrepancy) or discrepancy>1e-10:
        raise RuntimeError("Independent reference comparison cubature disagreement")
    return dict(relative_l2_difference=float(np.sqrt(difference2/norm2)),
        absolute_l2_difference=float(np.sqrt(difference2)),
        reference_l2_norm=float(np.sqrt(norm2)),
        independent_squared_norm_relative_disagreement=float(discrepancy),
        normalization="same solved common-mesh reference field L2 norm",
        true_error_estimate=False)


def compare(output):
    runtime()
    accepted=require_accepted(output)
    geometry=read(output/"geometry.npz");common=create(geometry["coordinates"],geometry["cells"])
    reference=read(output/"state.npz")
    _,mapref=cell_mapping(reference,common)
    data=mesh_data(common);vertices=data["vertices"];volumes=data["volumes"]
    cr,qr=traces(reference,vertices,mapref)
    origin=read(REFERENCE/"base-state.npz")["origin"]
    center=np.asarray(json.loads(SOURCE.read_text())["features"][0]["geometry"]["coordinates"])-origin
    inside=np.linalg.norm(vertices.mean(1)-center,axis=1)<=40.
    report=dict(passed=True,reference_cells=len(volumes),cases={},
        numerical_reference_exact=False,true_error_established=False,
        city_mesh_convergence_established=False,wind_recomputed=False,
        source_and_physical_geometry_unchanged=True,
        coordinate_frame=dict(origin=list(origin),crs="EPSG:3006",numerical_coordinates="local"))
    concentration_traces={}
    for name,directory in [("source_focused",SOURCE_FOCUSED),("plume_focused",PLUME)]:
        previous=require_accepted(directory)
        candidate=read(directory/"state.npz");g=read(directory/"geometry.npz")
        domain=create(g["coordinates"],g["cells"])
        parent,worst,volume_error=certify_nesting(domain,common)
        _,mapping=cell_mapping(candidate,domain)
        c,q=traces(candidate,vertices,mapping[parent])
        concentration_traces[name]=c
        report["cases"][name]=dict(
            cells=len(candidate["cells"]),
            geometry=dict(containment_violation=worst,parent_volume_relative_error=volume_error),
            concentration=reference_difference(cr,c,volumes),
            flux=reference_difference(qr,q,volumes),
            source_region_concentration=reference_difference(cr[inside],c[inside],volumes[inside]),
            outside_source_region_concentration=reference_difference(cr[~inside],c[~inside],volumes[~inside]),
            transport_elapsed_s=previous["solve_elapsed_s"])
    a=report["cases"]["source_focused"]["concentration"]["relative_l2_difference"]
    b=report["cases"]["plume_focused"]["concentration"]["relative_l2_difference"]
    source=concentration_traces["source_focused"];plume=concentration_traces["plume_focused"]
    reintegrated=float(np.sqrt(inner(source-plume,source-plume,volumes)/inner(source,source,volumes)))
    preceding=json.loads((PLUME/"comparison.json").read_text())["concentration"]["relative_l2_difference"]
    reintegration_error=abs(reintegrated-preceding)/preceding
    if reintegration_error>1e-9 or not np.isfinite(reintegration_error):
        raise RuntimeError("Stored placement comparison changed under reintegration")
    report["preceding_placement_comparison_relative_disagreement"]=reintegration_error
    report["plume_to_source_reference_difference_ratio"]=b/a
    report["reference_transport_elapsed_s"]=accepted["solve_elapsed_s"]
    (output/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Common reference comparison",json.dumps(report),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-common-reference"))
    parser.add_argument("phase",choices=("prepare","solve","compare"))
    args=parser.parse_args()
    if args.phase=="prepare":prepare(args.output)
    elif args.phase=="solve":solve(args.output)
    else:compare(args.output)
