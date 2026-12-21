"""Independent degree-two cubature audit of the saved city decomposition."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return {k:archive[k].copy() for k in archive.files}


def audit(output):
    output=Path(output)
    summary=json.loads((output/"summary.json").read_text())
    if not summary["passed"]:
        raise RuntimeError("Completed controlled study required")
    base=read(output/"base-state.npz")
    frozen=read(output/"frozen_wind-state.npz")
    new=read(output/"recomputed_wind-state.npz")
    parent=read(output/"certified-links.npz")["parent_original"]
    old_vertices=base["points"][base["cells"][parent]]
    vertices=frozen["points"][frozen["cells"]]
    edges=old_vertices[:,1:]-old_vertices[:,:1]
    xi=np.linalg.solve(edges.transpose(0,2,1),(vertices-old_vertices[:,:1]).transpose(0,2,1)).transpose(0,2,1)
    bary=np.concatenate([1-xi.sum(axis=2,keepdims=True),xi],axis=2)
    if bary.min()<-1e-10 or bary.max()>1+1e-10:
        raise RuntimeError("Independent origin-subtracted containment failed")
    c0=np.einsum("tvi,ti->tv",bary,base["concentration"][base["cells"][parent]])
    q0=np.einsum("tvai,ti->tva",base["basis_coefficients"],base["flux"][base["flux_ids"]])
    q0=np.einsum("tvi,tia->tva",bary,q0[parent])
    a=(5+3*np.sqrt(5))/20
    b=(5-np.sqrt(5))/20
    lam=np.full((4,4),b);np.fill_diagonal(lam,a)
    def compare(x0,x1,x2,volume):
        values=[np.einsum("qv,tv...->tq...",lam,x) for x in (x0,x1,x2)]
        def norm(x):
            square=x*x
            if square.ndim==3:square=square.sum(axis=2)
            return np.sqrt(np.sum(volume[:,None]*square/4))
        ref=norm(values[0])
        return dict(transport_relative_l2=float(norm(values[1]-values[0])/ref),
            wind_and_closure_relative_l2=float(norm(values[2]-values[1])/ref),
            total_relative_l2=float(norm(values[2]-values[0])/ref))
    c1=frozen["concentration"][frozen["cells"]]
    c2=new["concentration"][new["cells"]]
    # Use the same explicitly recorded source location and cell-centroid region.
    source=json.loads(Path("output/verification/dispersion-city/point-scenario.json").read_text())
    center=np.asarray(source["features"][0]["geometry"]["coordinates"])-base["origin"]
    region=np.linalg.norm(vertices.mean(axis=1)-center,axis=1)<=40.
    results=dict(concentration_effects=compare(c0,c1,c2,frozen["volumes"]),
        flux_effects=compare(q0,frozen["flux_vertices"],new["flux_vertices"],frozen["volumes"]),
        source_region_concentration_effects=compare(c0[region],c1[region],c2[region],frozen["volumes"][region]))
    discrepancy=max(abs(value-summary[quantity][name])/max(abs(value),1e-300)
                    for quantity,metrics in results.items() for name,value in metrics.items())
    if not np.isfinite(discrepancy) or discrepancy>1e-9:
        raise RuntimeError(f"Independent cubature disagreement: {discrepancy}")
    report=dict(passed=True,method="four-point degree-two tetrahedral cubature; origin-subtracted parent coordinate solves",
                maximum_relative_metric_disagreement=discrepancy,effects=results)
    (output/"independent-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-separation"))
    print(json.dumps(audit(parser.parse_args().output),indent=2))
