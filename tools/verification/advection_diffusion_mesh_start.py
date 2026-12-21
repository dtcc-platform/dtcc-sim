"""Transfer accepted P1 fields between the controlled distorted reference meshes."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def read_p1(path):
    """Read a scalar nodal field on the stored XY triangle mesh."""
    import h5py
    path=Path(path)
    xml=ET.parse(path)
    topology=xml.find(".//Topology")
    geometry=xml.find(".//Geometry")
    attribute=xml.find(".//Attribute[@Name='concentration']")
    if (topology is None or topology.get("TopologyType")!="Triangle"
            or geometry is None or geometry.get("GeometryType")!="XY"
            or attribute is None or attribute.get("Center")!="Node"):
        raise ValueError("Expected a scalar concentration on an XY triangle mesh")
    files={path.resolve()}
    def read(item):
        if item is None or item.get("Format")!="HDF":
            raise ValueError("Expected HDF-backed XDMF data")
        name,key=item.text.strip().split(":",1)
        source=(path.parent/name).resolve()
        files.add(source)
        with h5py.File(source,"r") as f:
            return np.asarray(f[key])
    triangles=read(topology.find("DataItem"))
    points=read(geometry.find("DataItem"))
    values=read(attribute.find("DataItem")).reshape(-1)
    if points.shape!=(len(values),2) or triangles.ndim!=2 or triangles.shape[1]!=3:
        raise ValueError("Stored P1 coordinates, triangles and values are incompatible")
    if not np.isfinite(points).all() or not np.isfinite(values).all():
        raise ValueError("Stored field must be finite")
    return points,triangles,values,sorted(files)


def interpolate_p1(points, triangles, values, targets):
    """Evaluate the actual coarse triangles using unclipped barycentric weights."""
    import matplotlib.tri as mtri
    points=np.asarray(points)
    triangles=np.asarray(triangles)
    values=np.asarray(values)
    targets=np.asarray(targets)
    tri=mtri.Triangulation(points[:,0],points[:,1],triangles)
    owner=np.asarray(tri.get_trifinder()(targets[:,0],targets[:,1]))
    if np.any(owner<0):
        raise ValueError("A target point lies outside the coarse triangle mesh")
    vertices=triangles[owner]
    p=points[vertices,:2]
    a,b=p[:,1]-p[:,0],p[:,2]-p[:,0]
    q=targets[:,:2]-p[:,0]
    determinant=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    if np.any(determinant==0):
        raise ValueError("Degenerate coarse triangle")
    w1=(q[:,0]*b[:,1]-q[:,1]*b[:,0])/determinant
    w2=(a[:,0]*q[:,1]-a[:,1]*q[:,0])/determinant
    weights=np.column_stack((1-w1-w2,w1,w2))
    if weights.min() < -1e-12 or weights.max()>1+1e-12:
        raise ValueError("Barycentric coordinates do not lie in the located triangles")
    result=np.sum(weights*values[vertices],axis=1)
    diagnostic=dict(minimum_weight=float(weights.min()),maximum_weight=float(weights.max()),
        partition_error=float(np.max(abs(weights.sum(axis=1)-1))),
        interpolation_min=float(result.min()),interpolation_max=float(result.max()),
        target_count=len(targets))
    return result,diagnostic


def run(coarse, output, baseline):
    """Test a direct coarse-field start on the original n32 problem."""
    from dolfinx import fem,io
    from tools.verification.advection_diffusion_irregular import case

    output,baseline=Path(output),Path(baseline)
    output.mkdir(parents=True,exist_ok=True)
    points,triangles,values,files=read_p1(coarse)
    input_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    baseline_files=[baseline/"state-coordinates.npy",baseline/"failed-state.npz"]
    input_hashes.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline_files})
    metadata={}
    def initial_builder(low,system):
        V=low.function_space
        coordinates=V.tabulate_dof_coordinates()
        initial=low.x.array.copy()
        initial[system["free"]],transfer=interpolate_p1(points,triangles,values,coordinates[system["free"]])
        np.testing.assert_array_equal(coordinates,np.load(baseline/"state-coordinates.npy"))
        with np.load(baseline/"failed-state.npz") as captured:
            np.testing.assert_array_equal(system["b"],captured["source"])
        transfer.update(target_coordinates_match_baseline=True,assembled_source_matches_baseline=True)
        field=fem.Function(V,name="initial_concentration")
        field.x.array[:]=initial
        with io.XDMFFile(V.mesh.comm,output/"initial-n32.xdmf","w") as f:
            f.write_mesh(V.mesh)
            f.write_function(field)
        np.savez(output/"initial-n32.npz",coordinates=coordinates,values=initial,
                 fixed=system["fixed"],source=system["b"])
        metadata.update(transfer=transfer,initial_min=float(initial.min()),
            initial_max=float(initial.max()),trace_preserved=True,
            constructor="Direct coarse P1 interpolation; no blending or clipping")
        print("initial",32,metadata,flush=True)
        return initial

    report=case(32,"sharp",background=0.,relaxations=(.45,),
                initial_builder=initial_builder,output=output/"solution-n32")
    report["mesh_start"]=metadata
    diagnostic=report["cases"][0]
    accepted=(diagnostic["status"]=="converged"
        and diagnostic["relative_nonlinear_residual"]<=1e-10
        and diagnostic["concentration_min"]>=-1e-12
        and diagnostic["concentration_max"]<=1+1e-12
        and diagnostic["numerical_budget_normalized_error"]<1e-8
        and abs(diagnostic["conservative_flux_sum"])<1e-12)
    result=dict(coarse_input=str(coarse),input_sha256=input_hashes,case=report,
                numerical_checks_passed=bool(accepted),accuracy_refinement_validated=False,
                n64_run=False)
    (output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print("result",32,diagnostic["status"],diagnostic.get("iterations"),diagnostic.get("error"),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse",default="output/verification/advection-diffusion-initialization/refinement/initial-0.75/sharp-jitter-n16-w0.45-b0.xdmf")
    parser.add_argument("--output",default="output/verification/advection-diffusion-mesh-start")
    parser.add_argument("--baseline",default="output/verification/advection-diffusion-capacity")
    args=parser.parse_args()
    r=run(args.coarse,args.output,args.baseline)
    if not r["numerical_checks_passed"]:
        raise SystemExit("Mesh-start verification failed; finer runs stopped and evidence saved")
