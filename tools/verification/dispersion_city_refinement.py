"""Compare three unchanged city scenarios on identical common-fluid grids."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from dtcc_core.datasets import load_model_package
from tools.verification.dispersion_city_analysis import sampler
from dtcc_sim.meshing import CityMeshSettings


def completed(model):
    return next(step for step in model.dataset_context.provenance.processing_steps
                if isinstance(step, dict) and step.get("backend") == "bounded_cg1_bdm1")


def physics(record):
    wind = {k:v for k,v in record["workflow"]["wind_parameters"].items()
            if k not in CityMeshSettings.model_fields}
    return dict(wind=wind, transport=record["parameters"],
        schmidt=record["coupling"]["turbulent_schmidt"],
        outlet=record["coupling"]["outlet_policy"],
        source_sha256=record["workflow"]["source"]["sha256"],
        numerical_source_sha256=record["provenance"]["numerical_source_sha256"],
        native_adapter_sha256=record["provenance"]["native_adapter_sha256"])


def weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1]/2)]])


def geometry_summary(model, center, radius):
    vertices = np.asarray(model.vertices)
    tetra = vertices[model.cells]
    volume = abs(np.linalg.det(tetra[:,1:]-tetra[:,:1]))/6
    if not np.isfinite(volume).all() or (volume <= 0).any():
        raise ValueError("Mesh comparison requires finite nondegenerate tetrahedra")
    diameter = np.zeros(len(tetra))
    for i in range(4):
        for j in range(i):
            diameter = np.maximum(diameter, np.linalg.norm(tetra[:,i]-tetra[:,j],axis=1))
    region = np.linalg.norm(tetra.mean(axis=1)-center,axis=1) <= radius
    markers = model.boundary_markers
    values = list(markers.values()) if isinstance(markers,dict) else np.asarray(markers)
    return dict(vertices=len(vertices),cells=len(tetra),fluid_volume_m3=float(volume.sum()),
        min_tetra_volume_m3=float(volume.min()),max_cell_diameter_m=float(diameter.max()),
        source_region_radius_m=radius,source_region_cells=int(region.sum()),
        source_region_volume_m3=float(volume[region].sum()),
        source_region_volume_weighted_median_diameter_m=weighted_median(diameter[region],volume[region]),
        boundary_marker_values=sorted(set(map(int,values))))


def compare(paths, output):
    if len(paths) != 3:
        raise ValueError("Supply three packages in coarse-to-fine order")
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    models = [load_model_package(p) for p in paths]
    records = [completed(model) for model in models]
    if any(not r["passed"] or not all(r["checks"].values()) for r in records):
        raise ValueError("Every run must pass all unchanged numerical checks")
    signatures = [physics(r) for r in records]
    requests = [model.dataset_context.request.parameters for model in models]
    backgrounds = [r["background_concentration"] for r in requests]
    if any(v != backgrounds[0] for v in backgrounds[1:]):
        raise ValueError("Incoming background concentration changed")
    if len({r["concentration_unit"] for r in records}) != 1:
        raise ValueError("Concentration units changed")
    if any(s != signatures[0] for s in signatures[1:]):
        raise ValueError("The source, physical parameters or numerical implementation changed")
    if len({model.transform.srs for model in models}) != 1:
        raise ValueError("CRS must match across all meshes")
    source = records[0]["workflow"]["source"]
    first = source["features"][0]
    if first["geometry"]["type"] != "Point":
        raise ValueError("Source-region comparison currently requires a point source")
    center = np.asarray(first["geometry"]["coordinates"])
    radius = 2*first["properties"]["sigma_m"]
    geometry = [geometry_summary(model,center,radius) for model in models]
    identities = [hashlib.sha256(np.ascontiguousarray(model.vertices).tobytes()+
                                  np.ascontiguousarray(model.cells).tobytes()).hexdigest()
                  for model in models]
    if len(set(identities)) != 3:
        raise ValueError("Three distinct computational meshes are required")
    functions = [sampler(model) for model in models]
    lower = np.max([m.vertices.min(axis=0) for m in models],axis=0)
    upper = np.min([m.vertices.max(axis=0) for m in models],axis=0)
    grids=[]
    for nx,ny,nz in ((31,31,13),(41,41,17),(61,61,25),(81,81,33)):
        axes=[np.linspace(a+2,b-2,n) for a,b,n in zip(lower,upper,(nx,ny,nz))]
        points=np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T
        fields=np.array([f(points) for f in functions])
        common=np.isfinite(fields).all(axis=0)
        if common.sum()<1000:
            raise ValueError("Insufficient common fluid samples")
        near=common&(np.linalg.norm(points-center,axis=1)<=radius)
        row=dict(shape=[nx,ny,nz],common_fluid_samples=int(common.sum()),
                 source_region_samples=int(near.sum()),pairs=[])
        absolute=[]
        for i,j in ((0,1),(1,2)):
            delta=fields[i,common]-fields[j,common]
            norm=float(np.linalg.norm(fields[j,common]))
            change=float(np.linalg.norm(delta))
            if norm <= 0 or near.sum() < 10 or np.linalg.norm(fields[j,near]) <= 0:
                raise ValueError("Relative comparison needs nonzero fields and resolved source-region samples")
            absolute.append(change)
            row["pairs"].append(dict(coarse=i,fine=j,
                concentration_relative_sample_l2_change=change/norm,
                maximum_absolute_change_kg_m3=float(abs(delta).max()),
                source_region_relative_sample_l2_change=float(
                    np.linalg.norm(fields[i,near]-fields[j,near])/np.linalg.norm(fields[j,near]))))
        row["absolute_change_ratio_previous_to_latest"]=absolute[0]/absolute[1] if absolute[1] else None
        row["changes_shrink"]=bool(absolute[1]<absolute[0])
        np.savez_compressed(output/f"samples-{nx}-{nz}.npz",points=points,
                            concentration=fields,common_fluid=common,source_region=near)
        grids.append(row)
        (output/"progress.json").write_text(json.dumps(grids,indent=2)+"\n")
        print("Compared grid",row,flush=True)
    previous=grids[-2]["pairs"][1]["concentration_relative_sample_l2_change"]
    latest=grids[-1]["pairs"][1]["concentration_relative_sample_l2_change"]
    grid_relative_change=abs(latest-previous)/max(latest,1e-30)
    report=dict(passed=True,scope="three-mesh sensitivity with sampling-grid checks",
        crs=models[0].transform.srs,identical_source_and_physics=True,
        packages=[dict(path=str(Path(p).resolve()),
            sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest()) for p in paths],
        geometry=geometry,grids=grids,
        latest_pair_relative_sample_l2_change=latest,
        sampling_metric_relative_change_last_two_grids=grid_relative_change,
        sampling_metric_resolved_to_5_percent=grid_relative_change<.05,
        changes_shrink=grids[-1]["changes_shrink"],
        mesh_convergence_established=False,
        source_normalization_factors=[r["workflow"]["source"]["normalization_factors"] for r in records],
        source_fluid_totals_kg_s=[r["source_total"] for r in records],
        observed_data_accuracy=False,
        note="Remeshed domains and recomputed wind/scalar; decreasing changes support a refinement trend, not a rigorous error bound or observed-data validation.")
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages",nargs=3,required=True,type=Path)
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-refinement/analysis"))
    args=parser.parse_args()
    compare(args.packages,args.output)
