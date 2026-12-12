"""Compare saved city dataset packages on shared physical sampling points."""

import argparse
import json
from pathlib import Path
import numpy as np
from dtcc_core.datasets import load_model_package
from dtcc_sim.advection_diffusion._bounded_native import NativeTransport
from dolfinx import geometry


def sampler(model):
    adapter = NativeTransport(model, (), None)
    field = next(f for f in model.fields if f.name == "concentration")
    function = adapter.coefficient(field, (), "concentration")
    tree = geometry.bb_tree(adapter.mesh, 3)
    def evaluate(points):
        local = np.ascontiguousarray(adapter.frame.to_local(points))
        found = geometry.compute_colliding_cells(adapter.mesh, geometry.compute_collisions_points(tree, local), local)
        ids = np.array([found.links(i)[0] if len(found.links(i)) else -1 for i in range(len(points))], dtype=np.int32)
        values = np.full(len(points), np.nan)
        inside = ids >= 0
        values[inside] = function.eval(local[inside], ids[inside]).reshape(-1)
        return values
    return evaluate


def analyze(coarse_path, fine_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    coarse, fine = load_model_package(coarse_path), load_model_package(fine_path)
    functions = [sampler(model) for model in (coarse, fine)]
    minimum = np.maximum(coarse.vertices.min(axis=0), fine.vertices.min(axis=0))
    maximum = np.minimum(coarse.vertices.max(axis=0), fine.vertices.max(axis=0))
    axes = [np.linspace(a+2., b-2., n) for a,b,n in zip(minimum, maximum, (41,41,17))]
    xyz = np.array(np.meshgrid(*axes,indexing="ij")).reshape(3,-1).T
    a,b = [f(xyz) for f in functions]
    common = np.isfinite(a)&np.isfinite(b)
    if not common.any():
        raise RuntimeError("No common fluid samples for mesh comparison")
    relative = float(np.linalg.norm(a[common]-b[common])/np.linalg.norm(b[common]))
    contexts = []
    for model in (coarse, fine):
        contexts.append(next(step for step in model.dataset_context.provenance.processing_steps
            if isinstance(step, dict) and step.get("backend") == "bounded_cg1_bdm1"))
    if contexts[0]["workflow"]["source"]["sha256"] != contexts[1]["workflow"]["source"]["sha256"]:
        raise ValueError("Mesh comparison requires the identical emission input")
    import matplotlib
    matplotlib.use("Agg",force=True)
    import matplotlib.pyplot as plt
    source = contexts[0]["workflow"]["source"]
    release = np.asarray(source["features"][0]["geometry"]["coordinates"]).reshape(-1,3)
    height = float(release[:,2].mean())
    rate_mg_s = source["fluid_emission_kg_s"]*1e6
    xx,yy = np.meshgrid(np.linspace(minimum[0],maximum[0],180),np.linspace(minimum[1],maximum[1],180))
    xy = np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size,height)))
    planes = [f(xy).reshape(xx.shape)*1e9 for f in functions]
    vmax = max(float(np.nanmax(p)) for p in planes)
    fig,axs = plt.subplots(1,2,figsize=(12,5),layout="constrained",sharex=True,sharey=True)
    for ax,values,label in zip(axs,planes,("25 m target mesh","12.5 m target mesh")):
        ax.set_facecolor("#d4d4d4")
        image=ax.pcolormesh(xx-minimum[0],yy-minimum[1],np.ma.masked_invalid(values),
                           cmap="viridis",vmin=0.,vmax=vmax,shading="auto",rasterized=True)
        ax.set_aspect("equal")
        ax.set_title(label)
        ax.set_xlabel(f"East of {minimum[0]:.0f} (m)")
    axs[0].set_ylabel(f"North of {minimum[1]:.0f} (m)")
    fig.colorbar(image,ax=axs,label="Passive tracer concentration (µg/m³)")
    fig.suptitle(f"Johanneberg · z = {height:.1f} m · test rate {rate_mg_s:g} mg/s\nGrey: building/terrain intersection; EPSG:3006; wind from west")
    fig.savefig(output/"city-mesh-comparison.png",dpi=160)
    plt.close(fig)
    report=dict(passed=all(c["passed"] for c in contexts),scope="two-mesh sensitivity, not observed-data accuracy", mesh_convergence_established=False,
        common_fluid_samples=int(common.sum()),sampling_shape=[41,41,17],
        concentration_relative_sample_l2_change=relative,
        maximum_concentration_difference_kg_m3=float(abs(a[common]-b[common]).max()),
        coarse_cells=len(coarse.cells),fine_cells=len(fine.cells),
        emission_sha256=contexts[0]["workflow"]["source"]["sha256"],
        source_width_m=contexts[0]["workflow"]["source"]["features"][0]["properties"]["sigma_m"],
        coarse_checks=contexts[0]["checks"],fine_checks=contexts[1]["checks"],
        note="Both wind and scalar are recomputed on each mesh; two meshes do not establish convergence.")
    (output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coarse",default="output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")
    parser.add_argument("--fine",default="output/verification/dispersion-city/inventory-h12p5/dispersion.dtccpkg")
    parser.add_argument("--output",default="output/verification/dispersion-city/analysis")
    args=parser.parse_args()
    analyze(args.coarse,args.fine,args.output)
