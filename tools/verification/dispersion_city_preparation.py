"""Prepare a certified local city mesh and replay its full accepted wind."""

import argparse

def prepare_geometry():
    import json
    from pathlib import Path
    import numpy as np
    from dolfinx import fem,mesh as dm
    from dtcc_core.datasets import load_model_package
    from dtcc_sim.advection_diffusion._bounded_native import NativeTransport
    from dtcc_sim.advection_diffusion._bounded_kernel import geometry
    from tools.verification.advection_diffusion_constrained_local import mesh_data,certify_nesting
    root=Path("output/verification/dispersion-separation")
    root.mkdir(parents=True,exist_ok=True)
    model=load_model_package("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")
    adapter=NativeTransport(model,(),None,require_markers=True)
    d=adapter.mesh
    data=mesh_data(d)
    f=next(f for f in model.fields if f.name=="concentration")
    c=adapter.coefficient(f,(),"concentration").x.array
    g=geometry(data["points"],data["cells"])
    gradient=np.einsum("tv,tva->ta",c[data["cells"]],g["gradients"])
    diameter=np.max(np.stack([np.linalg.norm(data["vertices"][:,i]-data["vertices"][:,j],axis=1) for i in range(4) for j in range(i)],axis=1),axis=1)
    score=data["volumes"]*diameter**2*np.sum(gradient**2,axis=1)
    order=np.argsort(score)[::-1]
    selected=order[:np.searchsorted(np.cumsum(score[order]),.5*score.sum())+1]
    source=json.loads(Path("output/verification/dispersion-city/point-scenario.json").read_text())
    center=adapter.frame.to_local(source["features"][0]["geometry"]["coordinates"])
    near=np.flatnonzero(np.linalg.norm(data["vertices"].mean(axis=1)-center,axis=1)<=40.)
    selected=np.unique(np.r_[selected,near]).astype(np.int32)
    d.topology.create_entities(1);d.topology.create_connectivity(3,1)
    edges=dm.compute_incident_entities(d.topology,selected,3,1)
    refined,reported,facets=dm.refine(d,edges,option=dm.RefinementOption.parent_cell_and_facet)
    parent,worst,volume=certify_nesting(d,refined)
    np.savez(root/"geometry.npz",coarse_points=data["points"],coarse_cells=data["cells"],selected=selected,edges=edges,
             refined_coordinates=refined.geometry.x,refined_cells=np.asarray(refined.geometry.dofmaps[0]),parent=parent,
             reported_parent=reported,origin=np.array(adapter.frame.origin))
    report=dict(base_cells=len(data["cells"]),selected_cells=len(selected),refined_cells=len(parent),
        parent_containment_violation=worst,parent_volume_relative_error=volume,
        reported_parent_mismatch=int(np.count_nonzero(reported!=parent)),
        selection="all source-centroid cells within 40 m plus cells contributing 50% of volume*h^2*|grad c|^2; controlled selection, not a certified error estimator")
    (root/"geometry.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)

def replay_baseline():
    import json,time,resource
    from pathlib import Path
    import numpy as np
    from dtcc_core.datasets import load_model_package
    from dtcc_sim import NavierStokesParameters
    from dtcc_sim.coordinates import local_mesh_coordinates
    from dtcc_sim.advection_diffusion.parameters import BoundedAdvectionDiffusionParameters
    from dtcc_sim.advection_diffusion.emissions import EmissionInventory
    from dtcc_sim.advection_diffusion._computed_wind import solve
    from dtcc_sim.advection_diffusion._bounded_kernel import geometry
    from tools.verification.dispersion_wind_state import save,load
    root=Path("output/verification/dispersion-separation")
    root.mkdir(parents=True,exist_ok=True)
    model=load_model_package("output/verification/dispersion-city/inventory-h25/dispersion.dtccpkg")
    old=next(s for s in model.dataset_context.provenance.processing_steps if isinstance(s,dict) and s.get("backend")=="bounded_cg1_bdm1")
    source=EmissionInventory("output/verification/dispersion-city/point-scenario.json",crs="EPSG:3006")
    source.normalize_on_mesh(model,degree=18)
    p=BoundedAdvectionDiffusionParameters(**old["parameters"])
    params=NavierStokesParameters.model_validate(old["workflow"]["wind_parameters"])
    started=time.perf_counter()
    result,scalar,wind=solve(model,source=source,source_center=source.checkpoints,wind_parameters=params,
        parameters=p,turbulent_schmidt=.7,background_concentration=0.,concentration_unit="kg/m^3",
        mesh_crs="EPSG:3006",output_dir=root/"base",outlet_policy="open")
    expected=next(f.values.ravel() for f in model.fields if f.name=="concentration")
    actual=next(f.values.ravel() for f in result.fields if f.name=="concentration")
    delta=float(abs(expected-actual).max())
    relative_max=delta/max(float(abs(expected).max()),1e-300)
    if relative_max>1e-8:raise RuntimeError("Baseline replay concentration changed")
    u=scalar._velocity.expression;D=scalar._diffusivity.expression
    with local_mesh_coordinates(scalar.mesh,crs="EPSG:3006") as frame:
        certificate=save(root/"coarse-wind.npz",scalar.mesh,scalar._native.tags,u,D,params,origin=frame.origin)
        V=scalar.solution.function_space;points=V.tabulate_dof_coordinates();cells=V.dofmap.list.copy()
        g=geometry(points,cells)
        np.savez_compressed(root/"base-state.npz",points=points,cells=cells,concentration=scalar.solution.x.array,
            flux=scalar.flux_moments.ravel(),flux_ids=g["ids"],basis_coefficients=g["coeff"],origin=np.asarray(frame.origin))
    replayed=load(root/"coarse-wind.npz")[-1]
    replayed.pop("original_cell_for_loaded")
    report=dict(passed=True,elapsed_s=time.perf_counter()-started,maximum_native_concentration_replay_difference=delta,relative_max_concentration_replay_difference=relative_max,
        original_velocity_samples_match=old["provenance"]["wind_samples_sha256"]==scalar.diagnostics["provenance"]["wind_samples_sha256"],
        original_diffusivity_samples_match=old["provenance"]["diffusivity_samples_sha256"]==scalar.diagnostics["provenance"]["diffusivity_samples_sha256"],
        checkpoint=certificate,replay=replayed,wind=wind.diagnostics,scalar=scalar.diagnostics,
        source=source.report,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (root/"base-phase.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Base replay and checkpoint passed",delta,report["elapsed_s"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("geometry", "baseline"))
    args = parser.parse_args()
    if args.phase == "geometry":
        prepare_geometry()
    else:
        replay_baseline()
