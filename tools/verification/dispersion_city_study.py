"""Run one explicitly selected Johanneberg point/road dispersion scenario."""

import argparse
import json
from pathlib import Path
import resource
import time
import traceback
from dtcc_core import datasets
import dtcc_sim
from dtcc_sim.advection_diffusion import load_emissions


def run(*, emissions, h, output, mesh_path=None):
    center_x, center_y, L = 319970., 6397910., 250.
    bounds = [center_x-L/2, center_y-L/2, center_x+L/2, center_y+L/2]
    output = Path(output)
    settings = dict(turbulence_model="mixing_length", inlet_profile="log_law",
        wall_model="log_law", side_top_boundary="slip", grad_div_gamma=1., backflow_beta=2.,
        mesh_max_mesh_size=h, mesh_domain_height=80., mesh_lod="lod2",
        mesh_min_building_detail=.5, mesh_cache_dir=output.parent/"mesh-cache")
    start = time.perf_counter()
    report = dict(passed=False, emissions_path=str(Path(emissions).resolve()),
                  target_h_m=h, bounds=bounds,
                  data_status="Read source metadata; supplied example rates are assumptions")
    try:
        result = datasets.urban_air_quality_simulation(
            bounds=bounds, output_dir=output, mesh_path=mesh_path,
            emissions=load_emissions(emissions), concentration_unit="kg/m^3",
            outlet_policy="open", wind_parameters=settings)
        report.update(passed=True, diagnostics=result.simulation_diagnostics,
                      cells=len(result.cells), vertices=len(result.vertices))
    except Exception as exc:
        report.update(error=str(exc), traceback=traceback.format_exc())
    report.update(elapsed_s=time.perf_counter()-start,
                  process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    output.parent.mkdir(parents=True, exist_ok=True)
    (output.parent/(output.name+"-summary.json")).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("diagnostics","traceback")}),flush=True)
    if not report["passed"]:
        raise RuntimeError(report["error"])
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emissions",required=True,type=Path)
    parser.add_argument("--h",type=float,default=25.)
    parser.add_argument("--mesh-path",type=Path,help="Reuse a supplied native mesh; h then records its nominal target only")
    parser.add_argument("--output",type=Path,default=Path("output/verification/dispersion-city-study"))
    args=parser.parse_args()
    run(emissions=args.emissions,h=args.h,output=args.output,mesh_path=args.mesh_path)
