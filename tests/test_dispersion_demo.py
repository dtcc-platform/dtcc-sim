"""Offline dispersion solves, plotting and repeated-run exports."""

import subprocess
import sys
import textwrap
import numpy as np
import pytest

pytest.importorskip("dolfinx")
from mpi4py import MPI
from petsc4py import PETSc

if MPI.COMM_WORLD.size != 1 or np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Dispersion demo requires serial real PETSc", allow_module_level=True)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_offline_dispersion_plot_exports_and_rerun(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import dtcc_sim.meshing
    from dtcc_core import datasets
    from dtcc_sim.advection_diffusion import concentration_slice
    from dtcc_sim.navierstokes.domains import bluff_body_mesh

    def unexpected_download(*args, **kwargs):
        pytest.fail("The box regression must not prepare a city mesh")

    monkeypatch.setattr(dtcc_sim.meshing, "prepare_city_mesh", unexpected_download)
    monkeypatch.setattr(plt, "show", lambda: None)
    mesh_path = tmp_path / "input.dtcc"
    bluff_body_mesh().repair_boundary_corners().save(mesh_path)
    output = tmp_path / "run"
    first = None
    try:
        for index in range(2):
            result = datasets.urban_air_quality_simulation(
                bounds=[0., 0., 6., 2.], mesh_path=mesh_path, output_dir=output,
                source_center=(1., 1., .5), source_sigma=.5, source_strength=1.e-6,
                concentration_unit="kg/m^3",
                parameters={"diffusivity": .01},
                wind_parameters={
                    "nu": .5, "wind_speed": 1., "wall_function_height": .1,
                    "z0": .05, "u_ref_height": 1., "grad_div_gamma": 1.,
                    "backflow_beta": 2.,
                    "petsc_options": {"ksp_type": "preonly", "pc_type": "lu",
                                      "pc_factor_mat_solver_type": "mumps"},
                },
            )
            section = concentration_slice(result, height=.5)
            section.save(output / "concentration_slice.vtu")
            section.plot(field="concentration", projection="xy", coordinate_unit="m",
                         scale_bar=True, theme="light", title="Concentration at z = 0.5 m")
            diagnostics = result.simulation_diagnostics
            assert diagnostics["passed"] and all(diagnostics["checks"].values())
            assert diagnostics["workflow"]["wind"]["stop_reason"] == "converged"
            assert diagnostics["coupling"]["velocity_degree"] == 2
            assert diagnostics["coupling"]["projection"] == "none"
            assert not result.transform.srs
            ax = plt.gcf().axes[0]
            np.testing.assert_array_equal(ax.collections[0].get_array(), section.fields[0].values)
            assert "0.5 m" in ax.get_title()
            for filename in ("transport.vtu", "city.vtu",
                             "concentration_slice.vtu", "dispersion.dtccpkg",
                             "wind/solution_velocity.xdmf", "wind/solution_pressure.h5"):
                assert (output/filename).is_file()
            reopened = concentration_slice(datasets.load_model_package(output/"dispersion.dtccpkg"), height=.5)
            np.testing.assert_array_equal(reopened.faces, section.faces)
            np.testing.assert_array_equal(reopened.fields[0].values, section.fields[0].values)
            if index == 0:
                first = section.fields[0].values.copy()
                (output/"notes.txt").write_text("keep")
            else:
                np.testing.assert_allclose(section.fields[0].values, first, atol=1e-18, rtol=1e-10)
                assert (output/"notes.txt").read_text() == "keep"
            plt.close("all")
    finally:
        plt.close("all")

    code = textwrap.dedent("""
        import sys
        class NoNumericalRuntime:
            def find_spec(self, name, path=None, target=None):
                if name.split(".")[0] in ("dolfinx", "petsc4py", "mpi4py"):
                    raise ModuleNotFoundError("numerical runtime absent", name=name)
        sys.meta_path.insert(0, NoNumericalRuntime())
        from dtcc_core.datasets import load_model_package
        from dtcc_sim.advection_diffusion import concentration_slice
        section = concentration_slice(load_model_package(sys.argv[1]), height=.5)
        assert len(section.faces) and section.fields[0].unit == "kg/m^3"
    """)
    replay = subprocess.run([sys.executable, "-c", code, str(output/"dispersion.dtccpkg")],
                            cwd=tmp_path, capture_output=True, text=True)
    assert replay.returncode == 0, replay.stdout+replay.stderr
