"""Argument-free offline execution, real plotting and repeated-run exports."""

from pathlib import Path
import runpy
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


def test_offline_dispersion_demo_plot_exports_and_rerun(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    import dtcc_sim.meshing
    from dtcc_core.datasets import load_model_package
    from dtcc_sim.advection_diffusion import concentration_slice

    def unexpected_download(*args, **kwargs):
        pytest.fail("The offline demo must not prepare/download a city mesh")

    monkeypatch.setattr(dtcc_sim.meshing, "prepare_city_mesh", unexpected_download)
    monkeypatch.setattr(plt, "show", lambda: None)
    source = Path(__file__).resolve().parents[1]/"demos/dataset_urban_air_quality_simulation.py"
    monkeypatch.chdir(tmp_path)
    output = tmp_path/"output/dataset_urban_air_quality_simulation"
    first = None
    try:
        for index in range(2):
            state = runpy.run_path(str(source))
            result, section = state["result"], state["section"]
            diagnostics = result.simulation_diagnostics
            assert diagnostics["passed"] and all(diagnostics["checks"].values())
            assert diagnostics["workflow"]["wind"]["stop_reason"] == "converged"
            assert diagnostics["coupling"]["velocity_degree"] == 2
            assert diagnostics["coupling"]["projection"] == "none"
            assert not result.transform.srs
            ax = plt.gcf().axes[0]
            np.testing.assert_array_equal(ax.collections[0].get_array(), section.fields[0].values)
            assert "0.5 m" in ax.get_title() and "building" in ax.get_title()
            for filename in ("input.dtcc", "transport.vtu", "city.vtu",
                             "concentration_slice.vtu", "dispersion.dtccpkg",
                             "wind/solution_velocity.xdmf", "wind/solution_pressure.h5"):
                assert (output/filename).is_file()
            reopened = concentration_slice(load_model_package(output/"dispersion.dtccpkg"), height=.5)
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
                            capture_output=True, text=True)
    assert replay.returncode == 0, replay.stdout+replay.stderr
