"""Real building geometry and wind-driven emission regression checks."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import fem, mesh
from petsc4py import PETSc
import ufl

if np.dtype(PETSc.ScalarType) != np.dtype("float64"):
    pytest.skip("Obstacle transport requires real PETSc", allow_module_level=True)

spec = importlib.util.spec_from_file_location(
    "obstacle_transport_verification",
    Path(__file__).resolve().parents[1]/"tools/verification/advection_diffusion_obstacle.py")
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)

pytestmark = [pytest.mark.fenics, pytest.mark.simulation, pytest.mark.slow]


def test_cube_is_excluded_from_fluid_and_has_complete_surface():
    domain, tags = verification.obstacle_mesh(2)
    one = fem.Constant(domain, 1.)
    ds = ufl.Measure("ds", domain=domain,
                     subdomain_data=mesh.meshtags(domain, 2, tags.indices, tags.values+100))
    volume = verification.integral(domain, one*ufl.dx)
    walls = verification.integral(domain, one*ds(100))
    roof = verification.integral(domain, one*ds(101))
    assert volume == pytest.approx(23.)
    assert walls == pytest.approx(4.)
    assert roof == pytest.approx(1.)


@pytest.mark.parametrize("resolution", [0, 3])
def test_nonconforming_resolution_rejected(resolution):
    with pytest.raises(ValueError, match="even resolution"):
        verification.obstacle_mesh(resolution)


def test_building_wind_drives_transport_without_wall_leakage():
    report = verification.run_case(4)
    assert report["wind_stop_reason"] == "converged"
    assert report["velocity_degree"] == 2
    assert report["transverse_wind_l2"] > .01
    assert report["outlet_backflow_fraction"] < 1e-8
    assert report["solid_advective_leakage"] < 1e-9
    assert report["emission_rate"] == pytest.approx(1., abs=1e-10)
    assert report["relative_flux_defect"] < .02
    assert report["transport"]["finite"]
