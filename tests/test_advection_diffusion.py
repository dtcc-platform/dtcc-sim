"""Real numerical checks for the experimental steady transport solver."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('dolfinx')
from petsc4py import PETSc
if np.dtype(PETSc.ScalarType) != np.dtype('float64'):
    pytest.skip('Advection–diffusion requires real PETSc', allow_module_level=True)

from dtcc_sim.advection_diffusion import AdvectionDiffusionParameters
spec = importlib.util.spec_from_file_location(
    'advection_diffusion_verification',
    Path(__file__).resolve().parents[1]/'tools/verification/advection_diffusion.py')
verification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verification)
boundary_layer = verification.boundary_layer
manufactured = verification.manufactured
diffusion_limit = verification.diffusion_limit


@pytest.mark.parametrize('value',[0.,-1.,float('nan'),float('inf'),True])
def test_invalid_diffusivity(value):
    with pytest.raises(ValueError):
        AdvectionDiffusionParameters(diffusivity=value)


@pytest.mark.fenics
@pytest.mark.simulation
def test_supg_suppresses_boundary_layer_oscillations():
    stabilized,_=boundary_layer()
    plain,_=boundary_layer(stabilization='none')
    assert stabilized['nodal_max_error'] < 1e-10
    assert stabilized['concentration_min'] > -1e-12
    assert plain['concentration_min'] < -.05


@pytest.mark.fenics
@pytest.mark.simulation
def test_zero_wind_and_small_peclet_limit():
    assert diffusion_limit()['nodal_max_error'] < 1e-11
    small,_=boundary_layer(diffusivity=100.)
    assert small['nodal_max_error'] < 1e-10


@pytest.mark.fenics
@pytest.mark.simulation
def test_conservative_manufactured_refinement():
    coarse=manufactured(8,variable_velocity=True)
    fine=manufactured(16,variable_velocity=True)
    assert fine['l2_error'] < coarse['l2_error']/2.8


@pytest.mark.fenics
@pytest.mark.simulation
def test_independent_emission_flux_budget():
    coarse=verification.emission_balance(32)
    fine=verification.emission_balance(64)
    assert fine['relative_flux_defect'] < coarse['relative_flux_defect']
    assert fine['relative_flux_defect'] < .01
    assert fine['l2_error'] < coarse['l2_error']/3.5
