"""Explicit admissible initialization checks for the serial graph correction."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import mesh
from mpi4py import MPI
from petsc4py import PETSc
import ufl

if np.dtype(PETSc.ScalarType) != np.dtype("float64") or MPI.COMM_WORLD.size != 1:
    pytest.skip("Serial real-PETSc initialization experiment",allow_module_level=True)

from tools.verification.advection_diffusion_limited import limited_solve
from tools.verification.advection_diffusion_positivity import graph_solve
from tools.verification.advection_diffusion_obstacle import integral

pytestmark=[pytest.mark.fenics,pytest.mark.simulation,pytest.mark.slow]


@pytest.mark.parametrize("fraction",[.2,.8])
def test_independent_starts_recover_affine_solution_without_mutating_data(fraction):
    domain=mesh.create_unit_square(MPI.COMM_WORLD,4,4)
    x=ufl.SpatialCoordinate(domain)
    low,_,system=graph_solve(domain,(1.,.4),.001+.002*x[0],.998,
        [(lambda p: np.ones(p.shape[1],dtype=bool),x[0])],return_system=True)
    original=low.x.array.copy()
    source=system["b"].copy()
    initial=np.full_like(original,fraction)
    initial[system["fixed"]]=original[system["fixed"]]
    supplied=initial.copy()
    result,diagnostic=limited_solve(low,system,cfl=.45,upper_bound=1.,
        acceleration="anderson",source_augmentation=True,initial_values=initial)
    assert np.sqrt(integral(domain,(result-x[0])**2*ufl.dx))<1e-8
    assert diagnostic["relative_nonlinear_residual"]<=1e-10
    np.testing.assert_array_equal(low.x.array,original)
    np.testing.assert_array_equal(system["b"],source)
    np.testing.assert_array_equal(initial,supplied)


@pytest.mark.parametrize("invalid",["shape","nan","complex","boundary","lower","upper"])
def test_invalid_initial_values_are_rejected_without_mutation(invalid):
    domain=mesh.create_unit_square(MPI.COMM_WORLD,2,2)
    low,_,system=graph_solve(domain,(1.,0.),.01,1.,
        [(lambda p: np.isclose(p[0],0.),0.)],return_system=True)
    original=low.x.array.copy()
    initial=np.full_like(original,.5)
    initial[system["fixed"]]=original[system["fixed"]]
    free=system["free"][0]
    if invalid=="shape": initial=initial[:-1]
    elif invalid=="nan": initial[free]=np.nan
    elif invalid=="complex": initial=initial.astype(complex)+1j
    elif invalid=="boundary": initial[np.flatnonzero(system["fixed"])[0]]=1.
    elif invalid=="lower": initial[free]=-.1
    elif invalid=="upper": initial[free]=1.1
    supplied=initial.copy()
    source=system["b"].copy()
    with pytest.raises(ValueError):
        limited_solve(low,system,upper_bound=1.,source_augmentation=True,initial_values=initial)
    np.testing.assert_array_equal(low.x.array,original)
    np.testing.assert_array_equal(system["b"],source)
    np.testing.assert_array_equal(initial,supplied)


def test_zero_background_converges_from_independent_bounded_starts():
    from tools.verification.advection_diffusion_initialization import compare_starts
    report=compare_starts(16)
    assert report["initialization_l2_difference"] is not None
    assert report["initialization_l2_difference"]<1e-8
    for case in report["cases"]:
        diagnostic=case["cases"][0]
        assert diagnostic["status"]=="converged",diagnostic
        assert diagnostic["initialization"]=="explicit"
        assert diagnostic["concentration_min"]>=-1e-12
        assert diagnostic["concentration_max"]<=1+1e-12
        assert diagnostic["relative_nonlinear_residual"]<=1e-10
        assert diagnostic["numerical_budget_normalized_error"]<1e-8
        assert diagnostic["l2_error"]<.006

def test_finer_signed_source_failure_remains_explicit():
    from tools.verification.advection_diffusion_capacity import reproduce
    report=reproduce()
    assert not report["numerical_case_passed"]
    assert report["failure_capture_passed"]
    diagnostic=report["case"]["cases"][0]
    assert diagnostic["status"]=="failed"
    assert "no available neighbour capacity: lower" in diagnostic["error"]
    details=diagnostic["failure_details"]
    assert details["bound"]=="lower"
    assert details["iteration"]>0
    assert details["available_capacity"]==0.
    assert details["demand"]>0.
    assert max(details["neighbour_values"])<=0.
    assert min(details["neighbour_values"])>=-1e-12
    assert details["minimum_free_concentration"]>=-1e-12
    assert len(details["coordinates"])==3
