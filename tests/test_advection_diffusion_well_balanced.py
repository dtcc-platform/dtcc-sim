"""Source-balanced reference identities and independently known equilibria."""

import numpy as np
import pytest

pytest.importorskip("dolfinx")
from dolfinx import fem
from mpi4py import MPI
from petsc4py import PETSc
if np.dtype(PETSc.ScalarType)!=np.dtype("float64") or MPI.COMM_WORLD.size!=1:
    pytest.skip("Serial real-PETSc reference experiment",allow_module_level=True)

from tools.verification.advection_diffusion_well_balanced import prepare,reference
pytestmark=[pytest.mark.fenics,pytest.mark.simulation,pytest.mark.slow]


@pytest.mark.parametrize("distorted",[False,True])
def test_aligned_affine_equilibrium_is_preserved(distorted):
    import ufl
    model,low,system,problem=prepare(8,"affine",distorted)
    exact=fem.Function(low.function_space)
    exact.interpolate(fem.Expression(problem["exact"],low.function_space.element.interpolation_points))
    residual,data=model.evaluate(exact.x.array)
    assert np.linalg.norm(residual[model.free])<1e-12
    assert np.max(abs(model.d*(exact.x.array[model.i]-exact.x.array[model.j])-data["balancing"]))<1e-13
    assert data["identity_error"]<1e-12
    assert data["bar_bound_violation"]<1e-12


def test_signed_source_zero_and_random_states_are_finite_and_conservative():
    model,low,system,_=prepare(8,"sharp")
    assert np.any(system["b"][model.free]<0.)
    source=system["b"].copy()
    for values in (np.zeros(model.n),np.random.default_rng(431).normal(size=model.n)):
        original=values.copy()
        residual,data=model.evaluate(values)
        assert np.isfinite(residual).all()
        assert data["identity_error"]<1e-12
        assert data["bar_bound_violation"]<1e-12
        assert abs(data["correction_sum"])<1e-12
        np.testing.assert_array_equal(values,original)
        np.testing.assert_array_equal(system["b"],source)


@pytest.mark.parametrize("omega",[.5,.25])
def test_affine_solution_is_recovered_from_zero_interior(omega):
    report,_=reference(8,"affine",omega=omega,max_iterations=1000)
    assert report["algebraic_converged"]
    assert report["relative_nonlinear_residual"]<=1e-10
    assert report["l2_error"]<1e-8
    assert report["physical_bounds_passed"]
    assert report["numerical_budget_normalized_error"]<1e-8


def test_nonnegative_emission_control_preserves_positivity_and_budget():
    report,_=reference(16,"emission",omega=.25,max_iterations=1000)
    assert report["algebraic_converged"]
    assert report["positivity_conditions_checked"]
    assert report["physical_bounds_passed"]
    assert report["declared_upper_bound"] is None
    assert report["l2_error"] is None
    assert report["numerical_budget_normalized_error"]<1e-8
    assert report["source_quadrature_relative_error"]<1e-8


def test_algebraic_convergence_is_not_original_physical_acceptance():
    report,_=reference(32,"sharp",True,True,omega=.25,max_iterations=500)
    assert report["algebraic_converged"]
    assert report["relative_nonlinear_residual"]<=1e-10
    assert report["concentration_min"]<-.001
    assert not report["physical_bounds_passed"]
    assert not report["positivity_conditions_checked"]
    assert not report["nonpositive_offdiagonals"]
