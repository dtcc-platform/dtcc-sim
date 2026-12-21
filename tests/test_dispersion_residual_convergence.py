"""Convergence summaries preserve nonmonotone and noncompetitive outcomes."""
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_residual_convergence import trend_metrics
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_decreasing_sequence_uses_actual_ratios_without_order_claim():
    r=trend_metrics([.4,.14,.04],[.4,.23,.14])
    assert r["adaptive_successive_error_ratios"]==pytest.approx([.35,2/7])
    assert r["adaptive_errors_decrease"]
    assert r["adaptive_beats_uniform_at_refined_levels"]
    assert not r["formal_mesh_order_claimed"]
    assert not r["asymptotic_convergence_established"]


def test_nonmonotone_and_worse_level_are_retained():
    r=trend_metrics([.4,.14,.18],[.4,.23,.14])
    assert not r["adaptive_errors_decrease"]
    assert not r["adaptive_beats_uniform_at_refined_levels"]
    assert r["adaptive_successive_error_ratios"][-1]>1


@pytest.mark.parametrize("a,u",[
    ([.4,.1],[.4,.2]),
    ([.4,0.,.1],[.4,.2,.1]),
    ([.4,float("nan"),.1],[.4,.2,.1])])
def test_invalid_sequences_are_rejected(a,u):
    with pytest.raises(ValueError):
        trend_metrics(a,u)
