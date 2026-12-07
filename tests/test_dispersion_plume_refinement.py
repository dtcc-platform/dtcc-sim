"""Conservative aggregation of observed concentration-change contributions."""
import numpy as np
import pytest
pytest.importorskip("dolfinx")
from tools.verification.dispersion_plume_refinement import aggregate_change
pytestmark=[pytest.mark.fenics,pytest.mark.simulation]


def test_aggregate_preserves_energy_and_unmarked_zero_cells():
    result=aggregate_change(np.array([2,0,2,1]),np.array([.5,2.,1.5,3.]),4)
    np.testing.assert_array_equal(result,[2.,3.,2.,0.])
    assert result.sum()==7.


@pytest.mark.parametrize("parent,energy,count",[
    ([-1],[1.],2),([2],[1.],2),([0,1],[1.],2),
    ([0],[-1.],2),([0],[float("nan")],2),([0],[float("inf")],2)])
def test_invalid_parent_or_energy_is_rejected(parent,energy,count):
    with pytest.raises(ValueError):
        aggregate_change(parent,energy,count)
