"""Independent exact-field checks for interpolation on stored P1 topology."""

import numpy as np
import pytest

pytest.importorskip("matplotlib")
from tools.verification.advection_diffusion_mesh_start import interpolate_p1


def test_affine_field_and_signed_vertex_values_are_preserved():
    points=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    cells=np.array([[0,1,2],[0,2,3]])
    values=2+3*points[:,0]-4*points[:,1]
    queries=np.vstack((points,[[.23,.61],[.79,.17]]))
    before=points.copy(),cells.copy(),values.copy()
    actual,diagnostic=interpolate_p1(points,cells,values,queries)
    np.testing.assert_allclose(actual,2+3*queries[:,0]-4*queries[:,1],atol=2e-15,rtol=0.)
    assert actual[3]==-2.
    assert diagnostic["partition_error"]<1e-14
    for original,current in zip(before,(points,cells,values)):
        np.testing.assert_array_equal(original,current)


def test_stored_diagonal_controls_piecewise_linear_values():
    points=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    cells=np.array([[0,1,2],[0,2,3]])
    values=np.array([0.,0.,0.,1.])
    actual,diagnostic=interpolate_p1(points,cells,values,np.array([[.25,.75],[.75,.25]]))
    np.testing.assert_allclose(actual,[.5,0.],atol=1e-15,rtol=0.)
    assert diagnostic["minimum_weight"]>=0.


def test_outside_points_are_rejected_without_extrapolation():
    points=np.array([[0.,0.],[1.,0.],[0.,1.]])
    with pytest.raises(ValueError,match="outside"):
        interpolate_p1(points,np.array([[0,1,2]]),np.array([0.,1.,1.]),np.array([[1.,1.]]))
