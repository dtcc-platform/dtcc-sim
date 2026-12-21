"""Independent geometry and affine-field checks for horizontal previews."""

from copy import deepcopy
import numpy as np
import pytest
from dtcc_core import BoxMesh
from dtcc_core.model import Field
from dtcc_sim.advection_diffusion import concentration_slice
from dtcc_sim.navierstokes.domains import bluff_body_mesh


def areas(mesh):
    p = mesh.vertices[mesh.faces]
    a, b = p[:, 1, :2]-p[:, 0, :2], p[:, 2, :2]-p[:, 0, :2]
    return (a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2


@pytest.mark.parametrize("level", [.37, .5])
def test_affine_slice_preserves_values_integral_and_input(level):
    mesh = BoxMesh(3, 2, 2)
    origin = np.array([319845., 6397785., 19.])
    mesh.vertices += origin
    mesh.transform.srs = "EPSG:3006"
    mesh.fields = [Field(name="concentration", association="vertex", dim=1,
                        unit="kg/m^3", values=1+.1*(mesh.vertices[:, 0]-origin[0])
                        +.2*(mesh.vertices[:, 1]-origin[1])+.3*(mesh.vertices[:, 2]-origin[2]))]
    before = deepcopy(mesh)
    result = concentration_slice(mesh, height=origin[2]+level)
    center = result.vertices[result.faces].mean(axis=1)-origin
    np.testing.assert_allclose(result.fields[0].values, 1+.1*center[:, 0]+.2*center[:, 1]+.3*center[:, 2], atol=1e-10)
    area = areas(result)
    assert np.all(area > 0)
    assert area.sum() == pytest.approx(1., abs=1e-12)
    assert area@result.fields[0].values == pytest.approx(1.15+.3*level, abs=1e-10)
    assert len(np.unique(np.sort(result.faces, axis=1), axis=0)) == len(result.faces)
    assert result.transform.srs == "EPSG:3006"
    assert result.fields[0].association == "face" and result.fields[0].unit == "kg/m^3"
    np.testing.assert_array_equal(mesh.vertices, before.vertices)
    np.testing.assert_array_equal(mesh.fields[0].values, before.fields[0].values)


@pytest.mark.parametrize("height, expected", [(.5, 11.), (1.5, 12.)])
def test_building_cross_section_remains_a_hole(height, expected):
    mesh = bluff_body_mesh()
    mesh.fields = [Field(name="concentration", association="vertex", values=np.ones(len(mesh.vertices)))]
    result = concentration_slice(mesh, height=height)
    assert areas(result).sum() == pytest.approx(expected)
    if height < 1:
        center = result.vertices[result.faces].mean(axis=1)
        assert not np.any((center[:, 0]>2) & (center[:, 0]<3) & (center[:, 1]>.5) & (center[:, 1]<1.5))


@pytest.mark.parametrize("height", [0., 1., -1., float("nan"), True])
def test_invalid_slice_elevation_is_rejected(height):
    mesh = BoxMesh(1, 1, 1)
    mesh.fields = [Field(name="concentration", association="vertex", values=np.ones(len(mesh.vertices)))]
    with pytest.raises(ValueError, match="height"):
        concentration_slice(mesh, height=height)


def test_missing_or_nonscalar_vertex_field_is_rejected():
    mesh = BoxMesh(1, 1, 1)
    with pytest.raises(ValueError, match="scalar vertex"):
        concentration_slice(mesh, height=.5)
    mesh.fields = [Field(name="concentration", dim=3, association="vertex", values=np.ones((len(mesh.vertices), 3)))]
    with pytest.raises(ValueError, match="scalar vertex"):
        concentration_slice(mesh, height=.5)


def test_tangent_component_does_not_add_phantom_extent():
    from dtcc_core.model import VolumeMesh

    mesh = VolumeMesh(
        vertices=np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1],
                           [10,0,.5], [11,0,0], [10,1,0], [10,0,0]], dtype=float),
        cells=np.array([[0,1,2,3], [4,5,6,7]]))
    mesh.fields = [Field(name="concentration", association="vertex", values=np.ones(8))]
    result = concentration_slice(mesh, height=.5)
    assert len(result.vertices) == 3
    assert result.vertices[:, 0].max() == .5
    assert areas(result).sum() == pytest.approx(.125)
