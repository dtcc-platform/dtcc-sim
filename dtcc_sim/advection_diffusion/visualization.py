"""Native Core previews of piecewise-linear scalar concentration."""

from copy import deepcopy
from numbers import Real
import numpy as np


def concentration_slice(mesh, *, height, field="concentration"):
    """Return a horizontal Core Mesh with exact CG1 triangle-mean values.

    Height is in the input coordinate frame, strictly inside the volume extent.
    The input field must be a scalar vertex field. Intersections interpolate
    linearly along tetrahedral edges; triangle means are exact for that linear
    field. This is a visualization of the 3D result, not a separate 2D solve.
    Fluid holes remain empty, retaining the building cross-section.
    """
    from dtcc_core.model import VolumeMesh, Mesh, Field

    if not isinstance(mesh, VolumeMesh):
        raise TypeError("concentration_slice requires a Core VolumeMesh")
    if isinstance(height, bool) or not isinstance(height, Real) or not np.isfinite(height):
        raise ValueError("height must be a finite real input-coordinate elevation")
    points, cells = np.asarray(mesh.vertices), np.asarray(mesh.cells)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or cells.ndim != 2
            or cells.shape[1] != 4 or not len(cells) or cells.dtype.kind not in "iu"
            or cells.min() < 0 or cells.max() >= len(points)):
        raise ValueError("Expected finite vertices and valid tetrahedral cells")
    if not points[:, 2].min() < height < points[:, 2].max():
        raise ValueError("height must lie strictly inside the volume's vertical extent")
    fields = [f for f in mesh.fields if f.name == field]
    if len(fields) != 1 or fields[0].dim != 1 or fields[0].association != "vertex":
        raise ValueError("Select exactly one scalar vertex field")
    source = fields[0]
    values = np.asarray(source.values)
    if values.dtype.kind not in "fi" or values.size != len(points) or not np.isfinite(values).all():
        raise ValueError("The scalar vertex field must have finite values in vertex order")
    values = values.ravel()
    levels = points[:, 2]-height
    cuts = cells[(levels[cells].min(axis=1) < 0) & (levels[cells].max(axis=1) >= 0)]
    vertices, interpolated, faces, cache = [], [], [], {}

    def node(key, point, value):
        if key not in cache:
            cache[key] = len(vertices)
            vertices.append(point)
            interpolated.append(value)
        return cache[key]

    for cell in cuts:
        polygon = [node(("vertex", int(i)), points[i].copy(), values[i])
                   for i in cell if levels[i] == 0]
        for j, k in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
            a, b = sorted((int(cell[j]), int(cell[k])))
            if (levels[a] < 0 < levels[b]) or (levels[b] < 0 < levels[a]):
                fraction = -levels[a]/(levels[b]-levels[a])
                point = points[a]+fraction*(points[b]-points[a])
                point[2] = height
                value = values[a]+fraction*(values[b]-values[a])
                polygon.append(node(("edge", a, b), point, value))
        if len(polygon) < 3:
            continue
        xy = np.asarray([vertices[i][:2] for i in polygon])
        center = xy.mean(axis=0)
        order = np.argsort(np.arctan2(xy[:, 1]-center[1], xy[:, 0]-center[0]))
        polygon = np.asarray(polygon)[order]
        faces.extend((polygon[0], polygon[i], polygon[i+1]) for i in range(1, len(polygon)-1))
    if not faces:
        raise ValueError("The selected plane has no fluid cross-section")
    faces = np.asarray(faces, dtype=np.int64)
    means = np.asarray(interpolated)[faces].mean(axis=1)
    used, inverse = np.unique(faces, return_inverse=True)
    result = Mesh(vertices=np.asarray(vertices, dtype=float)[used],
                  faces=inverse.reshape(-1, 3))
    result.transform = deepcopy(mesh.transform)
    result.fields = [Field(name=field, association="face", dim=1, unit=source.unit,
                           values=means,
                           description=f"Mean {field} on a horizontal CG1 slice at z={height:g}")]
    return result
