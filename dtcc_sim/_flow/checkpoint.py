"""Partition-independent checkpoints for accepted wind solutions."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ..coordinates import match_coordinates, validate_metric_crs
from ..navierstokes.parameters import NavierStokesParameters


_SCHEMA = "dtcc-wind-state-v1"


def checkpoint_path(path):
    path = Path(path).expanduser().absolute()
    if path.suffix.lower() != ".npz":
        raise ValueError("wind_state_path must name a .npz wind checkpoint")
    return path


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _owned_coefficients(function):
    space = function.function_space
    owned = space.dofmap.index_map.size_local
    block_size = space.dofmap.index_map_bs
    points = space.tabulate_dof_coordinates()[:owned]
    return points, function.x.array[:owned * block_size].reshape(owned, block_size)


def save_wind_state(path, solver, domain, velocity, pressure):
    """Export owned mesh entities and full P2 wind coefficients from all ranks."""
    from dolfinx.mesh import entities_to_geometry
    from .solver import _wall_distance_scale

    comm = domain.comm
    geometry = domain.geometry.index_map()
    global_vertices = geometry.local_to_global(
        np.arange(geometry.size_local + geometry.num_ghosts, dtype=np.int32)
    )
    owned_cells = domain.topology.index_map(3).size_local
    owned_facets = solver.markers.indices < domain.topology.index_map(2).size_local
    facets = entities_to_geometry(domain, 2, solver.markers.indices[owned_facets])
    arrays = {
        "vertices": solver.coordinate_frame.to_input(domain.geometry.x[:geometry.size_local]),
        "cells": global_vertices[domain.geometry.dofmaps[0][:owned_cells]],
        "faces": global_vertices[facets],
        "markers": solver.markers.values[owned_facets],
    }
    for name, function in (("velocity", velocity), ("pressure", pressure)):
        arrays[name + "_points"], arrays[name + "_values"] = _owned_coefficients(function)
    scale = None
    if solver.wall_potential is not None:
        arrays["potential_points"], arrays["potential_values"] = _owned_coefficients(solver.wall_potential)
        scale = _wall_distance_scale(domain)

    pieces = comm.gather(arrays, root=0)
    failure = None
    if comm.rank == 0:
        try:
            data = {name: np.concatenate([piece[name] for piece in pieces]) for name in arrays}
            bounds = solver.bounds
            if hasattr(bounds, "xmin"):
                bounds = (bounds.xmin, bounds.ymin, bounds.xmax, bounds.ymax)
            metadata = {
                "schema": _SCHEMA,
                "requested_bounds": list(bounds) if bounds is not None else None,
                "coordinate_frame": solver.coordinate_frame.as_dict(),
                "wind_parameters": solver.params.model_dump(mode="json"),
                "diagnostics": solver.diagnostics,
                "mpi_ranks": comm.size,
                "wall_distance_scale": scale,
                "sha256": {name: _digest(array) for name, array in data.items()},
            }
            data["metadata"] = np.array(json.dumps(metadata, allow_nan=False, default=lambda value: value.tolist()))
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                    temporary = Path(file.name)
                    np.savez(file, **data)
                temporary.replace(path)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
    failure = comm.bcast(failure, root=0)
    if failure is not None:
        raise OSError(f"Cannot write wind checkpoint {path}: {failure}")


@dataclass
class WindState:
    """Input mesh and accepted coefficients for serial transport."""

    mesh: object
    params: NavierStokesParameters
    metadata: dict
    coefficients: dict
    sha256: str

    def restore(self, domain):
        """Bind the saved coefficients to the same mesh in its local frame."""
        from dolfinx import fem
        from .solver import _distance_from_potential, _mixing_length, _strain_magnitude

        def bind(name, degree, shape=()):
            space = fem.functionspace(domain, ("Lagrange", degree, shape) if shape else ("Lagrange", degree))
            indices = match_coordinates(
                self.coefficients[name + "_points"], space.tabulate_dof_coordinates(),
                error=f"Wind checkpoint {name} nodes do not match the transport mesh",
            )
            field = fem.Function(space, name=name)
            field.x.array[:] = self.coefficients[name + "_values"][indices].ravel()
            field.x.scatter_forward()
            return field

        velocity = bind("velocity", 2, (3,))
        pressure = bind("pressure", 1)
        if self.params.turbulence_model == "constant":
            eddy = self.params.nu_t
        else:
            potential = bind("potential", 2)
            distance = _distance_from_potential(potential, self.metadata["wall_distance_scale"])
            length = _mixing_length(self.params, distance)
            if self.params.turbulence_model == "abl":
                eddy = self.params.friction_velocity * length
            else:
                eddy = length**2 * _strain_magnitude(self.params, velocity)
        return velocity, pressure, eddy


def load_wind_state(path):
    """Read and validate a data-only checkpoint and build its native mesh."""
    from dtcc_core.model import VolumeMesh

    with checkpoint_path(path).open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        with np.load(file, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("schema") != _SCHEMA:
                raise ValueError("Unsupported wind checkpoint schema")
            state = {name: archive[name] for name in archive.files if name != "metadata"}
    if {name: _digest(values) for name, values in state.items()} != metadata["sha256"]:
        raise ValueError("Wind checkpoint checksum mismatch")
    diagnostics = metadata["diagnostics"]
    if diagnostics.get("stop_reason") != "converged" or not diagnostics.get("convergence", {}).get("finite_fields"):
        raise ValueError("Dispersion requires an accepted wind checkpoint")
    params = NavierStokesParameters.model_validate(metadata["wind_parameters"])
    if params.side_top_boundary != "slip" or params.closed_cavity or params.wind_speed <= 0.:
        raise ValueError("Dispersion requires slip side/top, open inlet/outlet and positive wind speed")

    vertices, cells, faces, markers = (state.pop(name) for name in ("vertices", "cells", "faces", "markers"))
    if vertices.dtype != np.float64 or vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("Invalid wind checkpoint vertices")
    for label, entities, width in (("cells", cells, 4), ("faces", faces, 3)):
        if (entities.dtype.kind not in "iu" or entities.ndim != 2 or entities.shape[1] != width
                or not len(entities) or entities.min() < 0 or entities.max() >= len(vertices)):
            raise ValueError(f"Invalid wind checkpoint {label}")
    if markers.shape != (len(faces),) or markers.dtype != np.int32:
        raise ValueError("Invalid wind checkpoint facet markers")
    fields = {"velocity": 3, "pressure": 1}
    if params.turbulence_model != "constant":
        fields["potential"] = 1
        scale = metadata["wall_distance_scale"]
        if not np.isfinite(scale) or scale <= 0.:
            raise ValueError("Invalid wind checkpoint wall distance scale")
    for name, dim in fields.items():
        points, values = (state.get(f"{name}_{suffix}") for suffix in ("points", "values"))
        if (points is None or values is None or points.dtype != np.float64 or values.dtype != np.float64
                or points.ndim != 2 or points.shape[1] != 3 or not len(points)
                or values.shape != (len(points), dim) or not np.isfinite(points).all() or not np.isfinite(values).all()):
            raise ValueError(f"Invalid wind checkpoint {name} coefficients")

    mesh = VolumeMesh(vertices=vertices, cells=cells, boundary_faces=faces, boundary_markers=markers)
    crs = validate_metric_crs(metadata["coordinate_frame"]["input_crs"])
    if crs is not None:
        mesh.transform.srs = crs
    return WindState(mesh, params, metadata, state, checksum)
