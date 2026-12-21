"""Traceable SI point and road-line emissions in a declared metric input frame."""

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import math
import numpy as np


_SUPPORT_SIGMAS = 8.


def _inside(points, lower, upper):
    return ((points >= lower[:, None]) & (points <= upper[:, None])).all(axis=0)


def _positive(value, name, *, zero=False):
    try:
        finite = not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return float(value)


def _parse_emissions(raw):
    def invalid(value):
        raise ValueError(f"Nonfinite JSON constant {value} is not allowed")
    def finite_float(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number
    data = json.loads(raw, parse_constant=invalid, parse_float=finite_float)
    if not isinstance(data, dict):
        raise ValueError("Emissions must be a FeatureCollection object")
    return data


def load_emissions(path):
    """Read a local GeoJSON inventory into an Engine-compatible JSON object."""
    return _parse_emissions(Path(path).expanduser().resolve().read_bytes())


class EmissionInventory:
    """Evaluate Gaussian-regularized kg/s point and kg/(m s) line sources.

    Coordinates are explicit 3D release positions in metres. Kernels integrate
    to the declared rates in unbounded space. Fluid-domain truncation is retained,
    until normalize_on_mesh is called. Fluid normalization preserves each
    supplied mass rate and records independently audited factors.
    """

    def __init__(self, source, *, crs):
        if isinstance(source, Mapping):
            self.path = None
            try:
                raw = json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
                data = json.loads(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError("Emissions must contain finite JSON-compatible data") from exc
        else:
            self.path = Path(source).expanduser().resolve()
            raw = self.path.read_bytes()
            data = _parse_emissions(raw)
        if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
            raise ValueError("Emissions must be a FeatureCollection")
        if "coordinate_crs" not in data or data["coordinate_crs"] != crs:
            raise ValueError("Emission coordinate_crs must match the mesh CRS; use null for local metres")
        from ..coordinates import validate_metric_crs
        validate_metric_crs(crs)
        pollutant = data.get("pollutant")
        if not isinstance(pollutant, str) or not pollutant.strip():
            raise ValueError("Emissions require a pollutant identity")
        meta = data.get("metadata", {})
        if not isinstance(meta, dict) or any(not isinstance(meta.get(k), str) or not meta[k].strip() for k in ("reference", "license", "period", "status")):
            raise ValueError("Emissions require reference, license, period and status metadata")
        if meta["status"] not in ("inventory", "scenario"):
            raise ValueError("Emission status must be inventory or scenario")
        if meta["status"] == "inventory" and not meta["reference"].startswith(("https://", "http://")):
            raise ValueError("Inventory data require an attributable source URL")
        features = data.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("Emissions require a nonempty feature list")
        self.kernels = []
        self.kernel_features = []
        self.feature_ids = []
        checkpoints = []
        total = 0.
        ids = set()
        for feature in features:
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise ValueError("Every emission entry must be a Feature")
            identity = feature.get("id")
            if not isinstance(identity, str) or not identity.strip() or identity in ids:
                raise ValueError("Emission feature IDs must be unique nonempty strings")
            ids.add(identity)
            self.feature_ids.append(identity)
            feature_index = len(self.feature_ids)-1
            props, geom = feature.get("properties", {}), feature.get("geometry", {})
            if not isinstance(props, dict) or not isinstance(geom, dict):
                raise ValueError("Emission geometry and properties must be objects")
            if props.get("pollutant", pollutant) != pollutant:
                raise ValueError("A transport run supports one consistently declared pollutant")
            sigma = _positive(props.get("sigma_m"), "sigma_m")
            try:
                points = np.asarray(geom.get("coordinates"), dtype=float)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("Emission coordinates must be finite numeric positions") from exc
            kind = geom.get("type")
            if kind == "Point":
                if points.shape != (3,) or not np.isfinite(points).all():
                    raise ValueError("Point coordinates must contain three finite metric values")
                if props.get("unit") != "kg/s":
                    raise ValueError("Point emission unit must be kg/s")
                rate = _positive(props.get("rate"), "rate", zero=True)
                self.kernels.append(("point", points.copy(), None, sigma, rate))
                self.kernel_features.append(feature_index)
                checkpoints.append(points.copy())
                total += rate
            elif kind == "LineString":
                if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
                    raise ValueError("Road coordinates must be finite 3D LineString vertices")
                if props.get("unit") != "kg/(m s)":
                    raise ValueError("Road emission unit must be kg/(m s)")
                rate = _positive(props.get("rate"), "rate", zero=True)
                for a, b in zip(points[:-1], points[1:]):
                    length = float(np.linalg.norm(b-a))
                    if not math.isfinite(length) or length <= 0:
                        raise ValueError("Road segments must have finite positive length")
                    self.kernels.append(("line", a.copy(), b.copy(), sigma, rate))
                    self.kernel_features.append(feature_index)
                    checkpoints.extend((a.copy(), (a+b)/2, b.copy()))
                    total += rate*length
            else:
                raise ValueError("Emission geometry must be Point or LineString")
        if not math.isfinite(total):
            raise ValueError("Total declared emission must be finite")
        self.kernel_features = np.asarray(self.kernel_features, dtype=int)
        self.scales = np.ones(len(self.kernels))
        self._sampling_bounds = None
        self.checkpoints = np.unique(np.asarray(checkpoints), axis=0)
        self.report = dict(type="point_and_road_inventory", path=str(self.path) if self.path else None,
            input_kind="local_file" if self.path else "inline_geojson",
            content_hash="original file bytes" if self.path else "canonical finite JSON",
            sha256=hashlib.sha256(raw).hexdigest(), implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), coordinate_crs=crs,
            pollutant=pollutant, metadata=meta, features=features,
            full_space_emission_kg_s=total, unit="kg/(m^3 s)",
            normalization="analytic unbounded-space kernels; fluid truncation retained; no renormalization",
            release_model="passive Gaussian regularization; no stack plume rise or chemistry")

    def _kernel(self, index, points):
        from scipy.special import erf, erfc
        kind, a, b, sigma, rate = self.kernels[index]
        relative = points-a[:, None]
        if kind == "point":
            return rate/(math.pi**1.5*sigma**3)*np.exp(-np.sum(relative**2, axis=0)/sigma**2)
        delta = b-a
        length = float(np.linalg.norm(delta))
        direction = delta/length
        along = direction@relative
        perpendicular = relative-direction[:, None]*along
        hi, lo = along/sigma, (along-length)/sigma
        difference = np.empty_like(along)
        positive, negative = lo >= 0, hi <= 0
        middle = ~(positive | negative)
        difference[positive] = erfc(lo[positive])-erfc(hi[positive])
        difference[negative] = erfc(-hi[negative])-erfc(-lo[negative])
        difference[middle] = erf(hi[middle])-erf(lo[middle])
        return rate/(2*math.pi*sigma**2)*np.exp(-np.sum(perpendicular**2, axis=0)/sigma**2)*difference

    def normalize_on_mesh(self, mesh, *, degree=18):
        """Conserve each declared emission in fluid with independently audited weights."""
        import basix
        vertices, cells = np.asarray(mesh.vertices), np.asarray(mesh.cells)
        origin = vertices.min(axis=0)
        tetrahedra = (vertices-origin)[cells]
        determinants = abs(np.linalg.det(tetrahedra[:, 1:]-tetrahedra[:, :1]))
        if not np.isfinite(determinants).all() or np.any(determinants <= 0):
            raise ValueError("Emission normalization requires finite nondegenerate fluid tetrahedra")
        cell_min = tetrahedra.min(axis=1) + origin
        cell_max = tetrahedra.max(axis=1) + origin
        lower = np.array([a if b is None else np.minimum(a, b) for _, a, b, _, _ in self.kernels])
        upper = np.array([a if b is None else np.maximum(a, b) for _, a, b, _, _ in self.kernels])
        padding = _SUPPORT_SIGMAS * np.array([sigma for _, _, _, sigma, _ in self.kernels])[:, None]
        lower -= padding
        upper += padding

        def integrals(quadrature_degree, kernel_indices):
            x, weights = basix.make_quadrature(basix.CellType.tetrahedron, quadrature_degree)
            lam = np.c_[1-x.sum(axis=1), x]
            totals = np.zeros(len(self.kernels))
            lower_bounds, upper_bounds = lower[kernel_indices], upper[kernel_indices]
            for begin in range(0, len(cells), 64):
                batch = slice(begin, begin + 64)
                overlaps = ((cell_min[batch, None] <= upper_bounds) &
                            (cell_max[batch, None] >= lower_bounds)).all(axis=2)
                candidates = np.flatnonzero(overlaps.any(axis=0))
                if not len(candidates):
                    continue
                points_by_cell = lam @ tetrahedra[batch] + origin
                weights_by_cell = determinants[batch, None] * weights
                for j in candidates:
                    i = kernel_indices[j]
                    nearby = overlaps[:, j]
                    points = points_by_cell[nearby].reshape(-1, 3).T
                    inside = _inside(points, lower[i], upper[i])
                    w = weights_by_cell[nearby].ravel()[inside]
                    totals[i] += np.sum(w * self._kernel(i, points[:, inside]))
            return totals

        all_kernels = np.arange(len(self.kernels))
        raw = integrals(degree, all_kernels)
        target = np.array([rate if kind == "point" else rate*np.linalg.norm(b-a)
                           for kind, a, b, sigma, rate in self.kernels])
        if not np.isfinite(raw).all():
            raise ValueError("Emission kernel is unresolved in the fluid mesh")
        count = len(self.feature_ids)
        feature_target = np.bincount(self.kernel_features, weights=target, minlength=count)
        feature_raw = np.bincount(self.kernel_features, weights=raw, minlength=count)
        # A padded box omits at most 3 erfc(8) of the unbounded mass. Retain the
        # entire Gaussian for features where little of their mass reaches fluid.
        full_tail = (feature_target > 0) & (feature_raw < 1e-10 * feature_target)
        fallback = np.flatnonzero(full_tail[self.kernel_features])
        if len(fallback):
            lower[fallback], upper[fallback] = -np.inf, np.inf
            raw[fallback] = integrals(degree, fallback)[fallback]
            feature_raw = np.bincount(self.kernel_features, weights=raw, minlength=count)
        if (not np.isfinite(feature_raw).all() or not np.isfinite(feature_target).all()
                or np.any((feature_target > 0) & (feature_raw <= 0))):
            raise ValueError("Emission feature is unresolved in the fluid mesh")
        with np.errstate(over="ignore", invalid="ignore"):
            factors = np.divide(feature_target, feature_raw, out=np.ones_like(feature_raw), where=feature_raw > 0)
        if not np.isfinite(factors).all():
            raise ValueError("Emission normalization is unresolved; widen the kernel or refine the mesh")
        higher_raw = np.bincount(self.kernel_features, weights=integrals(degree+4, all_kernels), minlength=count)
        with np.errstate(over="ignore", invalid="ignore"):
            higher = higher_raw*factors
            error = np.divide(abs(higher-feature_target), feature_target,
                              out=np.zeros_like(feature_target), where=feature_target > 0)
        if not np.isfinite(higher).all() or not np.isfinite(error).all() or error.max(initial=0.) >= 1e-8:
            raise ValueError("Emission normalization quadrature is unresolved; widen the kernel or refine the mesh")
        self.scales = factors[self.kernel_features]
        self._sampling_bounds = lower, upper
        self.report.update(normalization="one factor per point/road feature; independent of collinear segmentation; no concentration clipping",
            kernel_support_sigmas=_SUPPORT_SIGMAS,
            full_tail_feature_ids=[identity for identity, keep in zip(self.feature_ids, full_tail) if keep],
            normalization_quadrature_degree=degree, normalization_audit_degree=degree+4,
            normalization_audit_relative_error=float(error.max(initial=0.)),
            unnormalized_fluid_fractions=np.divide(feature_raw, feature_target, out=np.zeros_like(feature_raw), where=feature_target > 0).tolist(),
            normalization_feature_ids=list(self.feature_ids),
            normalization_factors=factors.tolist(),
            declared_feature_emission_kg_s=feature_target.tolist(),
            normalization_mesh_vertices_sha256=hashlib.sha256(np.ascontiguousarray(vertices).tobytes()).hexdigest(),
            normalization_mesh_cells_sha256=hashlib.sha256(np.ascontiguousarray(cells).tobytes()).hexdigest())

    def __call__(self, coordinates):
        points = np.asarray(coordinates, dtype=float)
        if points.ndim != 2 or points.shape[0] != 3 or not np.isfinite(points).all():
            raise ValueError("Emission sampling requires finite coordinates shaped (3,N)")
        values = np.zeros(points.shape[1])
        if self._sampling_bounds is None:
            for i, scale in enumerate(self.scales):
                values += scale * self._kernel(i, points)
        elif len(values):
            lower, upper = self._sampling_bounds
            candidate = np.flatnonzero(((lower <= points.max(axis=1)) & (upper >= points.min(axis=1))).all(axis=1))
            for i in candidate:
                inside = _inside(points, lower[i], upper[i])
                values[inside] += self.scales[i] * self._kernel(i, points[:, inside])
        return values
