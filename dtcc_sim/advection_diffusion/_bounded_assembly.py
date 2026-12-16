"""Conservative tetrahedral assembly with fully classified exterior boundaries."""

import numpy as np
from dolfinx import fem, mesh as dmesh
from scipy import sparse
from ._bounded_kernel import rule, geometry


def resolve_boundaries(domain, specifications, facet_tags):
    domain.topology.create_entities(2)
    domain.topology.create_connectivity(2, 3)
    exterior = dmesh.exterior_facet_indices(domain.topology)
    points = dmesh.compute_midpoints(domain, 2, exterior).T
    if facet_tags is not None:
        if not isinstance(facet_tags, dmesh.MeshTags):
            raise TypeError("facet_tags must be DOLFINx MeshTags")
        if facet_tags.dim != 2 or facet_tags.topology is not domain.topology._cpp_object:
            raise ValueError("facet_tags must be dimension-2 tags from the supplied mesh")
    assignments = {}
    groups = []
    for spec in specifications:
        if spec.tags:
            if facet_tags is None:
                raise ValueError("Tag-selected boundaries require facet_tags")
            selected = np.unique(np.concatenate([facet_tags.find(tag) for tag in spec.tags]))
            if not len(selected):
                raise ValueError(f"Boundary tags {spec.tags} matched no facets")
            if not np.isin(selected, exterior).all():
                raise ValueError("Boundary tags must select exterior facets only")
        else:
            mask = np.asarray(spec.selector(points.copy()))
            if mask.dtype != np.dtype(bool) or mask.shape != (len(exterior),):
                raise ValueError("Boundary selector must return one Boolean per exterior facet midpoint")
            selected = exterior[mask]
            if not len(selected):
                raise ValueError("Boundary selector matched no exterior facets")
        for facet in selected:
            if int(facet) in assignments:
                raise ValueError("Boundary specifications overlap on an exterior facet")
            assignments[int(facet)] = len(groups)
        groups.append((spec, selected))
    if len(assignments) != len(exterior):
        raise ValueError(f"Boundary specifications leave {len(exterior)-len(assignments)} exterior facets unclassified")
    if not any(spec.kind == "concentration" for spec in specifications):
        raise ValueError("At least one concentration boundary is required")
    return groups


def assemble(domain, velocity, diffusivity, source, boundary_data, facet_tags, params):
    groups = resolve_boundaries(domain, [s for s, _ in boundary_data], facet_tags)
    V = fem.functionspace(domain, ("Lagrange", 1))
    points = V.tabulate_dof_coordinates()
    cells = V.dofmap.list.copy()
    vertices = points[cells]
    volumes = abs(np.linalg.det(vertices[:, 1:]-vertices[:, :1]))/6
    if not np.isfinite(volumes).all() or np.any(volumes <= 0):
        raise ValueError("Mesh has nonfinite or degenerate tetrahedra")
    fixed_data = {}
    kind_by_nodes = {}
    coefficient_by_nodes = {}
    summaries = []
    lower, upper = params.lower_bound, params.upper_bound
    for index, (spec, facets) in enumerate(groups):
        coefficient = boundary_data[index][1]
        values = coefficient.nodal(V) if coefficient is not None else None
        for facet in facets:
            nodes = np.sort(fem.locate_dofs_topological(V, 2, np.array([facet], dtype=np.int32)))
            if len(nodes) != 3:
                raise ValueError("Expected three CG1 nodes on each triangular exterior facet")
            kind_by_nodes[tuple(nodes)] = spec.kind
            coefficient_by_nodes[tuple(nodes)] = coefficient
            if values is not None:
                for node in nodes:
                    value = float(values[node])
                    if (lower is not None and value < lower-1e-12) or (upper is not None and value > upper+1e-12):
                        raise ValueError("Concentration boundary value violates the concentration bounds")
                    if spec.kind != "concentration":
                        continue
                    if int(node) in fixed_data and not np.isclose(fixed_data[int(node)], value, atol=1e-12, rtol=1e-12):
                        raise ValueError("Concentration boundaries prescribe conflicting values at a shared node")
                    fixed_data[int(node)] = value
        summaries.append(dict(kind=spec.kind, tags=list(spec.tags), facets=len(facets)))
    m = geometry(points, cells)
    N, T = len(points), len(cells)
    size = N+3*len(m["faces"])
    degree = params.quadrature_degree
    source_degree = params.source_quadrature_degree or degree
    xref, lam, w = rule(degree)
    physical = np.einsum("qv,tva->tqa", lam, vertices)
    indices = np.arange(T, dtype=np.int32)
    beta = velocity.sample(xref, indices, physical)
    D = diffusivity.sample(xref, indices, physical)
    D_vertices = diffusivity.sample(np.eye(4)[:, 1:], indices, vertices)
    if min(D.min(), D_vertices.min()) <= 0:
        raise ValueError("Diffusivity must be strictly positive at assembly samples")
    source_xref, source_lam, source_w = rule(source_degree)
    source_samples = None
    if source.expression is not None:
        source_samples = source.sample(source_xref, indices, np.einsum("qv,tva->tqa", source_lam, vertices))
    fixed = dict(fixed_data)
    outlet_rows, outlet_cols, outlet_data = [], [], []
    face_types = {}
    outlet_count = 0
    outlet_rhs = []
    open_degree = params.open_quadrature_degree
    _, face_lam, face_w = rule(6, 2)
    for f in np.flatnonzero(m["incidence"] == 1):
        verts = m["faces"][f]
        kind = kind_by_nodes[tuple(verts)]
        face_types[int(f)] = kind
        if kind == "concentration":
            continue
        if kind == "closed":
            fixed.update((int(N+3*f+j), 0.) for j in range(3))
            continue
        t = int(m["owners"][f])
        k = int(np.flatnonzero(m["face_ids"][t] == f)[0])
        local = [int(np.flatnonzero(cells[t] == v)[0]) for v in verts]
        if kind == "open":
            _, local_lam, local_w = rule(open_degree, 2)
        else:
            local_lam, local_w = face_lam, face_w
        bary = np.zeros((len(local_w), 4))
        bary[:, local] = local_lam
        b = velocity.sample(bary[:, 1:], np.array([t], dtype=np.int32), (local_lam@points[verts])[None, ...])[0]
        bn = b@m["normals"][t, k]
        if kind == "outflow" and bn.min() < -1e-12*max(1., float(abs(b).max())):
            raise ValueError("Advective outflow has incoming velocity; prescribe concentration on inflow facets")
        weights = local_w*2*m["areas"][t, k]
        incoming = np.zeros(3)
        outward = bn
        if kind == "open":
            background = coefficient_by_nodes[tuple(verts)].sample(
                bary[:, 1:], np.array([t], dtype=np.int32), (local_lam@points[verts])[None, ...])[0]
            if (lower is not None and background.min() < lower-1e-12) or (upper is not None and background.max() > upper+1e-12):
                raise ValueError("Open boundary background violates the concentration bounds")
            incoming = np.einsum("q,qi->i", weights*np.minimum(bn, 0.)*background, local_lam)
            outward = np.maximum(bn, 0.)
        adv = np.einsum("q,qi,qj->ij", weights*outward, local_lam, local_lam)
        outlet_rhs.extend(incoming)
        mass = (np.ones((3, 3))+np.eye(3))/4
        for i in range(3):
            row = 3*outlet_count+i
            outlet_rows.extend([row]*6)
            outlet_cols.extend(list(N+3*f+np.arange(3))+list(verts))
            outlet_data.extend(list(mass[i])+list(-adv[i]))
        outlet_count += 1
    index_dtype = np.int32 if size <= np.iinfo(np.int32).max else np.int64
    element_dofs = np.column_stack((cells, N + m["ids"])).astype(index_dtype, copy=False)
    objective_blocks = np.empty((T, 16, 16))
    g = np.zeros(size)
    source_cells = np.zeros(T)
    for t, cell in enumerate(cells):
        weights = w*6*m["volumes"][t]
        s = source_samples[t] if source_samples is not None else source.physical(source_lam@points[cell])
        source_cells[t] = (source_w*6*m["volumes"][t])@s
        qbasis = np.einsum("qv,vai->qia", lam, m["coeff"][t])
        cbasis = D[t, :, None, None]*m["gradients"][t][None, :, :]-lam[:, :, None]*beta[t, :, None, :]
        residual = np.concatenate([cbasis, qbasis], axis=1)
        H = np.einsum("q,qia,qja->ij", weights/D[t], residual, residual)
        H[4:, 4:] += np.outer(m["signs"][t], m["signs"][t])/m["volumes"][t]
        objective_blocks[t] = H
        g[N+m["ids"][t]] += m["signs"][t]*source_cells[t]/m["volumes"][t]
    rows = np.repeat(element_dofs, 16, axis=1).ravel()
    cols = np.tile(element_dofs, (1, 16)).ravel()
    H = sparse.coo_matrix((objective_blocks.ravel(), (rows, cols)), shape=(size, size)).tocsr()
    del objective_blocks, rows, cols
    B = sparse.coo_matrix((m["signs"].ravel(), (np.repeat(np.arange(T), 12), (N+m["ids"]).ravel())), shape=(T, size)).tocsr()
    outlet = sparse.coo_matrix((outlet_data, (outlet_rows, outlet_cols)), shape=(3*outlet_count, size)).tocsr()
    fixed_ids = np.array(sorted(fixed), dtype=int)
    return dict(V=V, points=points, cells=cells, N=N, H=H, g=g, B=B, source=source_cells,
        constraints=sparse.vstack([B, outlet], format="csr"),
        rhs=np.r_[source_cells, np.asarray(outlet_rhs)], outlet=outlet, outlet_rhs=np.asarray(outlet_rhs), geometry=m,
        fixed=fixed_ids, fixed_values=np.array([fixed[int(i)] for i in fixed_ids]),
        open_coefficients={f: coefficient_by_nodes[tuple(m["faces"][f])] for f, kind in face_types.items() if kind == "open"},
        face_types=face_types, boundary_summary=summaries, wind_samples=beta, diffusivity_samples=D, diffusivity_vertex_samples=D_vertices,
        degree=degree, source_degree=source_degree, open_degree=open_degree)


def audit_open_boundary(model, velocity, concentration, flux):
    """Reintegrate open upwind moments using a higher independent face rule."""
    degree = max(20, model["open_degree"]+8)
    _, lam, w = rule(degree, 2)
    geom, cells, points = model["geometry"], model["cells"], model["points"]
    mass = (np.ones((3, 3))+np.eye(3))/4
    error = throughput = 0.
    incoming = mixed = 0
    minimum = 0.
    for f, background in model["open_coefficients"].items():
        verts = geom["faces"][f]
        t = int(geom["owners"][f])
        k = int(np.flatnonzero(geom["face_ids"][t] == f)[0])
        local = [int(np.flatnonzero(cells[t] == v)[0]) for v in verts]
        bary = np.zeros((len(w), 4))
        bary[:, local] = lam
        p = (lam@points[verts])[None, ...]
        bn = velocity.sample(bary[:, 1:], np.array([t], dtype=np.int32), p)[0]@geom["normals"][t, k]
        values = background.sample(bary[:, 1:], np.array([t], dtype=np.int32), p)[0]
        expected_density = np.maximum(bn, 0.)*(lam@concentration[verts])+np.minimum(bn, 0.)*values
        expected = np.einsum("q,qi->i", w*2*geom["areas"][t,k]*expected_density, lam)
        actual = mass@flux[3*f:3*f+3]
        error += float(abs(actual-expected).sum())
        throughput += float(abs(actual).sum()+abs(expected).sum())
        incoming += int(bn.min() < 0.)
        mixed += int(bn.min() < 0. < bn.max())
        minimum = min(minimum, float(bn.min()))
    return dict(audit_degree=degree, sum_absolute_moment_error=error,
                relative_moment_error=error/max(throughput, 1e-30),
                incoming_faces=incoming, mixed_direction_faces=mixed,
                minimum_normal_velocity=minimum,
                passed=bool(error <= 1e-12 or error/max(throughput, 1e-30) <= 1e-3))
