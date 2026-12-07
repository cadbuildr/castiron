"""Per-node conversion functions: foundation DAG node -> IronStream binding calls.

Each handler has the signature ``handler(ctx, node) -> value`` where ``ctx`` is
the :class:`~castiron.compiler.Compiler` (it exposes the resolved-dependency
store and helpers) and ``value`` is whatever downstream nodes consume:

* parameter nodes           -> the raw scalar (``float`` / ``int`` / ``str`` / ``bool``)
* ``Point``                 -> a 2D sketch-local ``(x, y)`` tuple
* segments (Line, Arc)      -> a **polyline**: a list of 2D points start..end
* closed shapes             -> a closed loop: a list of 2D points
* ``Frame`` / ``Plane`` / ``Sketch`` -> a :class:`~castiron.placement.Placement`
* ``Axis``                  -> ``("axis", location3d, direction3d)``
* operations (Extrusion, Lathe, ...) -> an :class:`OpResult`
* ``Part`` / ``PartRoot``   -> a :class:`PartResult`

New node types are added by writing a handler and registering it in ``HANDLERS``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import ironstream as ist

from .loft import HelixPath, _cross, _norm, ax2_xdir, loft_solid, sweep_solid
from .placement import Placement


@dataclass
class OpResult:
    """A solid produced by one operation, plus whether it is subtractive.

    ``replaces`` marks a solid modifier (Fillet, Chamfer, Shell, Draft,
    FullRound): as in the OCCT kernel's PartRoot, its result *replaces* the
    part's running solid instead of being fused onto it (fusing a filleted box
    with the sharp box gives the sharp box back). A modifier with no ``solid``
    dep carries ``modify`` and is applied to the running solid."""

    solid: "ist.Solid"
    cut: bool = False
    replaces: bool = False
    modify: object = None


@dataclass
class PartResult:
    name: str
    solid: "ist.Solid"


# Sentinel returned by metadata-only nodes (e.g. Material) that produce no geometry.
METADATA = object()


class UnsupportedNodeError(NotImplementedError):
    pass


# --- helpers ---------------------------------------------------------------


def _vscale(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def _shapes(ctx, node, key="shape"):
    """Resolve a ``shape`` dep that may be a single ref or a list of refs."""
    ref = node.deps[key]
    if isinstance(ref, (list, tuple)):
        return [ctx.store[r] for r in ref]
    return [ctx.store[ref]]


def _loop_to_wire(placement: Placement, loop, z=0.0):
    pts = [ist.Pnt(*placement.to_world(x, y, z)) for (x, y) in loop]
    return ist.make_polygon(pts)


def _loop_from_segments(ctx, node):
    """Concatenate segment polylines into one loop (drop each shared endpoint)."""
    for key in ("primitives", "lines", "elements"):
        if key in node.deps:
            segs = ctx.get_list(node, key)
            break
    else:
        return []
    pts: list[tuple[float, float]] = []
    for seg in segs:
        pts.extend(seg[:-1] if len(seg) > 1 else seg)
    return pts


# --- parameters ------------------------------------------------------------


def _param(ctx, node):
    return node.params.get("value")


def _material(ctx, node):
    return METADATA


# --- sketch primitives (points / segments) --------------------------------


def _point(ctx, node):
    return (float(ctx.get(node, "x")), float(ctx.get(node, "y")))


def _line(ctx, node):
    return [ctx.get(node, "p1"), ctx.get(node, "p2")]


def _circumcenter(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy)


# OCCT (kernel-api: deflection 1, angular 0.2) meshes a full circle with ~64
# segments at every radius below ~800 mm, so arcs use the same angular step:
# segments in proportion to the sweep, not a fixed count.
ANGULAR_STEP = 2 * math.pi / 64


def arc_segments(sweep: float) -> int:
    return max(2, int(math.ceil(abs(sweep) / ANGULAR_STEP - 1e-9)))


def _arc(ctx, node, segments=None):
    """3-point arc (start ``p1``, through ``p2``, end ``p3``) -> polyline."""
    p1, p2, p3 = ctx.get(node, "p1"), ctx.get(node, "p2"), ctx.get(node, "p3")
    c = _circumcenter(p1, p2, p3)
    if c is None:
        return [p1, p3]
    r = math.hypot(p1[0] - c[0], p1[1] - c[1])
    ang = lambda p: math.atan2(p[1] - c[1], p[0] - c[0])
    ccw = lambda x: x % (2 * math.pi)
    a1 = ang(p1)
    d13, d12 = ccw(ang(p3) - a1), ccw(ang(p2) - a1)
    sweep = d13 if d12 <= d13 else d13 - 2 * math.pi  # pick the arc passing p2
    segments = segments or arc_segments(sweep)
    return [
        (c[0] + r * math.cos(a1 + sweep * i / segments),
         c[1] + r * math.sin(a1 + sweep * i / segments))
        for i in range(segments + 1)
    ]


# --- closed shapes (loops) -------------------------------------------------


def _polygon(ctx, node):
    return _loop_from_segments(ctx, node)


def _circle(ctx, node, segments=64):
    cx, cy = ctx.get(node, "center")
    r = float(ctx.get(node, "radius"))
    return [(cx + r * math.cos(2 * math.pi * i / segments),
             cy + r * math.sin(2 * math.pi * i / segments)) for i in range(segments)]


def _ellipse(ctx, node, segments=64):
    a = float(ctx.get(node, "a"))
    b = float(ctx.get(node, "b"))
    cx, cy = ctx.get(node, "center")
    return [(cx + a * math.cos(2 * math.pi * i / segments),
             cy + b * math.sin(2 * math.pi * i / segments)) for i in range(segments)]


# --- construction geometry -------------------------------------------------


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _compose(parent: Placement, local: Placement) -> Placement:
    return Placement(parent.to_world(*local.position),
                     _quat_mul(parent.quaternion, local.quaternion))


def _frame(ctx, node):
    pos = tuple(node.params.get("position", (0.0, 0.0, 0.0)))
    quat = tuple(node.params.get("quaternion", (1.0, 0.0, 0.0, 0.0)))
    local = Placement(pos, quat)
    parent = ctx.get_opt(node, "top_frame")
    return local if parent is None else _compose(parent, local)


def _plane(ctx, node):
    return ctx.get(node, "frame")


def _sketch(ctx, node):
    return ctx.get(node, "plane")


def _axis(ctx, node):
    placement: Placement = ctx.get(node, "sketch")
    line = ctx.get(node, "line")  # polyline [p1, p2]
    w1 = placement.to_world(*line[0], 0.0)
    w2 = placement.to_world(*line[-1], 0.0)
    direction = (w2[0] - w1[0], w2[1] - w1[1], w2[2] - w1[2])
    return ("axis", w1, direction)


# --- operations ------------------------------------------------------------


def _disjoint_regions(regions):
    """Resolve partially-overlapping (outer, holes) regions into disjoint ones.

    Uses shapely's 2D union when available; without it, regions pass through
    unchanged (correct for non-overlapping art, e.g. plain text).
    """
    if len(regions) <= 1:
        return regions
    try:
        from shapely import make_valid
        from shapely.geometry import MultiPolygon, Polygon
        from shapely.ops import unary_union
    except ImportError:
        return regions
    # SVG subpaths may self-intersect; repair each region before the union.
    merged = unary_union([make_valid(Polygon(o, holes)) for o, holes in regions])
    merged = merged.buffer(0)
    if merged.is_empty:
        return []
    polys = merged.geoms if isinstance(merged, MultiPolygon) else [merged]
    out = []
    for p in polys:
        outer = list(p.exterior.coords)[:-1]
        holes = [list(r.coords)[:-1] for r in p.interiors]
        out.append((outer, holes))
    return out


def _concat_solids(solids):
    """Combine disjoint solids into one multi-shell solid (no boolean)."""
    if len(solids) == 1:
        return solids[0]
    verts: list[float] = []
    tris: list[int] = []
    for s in solids:
        m = s.mesh()
        base = len(verts) // 3
        verts.extend(m.vertices_flat())
        tris.extend(i + base for i in m.triangles_flat())
    return ist.solid_from_mesh(verts, tris)


def _circle_of_loop(loop, rel_tol=1e-6):
    """If a 2D loop is a discretized circle, return (center, radius).

    Needs >= 24 vertices: a regular polygon (a 12-facet gem) is equidistant
    from its centre too, but must stay a polygon. Circles mesh at 64."""
    if len(loop) < 24:
        return None
    cx = sum(p[0] for p in loop) / len(loop)
    cy = sum(p[1] for p in loop) / len(loop)
    dists = [math.hypot(p[0] - cx, p[1] - cy) for p in loop]
    r = sum(dists) / len(dists)
    if r <= 0:
        return None
    if max(abs(d - r) for d in dists) > rel_tol * r:
        return None
    return (cx, cy), r


def _extrude_region(placement, outer, holes, start, end):
    ow = _loop_to_wire(placement, outer, z=start)
    if holes:
        face = ist.make_face_with_holes(ow, [_loop_to_wire(placement, h, z=start) for h in holes])
    else:
        face = ist.make_face(ow)
    vec = ist.Pnt(*_vscale(placement.normal(), end - start))
    solid = ist.make_prism(face, vec)
    # Circular loops sweep exact cylindrical walls: stamp provenance so STEP
    # export can emit a real CYLINDRICAL_SURFACE (bosses and drilled holes).
    stamp = getattr(solid, "add_cylinder_hint", None)  # ironstream >= 0.2
    if stamp is not None:
        normal = placement.normal()
        for loop in [outer, *holes]:
            circ = _circle_of_loop(loop)
            if circ:
                (cx, cy), r = circ
                world = placement.to_world(cx, cy, start)
                stamp(ist.Pnt(*world), ist.Pnt(*normal), r)
    return solid


def _sketch_rotation_trsf(placement):
    """The sketch frame's rotation as a Trsf about the origin (None if identity).
    Maps sketch-local axes to world, so rotating a +Z-built primitive by it
    aligns the primitive's axis with the sketch normal."""
    w, x, y, z = placement.quaternion
    norm = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    s = math.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-9:
        return None  # ~identity
    angle = 2.0 * math.acos(max(-1.0, min(1.0, w)))
    axis = ist.Ax1(ist.Pnt(0.0, 0.0, 0.0), ist.Pnt(x / s, y / s, z / s))
    return ist.Trsf.rotation(axis, angle)


def _analytic_cone(placement, ccx, ccy, r1, r2, start, h):
    """An exact cone/frustum via make_cone (which stamps a Cone hint, so STEP
    emits a real CONICAL_SURFACE), placed on the sketch: built along +Z from the
    origin (r1 at the base, r2 at height h), rotated into the sketch frame, then
    moved so its base sits at the circle centre."""
    solid = ist.make_cone(r1, r2, h, ist.MeshParams(64, 1))
    base_center = placement.to_world(ccx, ccy, start)
    trans = ist.Trsf.translation(ist.Pnt(*base_center))
    rot = _sketch_rotation_trsf(placement)
    T = rot.then(trans) if rot is not None else trans
    return ist.transform(solid, T)


def _tapered_extrude(placement, loop, start, end, taper):
    """A tapered (draft) extrusion: the profile scales linearly from 1 at the
    base to ``1 - taper`` at the top, about its own centroid — matching the
    reference kernel's linear extrusion profile (``endFactor = 1 - taper``). A
    circular profile therefore becomes a true cone/frustum (e.g. foundation's
    ``Cone`` compiles to a tapered circular extrusion)."""
    end_factor = 1.0 - taper
    # A circular profile drafts to an exact cone — use the analytic primitive
    # so both the geometry and the STEP face are exact.
    circ = _circle_of_loop(loop)
    if circ is not None and end_factor >= 0.0 and end > start:
        (ccx, ccy), r1 = circ
        return _analytic_cone(placement, ccx, ccy, r1, r1 * end_factor, start, end - start)
    # general profile: loft the base to a centroid-scaled top.
    cx = sum(p[0] for p in loop) / len(loop)
    cy = sum(p[1] for p in loop) / len(loop)
    base = [placement.to_world(x, y, start) for (x, y) in loop]
    top = [
        placement.to_world(cx + (x - cx) * end_factor, cy + (y - cy) * end_factor, end)
        for (x, y) in loop
    ]
    return loft_solid([base, top])


def _extrusion(ctx, node):
    shapes = _shapes(ctx, node, "shape")
    placement: Placement = ctx.get(node, "sketch")
    start = float(ctx.get(node, "start"))
    end = float(ctx.get(node, "end"))
    cut = bool(ctx.get(node, "cut"))
    taper = float(ctx.get_opt(node, "taper", 0.0) or 0.0)

    if len(shapes) == 1 and isinstance(shapes[0], Loops):
        # multi-loop region (e.g. SVG art or text): islands + holes. Regions
        # are made disjoint in 2D first (partially-overlapping subpaths would
        # otherwise feed overlapping coplanar prisms to the boolean engine),
        # so the extruded solids can simply be concatenated.
        regions = _disjoint_regions(classify_loops(shapes[0].loops))
        solids = [
            _extrude_region(placement, outer, holes, start, end)
            for outer, holes in regions
        ]
        solids = [s for s in solids if abs(s.volume()) > 1e-6]
        if not solids:
            raise UnsupportedNodeError("extrusion region had no usable loops")
        return OpResult(_concat_solids(solids), cut)

    # A list of profiles extrudes each profile on its own and unions the
    # prisms, like the reference kernel (one solid per shape). It is NOT
    # "first loop = outer, the rest = holes": a plate cut with four circles in
    # one Extrusion must remove four cylinders, not one.
    loops = [l for l in shapes if not isinstance(l, Loops) and len(l) >= 3]
    loops = [l for l in loops if _polyline_area(l) > 1e-9]
    if not loops:
        raise UnsupportedNodeError("extrusion had no usable profile")
    if taper:
        # each profile drafts about its own centroid (a cone for a circle)
        solids = [_tapered_extrude(placement, l, start, end, taper) for l in loops]
        return OpResult(_union_solids(solids), cut)
    if len(loops) == 1:
        return OpResult(_extrude_region(placement, loops[0], [], start, end), cut)
    if _pairwise_separate(loops):
        # disjoint profiles (the common case: a hole pattern): no boolean
        solids = [_extrude_region(placement, l, [], start, end) for l in loops]
        return OpResult(_concat_solids(solids), cut)
    if _has_shapely():
        # touching / overlapping / nested profiles: union them in 2D first
        regions = _disjoint_regions([(l, []) for l in loops])
        solids = [_extrude_region(placement, o, h, start, end) for o, h in regions]
        solids = [s for s in solids if abs(s.volume()) > 1e-6]
        return OpResult(_concat_solids(solids), cut)
    solids = [_extrude_region(placement, l, [], start, end) for l in loops]
    return OpResult(_union_solids(solids), cut)


def _has_shapely():
    try:
        import shapely  # noqa: F401
    except ImportError:
        return False
    return True


def _loop_bbox(loop):
    xs = [p[0] for p in loop]
    ys = [p[1] for p in loop]
    return min(xs), min(ys), max(xs), max(ys)


def _pairwise_separate(loops, eps=1e-9):
    """True when no two loops' 2D bounding boxes touch or overlap, so their
    prisms are disjoint and can be concatenated without a boolean."""
    boxes = [_loop_bbox(l) for l in loops]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            if a[0] <= b[2] + eps and b[0] <= a[2] + eps and a[1] <= b[3] + eps and b[1] <= a[3] + eps:
                return False
    return True


def _union_solids(solids):
    """3D union of prisms that may overlap (fallback without shapely)."""
    if len(solids) == 1:
        return solids[0]
    if _pairwise_disjoint_solids(solids):
        return _concat_solids(solids)
    return ist.fuse_all(solids)


def _pairwise_disjoint_solids(solids, eps=1e-9):
    boxes = [_bbox(s) for s in solids]
    for i, (alo, ahi) in enumerate(boxes):
        for blo, bhi in boxes[i + 1:]:
            if all(alo[k] <= bhi[k] + eps and blo[k] <= ahi[k] + eps for k in range(3)):
                return False
    return True


def _bbox(solid):
    """Axis-aligned bounds ((minx,miny,minz),(maxx,maxy,maxz)) from a solid mesh."""
    v = solid.mesh().vertices_flat()
    xs, ys, zs = v[0::3], v[1::3], v[2::3]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def _clip_profile_to_axis(pts3d, loc, perp):
    """Clip a revolution profile to one side of its axis.

    A profile that straddles the axis (e.g. an ellipse centred on it) would be
    double-covered by a 360° revolution and cancel to ~zero volume. We keep the
    dominant half-plane (normal ``perp``, through ``loc``) via Sutherland-
    Hodgman; edges crossing the axis get an intersection point (radius 0 on the
    axis). A profile already on one side is returned essentially unchanged.
    """
    def sd(p):
        return sum((p[k] - loc[k]) * perp[k] for k in range(3))

    ds = [sd(p) for p in pts3d]
    pos = sum(d for d in ds if d > 0)
    neg = sum(-d for d in ds if d < 0)
    if min(pos, neg) < 1e-9:
        return pts3d  # already one-sided
    keep_pos = pos >= neg
    inside = (lambda d: d >= -1e-9) if keep_pos else (lambda d: d <= 1e-9)
    n = len(pts3d)
    out = []
    for i in range(n):
        a, da = pts3d[i], ds[i]
        b, db = pts3d[(i + 1) % n], ds[(i + 1) % n]
        if inside(da):
            out.append(a)
        if (da > 0) != (db > 0) and abs(da - db) > 1e-12:
            t = da / (da - db)
            out.append(tuple(a[k] + (b[k] - a[k]) * t for k in range(3)))
    return out


def _lathe(ctx, node, segments=64):
    placement: Placement = ctx.get(node, "sketch")
    loop = _shapes(ctx, node, "shape")[0]
    _, loc, direction = ctx.get(node, "axis")
    cut = bool(ctx.get(node, "cut"))
    pts3d = [placement.to_world(x, y, 0.0) for (x, y) in loop]
    # in-plane direction perpendicular to the axis (the "radius" direction)
    perp = _norm(_cross(_norm(direction), placement.normal()))
    pts3d = _clip_profile_to_axis(pts3d, loc, perp)
    wire = ist.make_polygon([ist.Pnt(*p) for p in pts3d])
    axis = ist.Ax1(ist.Pnt(*loc), ist.Pnt(*direction))
    solid = ist.make_revol(wire, axis, 2 * math.pi, ist.MeshParams(segments, segments))
    return OpResult(solid, cut)


def _sphere(ctx, node, segments=48):
    cx, cy = ctx.get(node, "center")
    r = float(ctx.get(node, "radius"))
    placement: Placement = ctx.get(node, "sketch")
    cut = bool(ctx.get(node, "cut"))
    solid = ist.make_sphere(r, ist.MeshParams(segments, segments))
    world_center = placement.to_world(cx, cy, 0.0)
    solid = ist.transform(solid, ist.Trsf.translation(ist.Pnt(*world_center)))
    return OpResult(solid, cut)


# --- transform operations (wrap another operation's solid) -----------------


def _child_op(ctx, node):
    for key in ("shape", "operation", "solid", "body", "surface"):
        v = ctx.get_opt(node, key)
        if isinstance(v, OpResult):
            return v
    return None


def _mirror(ctx, node):
    child = _child_op(ctx, node)
    if child is None:
        return METADATA
    # reflect across the YZ plane (x -> -x), matching the Rust reference
    return OpResult(ist.transform(child.solid, ist.Trsf.scale_xyz(-1.0, 1.0, 1.0)), child.cut)


def _scale(ctx, node):
    child = _child_op(ctx, node)
    if child is None:
        return METADATA
    f = float(ctx.get(node, "factor"))
    return OpResult(ist.transform(child.solid, ist.Trsf.scale_uniform(f)), child.cut)


def _shell(ctx, node):
    child = _child_op(ctx, node)
    t = float(ctx.get(node, "thickness"))
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(child.solid)
    dx, dy, dz = (mxx - mnx) - 2 * t, (mxy - mny) - 2 * t, (mxz - mnz) - t
    if min(dx, dy, dz) <= 0:
        return child  # too thin to hollow
    inner = ist.make_box(ist.Pnt(mnx + t, mny + t, mnz + t), dx, dy, dz)  # open top
    return OpResult(ist.cut(child.solid, inner), child.cut, replaces=True)


def _stitch(ctx, node):
    solids = [o.solid for o in ctx.get_list(node, "surfaces") if isinstance(o, OpResult)]
    if not solids:
        return METADATA
    return OpResult(ist.fuse_all(solids), False)


# --- sheet metal -----------------------------------------------------------


@dataclass
class SmBody(OpResult):
    thickness: float = 2.0
    placement: "Placement | None" = None


def _sm_base_flange(ctx, node):
    loop = _shapes(ctx, node, "profile")[0]
    placement: Placement = ctx.get(node, "sketch")
    t = float(ctx.get(node, "thickness"))
    direction = ctx.get_opt(node, "direction") or node.params.get("direction") or "positive"
    z0 = {"negative": -t, "both": -t / 2.0}.get(direction, 0.0)
    face = ist.make_face(_loop_to_wire(placement, loop, z0))
    solid = ist.make_prism(face, ist.Pnt(*_vscale(placement.normal(), t)))
    return SmBody(solid, False, t, placement)


def _sm_edge_flange(ctx, node):
    body = ctx.get(node, "body")
    t = getattr(body, "thickness", 2.0)
    length = float(ctx.get_opt(node, "length", 10.0) or 10.0)
    angle = math.radians(float(ctx.get_opt(node, "bend_angle", 90.0) or 90.0))
    (mnx, mny, mnz), (mxx, mxy, mxz) = _bbox(body.solid)
    dx, dy = mxx - mnx, mxy - mny
    fz = length * math.sin(angle) or length
    if dy >= dx:
        flange = ist.make_box(ist.Pnt(mxx - t, mny, mxz), t, dy, fz)
    else:
        flange = ist.make_box(ist.Pnt(mnx, mxy - t, mxz), dx, t, fz)
    return SmBody(ist.fuse(body.solid, flange), False, t, getattr(body, "placement", None))


def _sm_to_solid(ctx, node):
    body = ctx.get(node, "body")
    return OpResult(body.solid, getattr(body, "cut", False))


def _sm_passthrough(ctx, node):
    """Bends/tabs/hems/unfold not modelled by the reference kernel: forward the
    upstream body unchanged (approximate geometry, matching ironstream-dag)."""
    body = ctx.get_opt(node, "body") or ctx.get_opt(node, "surface")
    return body if body is not None else METADATA


# --- not modelled by the reference kernel: pass the solid through ----------


def _passthrough_solid(ctx, node):
    child = _child_op(ctx, node)
    return child if child is not None else METADATA


# --- 3D points / curves ----------------------------------------------------


def _point3d(ctx, node):
    return (float(ctx.get(node, "x")), float(ctx.get(node, "y")), float(ctx.get(node, "z")))


def _spline(ctx, node):
    # Linear approximation through the control points (2D sketch loop or 3D).
    return list(ctx.get_list(node, "points"))


def _area_signed(loop):
    a = 0.0
    for i in range(len(loop)):
        x1, y1 = loop[i]
        x2, y2 = loop[(i + 1) % len(loop)]
        a += x1 * y2 - x2 * y1
    return a / 2.0


def _polyline_area(loop):
    return abs(_area_signed(loop))


def _contains(loop, pt):
    """Even-odd point-in-polygon (ray cast toward +x)."""
    x, y = pt
    inside = False
    n = len(loop)
    for i in range(n):
        x1, y1 = loop[i]
        x2, y2 = loop[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if xi > x:
                inside = not inside
    return inside


@dataclass
class Loops:
    """Several closed 2D loops making one region (islands + holes)."""

    loops: list


def classify_loops(loops):
    """Group loops into (outer, [holes]) pairs by even-odd containment depth."""
    loops = [l for l in loops if len(l) >= 3 and _polyline_area(l) > 1e-9]
    order = sorted(range(len(loops)), key=lambda i: -_polyline_area(loops[i]))
    depth = {}
    for i in order:
        depth[i] = sum(
            1 for j in order
            if j != i
            and _polyline_area(loops[j]) > _polyline_area(loops[i])
            and _contains(loops[j], loops[i][0])
        )
    regions = []
    for o in order:
        if depth[o] % 2 != 0:
            continue
        holes = [
            loops[h] for h in order
            if depth[h] == depth[o] + 1 and _contains(loops[o], loops[h][0])
        ]
        regions.append((loops[o], holes))
    return regions


def _dedupe(loop, tol=1e-9):
    out = []
    for p in loop:
        if not out or (p[0] - out[-1][0]) ** 2 + (p[1] - out[-1][1]) ** 2 > tol:
            out.append(p)
    if len(out) > 1 and (out[0][0] - out[-1][0]) ** 2 + (out[0][1] - out[-1][1]) ** 2 <= tol:
        out.pop()
    return out


def _svg_path_loops(svg):
    """Sample every closed subpath of every <path d=...> in the SVG."""
    import re

    from svg.path import Move, parse_path

    loops = []
    for d in re.findall(r"""d=["']([^"']+)["']""", svg):
        # split the path into subpaths at Move commands
        subpaths, current = [], []
        for seg in parse_path(d):
            if isinstance(seg, Move):
                if current:
                    subpaths.append(current)
                current = []
            else:
                current.append(seg)
        if current:
            subpaths.append(current)
        for segs in subpaths:
            total = sum(s.length() for s in segs)
            if total <= 0:
                continue
            n = max(24, min(240, int(total)))
            pts = []
            for s in segs:
                k = max(2, int(n * s.length() / total))
                pts.extend(
                    (s.point(t / k).real, s.point(t / k).imag) for t in range(k)
                )
            loop = _dedupe(pts)
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _svg_text_loops(svg):
    """Render every <text> element to glyph-outline loops (matplotlib fonts)."""
    import re

    texts = re.findall(r"<text([^>]*)>([^<]*)</text>", svg)
    if not texts:
        return []

    try:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
    except ImportError as e:  # pragma: no cover
        raise UnsupportedNodeError(
            "SVGShape contains <text>: glyph outlines need matplotlib "
            "(install castiron[svg])"
        ) from e

    loops = []
    for attrs, content in texts:
        content = content.strip()
        if not content:
            continue
        def attr(name, default):
            m = re.search(rf"""{name}=["']([^"']+)["']""", attrs)
            return m.group(1) if m else default
        x0 = float(attr("x", "0"))
        y0 = float(attr("y", "0"))
        size = float(attr("font-size", "16"))
        family = attr("font-family", "sans-serif")
        try:
            prop = FontProperties(family=family)
        except Exception:
            prop = FontProperties()
        tp = TextPath((0, 0), content, size=size, prop=prop)
        for poly in tp.to_polygons():
            # TextPath is y-up; SVG is y-down with (x0, y0) the baseline.
            loop = _dedupe([(x0 + px, y0 - py) for px, py in poly])
            if len(loop) >= 3:
                loops.append(loop)
    return loops


def _svg_shape(ctx, node):
    """Flatten an inline SVG (paths + text) into placed 2D loops.

    Beziers/arcs are sampled via ``svg.path``; ``<text>`` is rendered to glyph
    outlines. SVG's y-axis points down, so loops are flipped, then scale,
    rotation and shift are applied in sketch-local space. Returns a
    :class:`Loops` (islands and holes are classified downstream).
    """
    svg = ctx.get(node, "svg")
    scale = float(ctx.get_opt(node, "scale", 1.0) or 1.0)
    angle = float(ctx.get_opt(node, "angle", 0.0) or 0.0)
    xshift = float(ctx.get_opt(node, "xshift", 0.0) or 0.0)
    yshift = float(ctx.get_opt(node, "yshift", 0.0) or 0.0)

    loops = _svg_path_loops(svg) + _svg_text_loops(svg)
    if not loops:
        raise UnsupportedNodeError("SVGShape had no usable path or text data")

    # Match the reference kernel semantics (kernel-replicad SVGShape):
    # scale (+ SVG y-flip), center on the bounding box, rotate, then shift.
    scaled = [[(x * scale, -y * scale) for x, y in loop] for loop in loops]
    xs = [x for loop in scaled for x, _ in loop]
    ys = [y for loop in scaled for _, y in loop]
    cx, cy = (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0

    ca, sa = math.cos(angle), math.sin(angle)
    placed = []
    for loop in scaled:
        out = []
        for x, y in loop:
            sx, sy = x - cx, y - cy
            out.append((sx * ca - sy * sa + xshift, sx * sa + sy * ca + yshift))
        placed.append(out)
    return Loops(placed)


# --- loft / sweep (mesh skinning via ironstream.solid_from_mesh) -----------


def _loft(ctx, node):
    shapes_key = "shapes" if "shapes" in node.deps else "profiles"
    sketch_key = "sketchs" if "sketchs" in node.deps else "sketches"
    profiles = ctx.get_list(node, shapes_key)
    placements = ctx.get_list(node, sketch_key)
    sections = []
    for i, loop in enumerate(profiles):
        pl = placements[i] if i < len(placements) else Placement()
        sections.append([pl.to_world(x, y, 0.0) for (x, y) in loop])
    cut = bool(ctx.get_opt(node, "cut", False) or False)
    return OpResult(loft_solid(sections), cut)


def _sweep(ctx, node):
    profile = _shapes(ctx, node, "profile")[0]  # 2D sketch-local loop
    path = ctx.get(node, "path")  # Spline3D / Helix3D -> list of 3D points
    placement = ctx.get_opt(node, "sketch", None)
    if not isinstance(placement, Placement):
        placement = None
    twist = math.radians(float(ctx.get_opt(node, "twist", 0.0) or 0.0))
    cut = bool(ctx.get_opt(node, "cut", False) or False)
    part = ctx.part_frame_of(node) if hasattr(ctx, "part_frame_of") else None
    if isinstance(part, Placement) and (part.position != (0.0, 0.0, 0.0) or part.quaternion != (1.0, 0.0, 0.0, 0.0)):
        path = _place_path(path, part)
    return OpResult(sweep_solid(profile, path, placement, twist), cut)


def _place_path(path, part: Placement):
    """Map a part-local 3D path (Point3D-built) into world space."""
    from .placement import quat_rotate

    pts = [part.to_world(*p) for p in path]
    if isinstance(path, HelixPath):
        return HelixPath(
            pts, part.to_world(*path.center), _norm(quat_rotate(part.quaternion, path.axis)),
            path.radius, path.pitch, path.height, path.sign, path.turns,
        )
    return pts


def _helix3d(ctx, node, seg_per_turn=36, max_points=6000):
    """A helix on gp_Ax3(center, dir), as OCCT/replicad's makeHelix builds it:
    angle 0 on gp_Ax2's automatic X direction, counter-clockwise about ``dir``
    (clockwise when left-handed), rising ``pitch`` per turn."""
    center = tuple(ctx.get(node, "center"))
    axis = _norm(ctx.get(node, "dir"))
    height = float(ctx.get(node, "height"))
    pitch = float(ctx.get(node, "pitch"))
    radius = float(ctx.get(node, "radius"))
    sign = -1.0 if bool(ctx.get_opt(node, "lefthand", False)) else 1.0
    e1 = ax2_xdir(axis)
    e2 = _cross(axis, e1)
    turns = height / pitch if pitch else 0.0
    npts = max(2, min(max_points, int(math.ceil(turns * seg_per_turn))))
    pts = []
    for i in range(npts + 1):
        f = i / npts
        a = sign * 2 * math.pi * turns * f
        z = height * f
        pts.append(tuple(
            center[k] + radius * (math.cos(a) * e1[k] + math.sin(a) * e2[k]) + z * axis[k]
            for k in range(3)
        ))
    return HelixPath(pts, center, axis, radius, pitch, height, sign, turns)



# --- body transforms / patterns / booleans ----------------------------------
# foundation expands these before the DAG normally reaches a kernel (the OCCT
# kernel-api has no handler for them), but a DAG that keeps them compiles here
# with the semantics of foundation's own expansion (interference.py).


def _vec3(ctx, node, key, default):
    v = ctx.get_opt(node, key, None)
    return tuple(float(c) for c in v) if v is not None else default


def _rot_trsf(origin, axis, angle_rad):
    ax = _norm(axis)
    return ist.Trsf.rotation(ist.Ax1(ist.Pnt(*origin), ist.Pnt(*ax)), angle_rad)


def _union_all(solids):
    return solids[0] if len(solids) == 1 else ist.fuse_all(solids)


def _linear_pattern(ctx, node):
    seed: OpResult = ctx.get(node, "shape")
    d = _norm(_vec3(ctx, node, "direction", (1.0, 0.0, 0.0)))
    if d == (0.0, 0.0, 0.0):
        raise UnsupportedNodeError("LinearPattern with a zero direction")
    step = float(ctx.get(node, "spacing"))
    count = max(int(ctx.get(node, "count")), 1)
    copies = [
        ist.transform(seed.solid, ist.Trsf.translation(ist.Pnt(*_vscale(d, step * i))))
        for i in range(count)
    ]
    return OpResult(_union_all(copies), seed.cut)


def _polar_pattern(ctx, node):
    seed: OpResult = ctx.get(node, "shape")
    count = max(int(ctx.get(node, "count")), 1)
    angle = float(ctx.get_opt(node, "angle", 360.0) or 360.0)
    full = abs(angle - 360.0) < 1e-9
    step = angle / count if full else angle / max(count - 1, 1)
    origin = _vec3(ctx, node, "axis_origin", (0.0, 0.0, 0.0))
    axis = _vec3(ctx, node, "axis_direction", (0.0, 0.0, 1.0))
    copies = [
        ist.transform(seed.solid, _rot_trsf(origin, axis, math.radians(step * i)))
        for i in range(count)
    ]
    return OpResult(_union_all(copies), seed.cut)


def _move_body(ctx, node):
    seed: OpResult = ctx.get(node, "shape")
    rot = _rot_trsf(
        _vec3(ctx, node, "rotation_origin", (0.0, 0.0, 0.0)),
        _vec3(ctx, node, "rotation_axis", (0.0, 0.0, 1.0)),
        math.radians(float(ctx.get_opt(node, "rotation_angle", 0.0) or 0.0)),
    )
    t = ist.Trsf.translation(ist.Pnt(*_vec3(ctx, node, "translation", (0.0, 0.0, 0.0))))
    return OpResult(ist.transform(seed.solid, rot.then(t)), seed.cut)


def _boolean_operation(ctx, node):
    target: OpResult = ctx.get(node, "target")
    tools = [t.solid for t in ctx.get_list(node, "tools") if isinstance(t, OpResult)]
    kind = str(ctx.get_opt(node, "op", "SUBTRACT") or "SUBTRACT").upper().split(".")[-1]
    if not tools:
        return OpResult(target.solid, target.cut)
    tool = _union_all(tools)
    if kind == "UNION":
        out = ist.fuse(target.solid, tool)
    elif kind == "INTERSECT":
        out = ist.common(target.solid, tool)
    else:
        out = ist.cut(target.solid, tool)
    return OpResult(out, target.cut)


# --- open surfaces ------------------------------------------------------------
# Surface bodies are open triangle meshes (no volume); they render, and Thicken
# / Stitch consume them.


def _open_mesh(tris):
    verts, idx = [], []
    for t in tris:
        for p in t:
            idx.append(len(verts) // 3)
            verts.extend(p)
    return ist.solid_from_mesh(verts, idx)


def _surface_strip(a, b):
    """Triangles of the ruled strip between two point rows of equal length."""
    out = []
    for i in range(len(a) - 1):
        out.append((a[i], a[i + 1], b[i + 1]))
        out.append((a[i], b[i + 1], b[i]))
    return out


def _section_pts(ctx, node, key):
    shape = ctx.get(node, key)
    if isinstance(shape, Loops):
        shape = shape.loops[0]
    return list(shape)


def _planar_surface(ctx, node):
    loop = _section_pts(ctx, node, "shape")
    pl = ctx.get_opt(node, "sketch", None) or Placement()
    face = ist.make_face(_loop_to_wire(pl, loop))
    n = pl.normal()
    m = ist.make_prism(face, ist.Pnt(*n)).mesh()
    # keep the base cap only (the triangles lying in the sketch plane), wound
    # about +normal: an open, single-sided planar patch
    v = m.vertices_flat()
    t = m.triangles_flat()
    o = pl.to_world(0.0, 0.0, 0.0)
    on_plane = lambda p: abs(sum((p[i] - o[i]) * n[i] for i in range(3))) < 1e-6
    tris = []
    for k in range(0, len(t), 3):
        a, b, c = (tuple(v[3 * t[k + j]: 3 * t[k + j] + 3]) for j in range(3))
        if on_plane(a) and on_plane(b) and on_plane(c):
            tris.append((a, c, b))  # base cap faces -normal; flip it
    return OpResult(_open_mesh(tris), False)


def _extruded_surface(ctx, node):
    loop = _section_pts(ctx, node, "shape")
    pl = ctx.get_opt(node, "sketch", None) or Placement()
    dist = float(ctx.get(node, "distance"))
    closed = list(loop) + [loop[0]]
    a = [pl.to_world(x, y, 0.0) for (x, y) in closed]
    b = [pl.to_world(x, y, dist) for (x, y) in closed]
    return OpResult(_open_mesh(_surface_strip(a, b)), False)


def _revolved_surface(ctx, node, segments=64):
    loop = _section_pts(ctx, node, "shape")
    pl = ctx.get_opt(node, "sketch", None) or Placement()
    _, loc, d = ctx.get(node, "axis")
    ang = math.radians(float(ctx.get_opt(node, "angle", 360.0) or 360.0))
    from .loft import _rotate, _sub, _add
    ax = _norm(d)
    row0 = [pl.to_world(x, y, 0.0) for (x, y) in list(loop) + [loop[0]]]
    n = max(2, int(math.ceil(segments * abs(ang) / (2 * math.pi))))
    rows = [[_add(loc, _rotate(_sub(p, loc), ax, ang * k / n)) for p in row0] for k in range(n + 1)]
    tris = []
    for k in range(n):
        tris += _surface_strip(rows[k], rows[k + 1])
    return OpResult(_open_mesh(tris), False)


def _ruled_surface(ctx, node):
    from .loft import upsample_closed
    s0 = _section_pts(ctx, node, "start")
    s1 = _section_pts(ctx, node, "end")
    p0 = ctx.get_opt(node, "start_sketch", None) or Placement()
    p1 = ctx.get_opt(node, "end_sketch", None) or Placement()
    a = [p0.to_world(x, y, 0.0) for (x, y) in s0]
    b = [p1.to_world(x, y, 0.0) for (x, y) in s1]
    n = max(len(a), len(b))
    a, b = upsample_closed(a, n), upsample_closed(b, n)
    return OpResult(_open_mesh(_surface_strip(a + [a[0]], b + [b[0]])), False)




# --- edge finders + blends ---------------------------------------------------
# Finder nodes compile to plain rule dicts that castiron.blend.select reads.


def _rule(kind, **kw):
    return {"kind": kind, **kw}


def _edge_finder(ctx, node):
    return ctx.get(node, "rule")


def _num(ctx, node, k, d=0.0):
    v = ctx.get_opt(node, k, d)
    return float(v) if v is not None else d


RULE_HANDLERS = {
    "ParallelToAxisRule": lambda c, n: _rule("parallelToAxis", axis=str(c.get(n, "axis"))),
    "InDirectionFinderRule": lambda c, n: _rule("inDirection", direction=tuple(c.get(n, "direction"))),
    "AtAngleFinderRule": lambda c, n: _rule("atAngle", angle=_num(c, n, "angle"), direction=tuple(c.get(n, "direction"))),
    "IsCircleRule": lambda c, n: _rule("isCircle"),
    "OfTypeRule": lambda c, n: _rule("ofType", type_name=str(c.get(n, "type_name"))),
    "InPlaneFinderRule": lambda c, n: _rule(
        "inPlane", origin=c.get(n, "plane").to_world(0.0, 0.0, 0.0), normal=c.get(n, "plane").normal(),
        distance=_num(c, n, "distance")),
    "ContainsPointFinderRule": lambda c, n: _rule("containsPoint", point=tuple(c.get(n, "point"))),
    "AtDistanceFinderRule": lambda c, n: _rule("atDistance", distance=_num(c, n, "distance"), point=tuple(c.get(n, "point"))),
    "InBoxFinderRule": lambda c, n: _rule("inBox", corner1=tuple(c.get(n, "corner1")), corner2=tuple(c.get(n, "corner2"))),
    "LengthRangeRule": lambda c, n: _rule("lengthRange", min=_num(c, n, "min"), max=_num(c, n, "max")),
    "RadiusRangeRule": lambda c, n: _rule("radiusRange", min=_num(c, n, "min"), max=_num(c, n, "max")),
    "AndFinderRule": lambda c, n: _rule("and", rules=c.get_list(n, "rules")),
    "EitherFinderRule": lambda c, n: _rule("either", rules=c.get_list(n, "rules")),
    "OnFaceRule": lambda c, n: _rule("onFace"),
    "SortByRule": lambda c, n: _rule(
        "sortBy", rule=c.get(n, "rule"), by=str(c.get(n, "by")),
        take=str(c.get_opt(n, "take", "FIRST") or "FIRST"), n=int(c.get_opt(n, "n", 1) or 1)),
}


def _blend_handler(mode):
    def handler(ctx, node):
        from .blend import blend, find_edges, select

        size = float(ctx.get(node, "radius"))
        size2 = None
        if mode == "chamfer":
            d2 = ctx.get_opt(node, "distance2", None)
            ang = ctx.get_opt(node, "angle_deg", None)
            if d2 is not None:
                size2 = float(d2)
            elif ang is not None:
                size2 = size * math.tan(math.radians(float(ang)))
        rule = ctx.get_opt(node, "edge_finder", None)

        def apply(solid):
            edges = select(find_edges(solid), rule if isinstance(rule, dict) else None)
            return blend(solid, edges, size, mode, size2).solid

        base = ctx.get_opt(node, "solid", None)
        if isinstance(base, OpResult):
            return OpResult(apply(base.solid), base.cut, replaces=True)
        return OpResult(None, False, replaces=True, modify=apply)

    return handler

# --- composite nodes (foundation @expand pattern) ---------------------------
# Many foundation convenience types carry a `result` dep pointing at the
# primitive node they expand to (Box -> Extrusion, Torus -> Lathe,
# RegularPolygon -> Polygon, ...). Their handler is pure delegation.


def _result(ctx, node):
    return ctx.get(node, "result")


# All classes in cadbuildr.foundation.gen.models whose value is their `result`.
_RESULT_NODES = [
    "ArcFromTwoPointsAndRadius", "Box", "CenterArc", "ClearanceHole", "Cone", "ConvexHull",
    "CounterBoreHole", "CounterSinkHole", "Cylinder", "EllipticalCenterArc",
    "FilletPolyline", "Helix2D", "JernArc", "Polyline", "RadiusArc",
    "RectangleFrom2Points", "RectangleFromCenterAndSides", "RectangleRounded",
    "RegularPolygon", "Rib", "SagittaArc", "SlotCenterPoint", "SlotCenterToCenter",
    "SlotOverall", "SquareFromCenterAndSide", "TangentArc", "TappedHole",
    "Thread", "ThreePointArc", "Torus", "Trapezoid", "Triangle",
]


# --- remaining curve / shape / op nodes -------------------------------------


def _bezier(ctx, node, samples=32):
    """De Casteljau sampling of a Bezier through its control points."""
    pts = ctx.get_list(node, "points")
    out = []
    for i in range(samples + 1):
        t = i / samples
        work = list(pts)
        while len(work) > 1:
            work = [
                tuple(a[k] + (b[k] - a[k]) * t for k in range(len(a)))
                for a, b in zip(work, work[1:])
            ]
        out.append(work[0])
    return out


def _bspline(ctx, node, samples=64):
    """Clamped uniform B-spline sampled with de Boor's algorithm."""
    pts = ctx.get_list(node, "points")
    degree = int(ctx.get_opt(node, "degree", 3) or 3)
    n = len(pts)
    p = min(degree, n - 1)
    if p < 1:
        return list(pts)
    # clamped uniform knot vector
    m = n + p + 1
    knots = [0.0] * (p + 1) + [i / (n - p) for i in range(1, n - p)] + [1.0] * (p + 1)
    assert len(knots) == m

    def de_boor(t):
        # find span k with knots[k] <= t < knots[k+1]
        k = max(p, min(n - 1, next(i for i in range(len(knots) - 1) if t < knots[i + 1] or i == n - 1)))
        d = [pts[j] for j in range(k - p, k + 1)]
        for r in range(1, p + 1):
            for j in range(p, r - 1, -1):
                i = k - p + j
                den = knots[i + p - r + 1] - knots[i]
                alpha = 0.0 if den == 0 else (t - knots[i]) / den
                d[j] = tuple(
                    (1 - alpha) * d[j - 1][c] + alpha * d[j][c] for c in range(len(d[j]))
                )
        return d[p]

    return [de_boor(min(i / samples, 1.0 - 1e-12)) for i in range(samples + 1)]


def _ellipse_arc(ctx, node, samples=32):
    cx, cy = ctx.get(node, "center")
    a = float(ctx.get(node, "a"))
    b = float(ctx.get(node, "b"))
    t0 = float(ctx.get(node, "start_angle"))
    t1 = float(ctx.get(node, "end_angle"))
    return [(cx + a * math.cos(t0 + (t1 - t0) * i / samples),
             cy + b * math.sin(t0 + (t1 - t0) * i / samples)) for i in range(samples + 1)]


def _offset2d(ctx, node, samples_per_arc=8):
    """2D offset of a closed shape (shapely buffer)."""
    loop = _shapes(ctx, node, "shape")[0]
    dist = float(ctx.get(node, "distance"))
    try:
        from shapely.geometry import Polygon as SPoly
    except ImportError as e:
        raise UnsupportedNodeError("Offset2D needs shapely (castiron[svg])") from e
    buffered = SPoly(loop).buffer(dist)
    if buffered.is_empty:
        raise UnsupportedNodeError("Offset2D collapsed the shape to nothing")
    return list(buffered.exterior.coords)[:-1]


def _trace(ctx, node):
    """A constant-width path: buffer the polyline by width/2."""
    pts = ctx.get_list(node, "path_points")
    width = float(ctx.get(node, "width"))
    try:
        from shapely.geometry import LineString
    except ImportError as e:
        raise UnsupportedNodeError("Trace needs shapely (castiron[svg])") from e
    buf = LineString([p[:2] for p in pts]).buffer(width / 2.0)
    return list(buf.exterior.coords)[:-1]


def _text(ctx, node):
    """3D text: render glyph outlines (matplotlib) as a multi-loop region."""
    text = str(ctx.get(node, "text"))
    size = float(ctx.get_opt(node, "size", 16.0) or 16.0)
    xshift = float(ctx.get_opt(node, "xshift", 0.0) or 0.0)
    yshift = float(ctx.get_opt(node, "yshift", 0.0) or 0.0)
    try:
        from matplotlib.textpath import TextPath
    except ImportError as e:
        raise UnsupportedNodeError("Text needs matplotlib (castiron[svg])") from e
    tp = TextPath((0, 0), text, size=size)
    loops = []
    for poly in tp.to_polygons():
        loop = _dedupe([(xshift + px, yshift + py) for px, py in poly])
        if len(loop) >= 3:
            loops.append(loop)
    if not loops:
        raise UnsupportedNodeError("Text produced no glyph outlines")
    return Loops(loops)


def _wedge(ctx, node):
    """OCCT-style wedge: a box whose top face is shortened to ltx in x."""
    from .loft import loft_solid

    cx, cy = ctx.get(node, "center")
    dx = float(ctx.get(node, "dx"))
    dy = float(ctx.get(node, "dy"))
    dz = float(ctx.get(node, "dz"))
    ltx = float(ctx.get_opt(node, "ltx", 0.0) or 0.0)
    x0, y0 = cx - dx / 2.0, cy - dy / 2.0
    bottom = [(x0, y0, 0.0), (x0 + dx, y0, 0.0), (x0 + dx, y0 + dy, 0.0), (x0, y0 + dy, 0.0)]
    tx = max(ltx, dx * 1e-4)  # degenerate top edge -> thin sliver, keeps mesh valid
    top = [(x0, y0, dz), (x0 + tx, y0, dz), (x0 + tx, y0 + dy, dz), (x0, y0 + dy, dz)]
    return OpResult(loft_solid([bottom, top]), False)


def _sm_body(ctx, node):
    return ctx.get(node, "base")


# Enum/option types from the schema; they appear as params, never as geometry.
_ENUM_TYPES = {
    "BendPosition", "BooleanOp", "CornerReliefType", "CornerType", "DimensionPosition",
    "EmbossMode", "ExtrudeEndCondition", "FlangeEdge", "FlangePosition", "HemType",
    "HoleFit", "MaterialOptions", "ReliefType", "SheetDirection", "TextPathAlign",
}

# Assembly-only / kinematic nodes: anchors, connections and joints position
# parts relative to each other (and drive motion). Part geometry is already
# world-placed through the sketch frames, so castiron compiles the parts and
# intentionally ignores these.
_ASSEMBLY_ONLY = {
    "Anchor", "Connection", "JointLimits", "BallJoint", "CylindricalJoint",
    "PinSlotJoint", "PlanarJoint", "RevoluteJoint", "RigidJoint", "ScrewJoint",
    "SliderJoint",
}

# Construction / selection nodes that carry no geometry.
_IGNORED = {
    "EdgeFinder", "IsCircleRule", "OfTypeRule", "InPlaneFinderRule", "AtAngleFinderRule",
    "AtDistanceFinderRule", "ContainsPointFinderRule", "InBoxFinderRule", "InDirectionFinderRule",
    "AndFinderRule", "EitherFinderRule", "LengthRangeRule", "RadiusRangeRule", "ParallelToAxisRule",
    "OnFaceRule", "SortByRule", "Color", "BoundingBox", "FixedTranslationConstraint",
    "AssemblyInterface", "InterfaceGridSpec", "EdgeRef", "EdgeReference", "FaceFinder",
}


def _ignore(ctx, node):
    return METADATA


def _part(ctx, node):
    ops = [op for op in ctx.get_list(node, "operations") if isinstance(op, OpResult)]
    solid = None
    i = 0
    n = len(ops)
    while i < n:
        if ops[i].replaces:
            if ops[i].solid is not None:
                solid = ops[i].solid
            elif ops[i].modify is not None and solid is not None:
                solid = ops[i].modify(solid)
            i += 1
            continue
        cut = ops[i].cut
        # Batch a run of consecutive same-direction ops into ONE boolean:
        # A ∪ (B ∪ C) and A \ (B ∪ C) both equal the sequential form, but the
        # union of the tools is a cheap concat when they're disjoint (the common
        # drilled-holes / bolt-pattern case), so this collapses N BSP passes to
        # one and avoids the mesh-fragmentation blowup.
        j = i
        tools = []
        while j < n and ops[j].cut == cut and not ops[j].replaces:
            tools.append(ops[j].solid)
            j += 1
        combined = tools[0] if len(tools) == 1 else ist.fuse_all(tools)
        if solid is None:
            if not cut:
                solid = combined  # leading cuts with no base are ignored
        elif cut:
            solid = ist.cut(solid, combined)
        else:
            solid = ist.fuse(solid, combined)
        i = j
    if solid is None:
        return None  # empty part (e.g. only a BoundingBox); skipped by assemblies
    name = ctx.get_opt(node, "name") or "part"
    return PartResult(str(name), solid)


def _assembly(ctx, node):
    """Collect descendant parts. Geometry is already world-placed because each
    part's sketch frames chain (via ``top_frame``) up to the positioned
    assembly frames, so no extra instance transform is applied here."""
    parts: list[PartResult] = []
    for comp in ctx.get_list(node, "components"):
        if isinstance(comp, PartResult):
            parts.append(comp)
        elif isinstance(comp, list):
            parts.extend(p for p in comp if isinstance(p, PartResult))
    return parts


HANDLERS = {
    "FloatParameter": _param,
    "IntParameter": _param,
    "StringParameter": _param,
    "BoolParameter": _param,
    "Material": _material,
    "Point": _point,
    "SketchOrigin": _point,
    "Line": _line,
    "Arc": _arc,
    "Polygon": _polygon,
    "Rectangle": _polygon,
    "Square": _polygon,
    "Hexagon": _polygon,
    "CustomClosedShape": _polygon,
    "CustomOpenShape": _polygon,
    "Circle": _circle,
    "Ellipse": _ellipse,
    "SVGShape": _svg_shape,
    "Frame": _frame,
    "Plane": _plane,
    "Sketch": _sketch,
    "Axis": _axis,
    "Point3D": _point3d,
    "Spline": _spline,
    "Spline3D": _spline,
    "Extrusion": _extrusion,
    "Hole": lambda ctx, node: OpResult(_extrusion(ctx, node).solid, True),
    "Lathe": _lathe,
    "Sphere": _sphere,
    "Mirror": _mirror,
    "Scale": _scale,
    "Shell": _shell,
    "Stitch": _stitch,
    "Loft": _loft,
    "SurfaceLoft": _loft,
    "MultiSectionSweep": _loft,
    "Sweep": _sweep,
    "LinearPattern": _linear_pattern,
    "PolarPattern": _polar_pattern,
    "MoveBody": _move_body,
    "BooleanOperation": _boolean_operation,
    "PlanarSurface": _planar_surface,
    "ExtrudedSurface": _extruded_surface,
    "RevolvedSurface": _revolved_surface,
    "RuledSurface": _ruled_surface,
    "Helix3D": _helix3d,
    # not modelled by the reference kernel -> forward the solid unchanged
    "Fillet": _blend_handler("fillet"),
    "Chamfer": _blend_handler("chamfer"),
    "Draft": _passthrough_solid,
    "FullRound": _passthrough_solid,
    "Thicken": _sm_passthrough,
    # sheet metal
    "SheetMetalBaseFlange": _sm_base_flange,
    "SheetMetalEdgeFlange": _sm_edge_flange,
    "SheetMetalToSolid": _sm_to_solid,
    "SheetMetalTab": _sm_passthrough,
    "SheetMetalHem": _sm_passthrough,
    "SheetMetalMiterFlange": _sm_passthrough,
    "SheetMetalBend": _sm_passthrough,
    "SheetMetalContourFlange": _sm_passthrough,
    "SheetMetalCornerSeam": _sm_passthrough,
    "SheetMetalSketchedBend": _sm_passthrough,
    "SheetMetalClosedCorner": _sm_passthrough,
    "Unfold": _sm_passthrough,
    "Part": _part,
    "PartRoot": _part,
    "Assembly": _assembly,
    "AssemblyRoot": _assembly,
    # curves / shapes
    "Bezier": _bezier,
    "BSpline": _bspline,
    "EllipseArc": _ellipse_arc,
    "Offset2D": _offset2d,
    "Trace": _trace,
    "Text": _text,
    "Wedge": _wedge,
    # ops the reference kernel forwards unchanged
    "Project": _passthrough_solid,
    "Section": _passthrough_solid,
    "Split": _passthrough_solid,
    # sheet metal extras (forwarded like the other bend variants)
    "SheetMetalBody": _sm_body,
    "SheetMetalCornerRelief": _sm_passthrough,
    "SheetMetalFold": _sm_passthrough,
    "SheetMetalJog": _sm_passthrough,
    "SheetMetalLoftedBend": _sm_passthrough,
    # composite nodes: value == their expanded `result`
    **{t: _result for t in _RESULT_NODES},
    **{t: _ignore for t in _ENUM_TYPES},
    **{t: _ignore for t in _IGNORED},
    **{t: _ignore for t in _ASSEMBLY_ONLY},
}

# edge finders resolve to rule dicts (they were metadata before blends existed)
HANDLERS.update({"EdgeFinder": _edge_finder, **RULE_HANDLERS})

# foundation 0.2.21: enums, kinematic relations and per-point fillet radii carry
# no geometry of their own
HANDLERS.update({t: _ignore for t in (
    "CornerBreakType", "IsoDirection", "SurfaceContinuity",
    "GearRelation", "LinearRelation", "RackPinionRelation", "ScrewRelation",
    "FilletRadiusPoint",
)})
