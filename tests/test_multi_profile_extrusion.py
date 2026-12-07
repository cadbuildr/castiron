"""One Extrusion over a LIST of profiles = the union of each profile's prism.

Regression for the "plate with 4 holes cut in one operation" bug: castiron
used to read the list as "first loop = outer, the rest = holes", so a single
cut over four circles removed one (broken, non-watertight) cylinder. The
invariant under test: one multi-profile Extrusion builds the same solid as one
Extrusion per profile (the reference kernel's semantics).
"""
import math
from collections import Counter

import pytest

from castiron import compile_meshes

F = pytest.importorskip("cadbuildr.foundation")
from cadbuildr.foundation import Circle, Extrusion, Part, Point, Rectangle, Sketch  # noqa: E402

PLATE = (100.0, 60.0, 10.0)


def _mesh(part):
    meshes = [m for m in compile_meshes(part) if m.get("triangles")]
    assert len(meshes) == 1
    return meshes[0]["vertices"], meshes[0]["triangles"]


def _volume(verts, tris):
    v = [verts[i:i + 3] for i in range(0, len(verts), 3)]
    vol = 0.0
    for i in range(0, len(tris), 3):
        a, b, c = v[tris[i]], v[tris[i + 1]], v[tris[i + 2]]
        vol += (a[0] * (b[1] * c[2] - b[2] * c[1])
                - a[1] * (b[0] * c[2] - b[2] * c[0])
                + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
    return vol


def _is_closed(verts, tris, ndigits=6):
    """Every edge (welded by position) is shared by exactly two triangles."""
    key = [tuple(round(x, ndigits) for x in verts[i:i + 3]) for i in range(0, len(verts), 3)]
    edges = Counter()
    for i in range(0, len(tris), 3):
        t = [key[tris[i]], key[tris[i + 1]], key[tris[i + 2]]]
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if a != b:
                edges[frozenset((a, b))] += 1
    return all(n == 2 for n in edges.values())


def _plate(profiles, *, split, cut=True, taper=None, base=True):
    """A plate (optional) plus profiles(sketch) extruded in ONE op, or one op each."""
    p = Part()
    if base:
        w, d, h = PLATE
        p.add_operation(Extrusion(Rectangle.from_center_and_sides(Sketch(p.xy()).origin, w, d), h))
    s = Sketch(p.xy())
    shapes = profiles(s)
    kw = {"cut": cut}
    if taper is not None:
        kw["taper"] = taper
    groups = [[sh] for sh in shapes] if split else [shapes]
    for g in groups:
        p.add_operation(Extrusion(g, PLATE[2], **kw))
    return p


def _four_holes(s):
    return [Circle(Point(s, x, y), 4.0) for x in (-35.0, 35.0) for y in (-20.0, 20.0)]


def _holes_and_slot(s):
    return _four_holes(s) + [Rectangle.from_center_and_sides(s.origin, 20.0, 10.0)]


def _overlapping_circles(s):
    # a chain of three circles, each overlapping the next (exact tangency is
    # non-manifold in any kernel, so it is not a meaningful case)
    return [Circle(Point(s, -6.0, 0.0), 5.0), Circle(Point(s, 0.0, 0.0), 5.0),
            Circle(Point(s, 9.0, 0.0), 5.0)]


def _nested(s):
    # a circle wholly inside a rectangle: the union is just the rectangle
    return [Rectangle.from_center_and_sides(s.origin, 30.0, 20.0), Circle(Point(s, 0.0, 0.0), 4.0)]


def _touching_boxes(s):
    # two rectangles sharing an edge
    return [Rectangle.from_center_and_sides(Point(s, -10.0, 0.0), 20.0, 10.0),
            Rectangle.from_center_and_sides(Point(s, 10.0, 0.0), 20.0, 10.0)]


CASES = {
    "four_circles": _four_holes,
    "circles_and_rectangle": _holes_and_slot,
    "overlapping_circles": _overlapping_circles,
    "nested_circle_in_rectangle": _nested,
    "edge_touching_rectangles": _touching_boxes,
}


@pytest.mark.parametrize("name", list(CASES))
def test_multi_profile_cut_matches_one_cut_per_profile(name):
    one = _mesh(_plate(CASES[name], split=False))
    each = _mesh(_plate(CASES[name], split=True))
    assert _is_closed(*one), "multi-profile cut left an open mesh"
    assert _volume(*one) == pytest.approx(_volume(*each), rel=1e-4)


def test_four_hole_plate_volume():
    w, d, h = PLATE
    expected = w * d * h - 4 * math.pi * 4.0 ** 2 * h
    assert _volume(*_mesh(_plate(_four_holes, split=False))) == pytest.approx(expected, rel=2e-3)


def test_circles_and_rectangle_volume():
    w, d, h = PLATE
    expected = w * d * h - 4 * math.pi * 4.0 ** 2 * h - 20.0 * 10.0 * h
    assert _volume(*_mesh(_plate(_holes_and_slot, split=False))) == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("name", ["four_circles", "overlapping_circles", "nested_circle_in_rectangle"])
def test_multi_profile_boss_is_union_of_prisms(name):
    one = _mesh(_plate(CASES[name], split=False, cut=False, base=False))
    each = _mesh(_plate(CASES[name], split=True, cut=False, base=False))
    assert _is_closed(*one)
    assert _volume(*one) == pytest.approx(_volume(*each), rel=1e-4)


def test_multi_profile_tapered_cut_drafts_every_profile():
    one = _mesh(_plate(_four_holes, split=False, taper=0.3))
    each = _mesh(_plate(_four_holes, split=True, taper=0.3))
    assert _volume(*one) == pytest.approx(_volume(*each), rel=1e-4)
