"""castiron.build: the kernel session, its geometry cache, and the two ways a
model reaches the kernel (Foundation's DAG handle, JSON text).

The kernel is the real one. The cache directory is a temp dir, and a "new
Python process" is a new session on the same directory.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("cadbuildr.foundation")

from cadbuildr.foundation import (  # noqa: E402
    Assembly,
    Circle,
    Extrusion,
    Line,
    Part,
    Point,
    Polygon,
    Sketch,
)
from cadbuildr.foundation.dag_utils import show_dag  # noqa: E402

import castiron  # noqa: E402
from castiron import session as cs  # noqa: E402

pytestmark = pytest.mark.skipif(
    not cs.available(), reason="the installed cadbuildr-ironstream has no Session"
)

try:
    import cadbuildr.foundation.handoff  # noqa: F401

    HANDLE = True
except ImportError:
    HANDLE = False

needs_handle = pytest.mark.skipif(
    not HANDLE, reason="the installed Foundation has no DAG handle"
)


def plate(width=40.0, depth=20.0, thickness=5.0, hole_d=0.0):
    part = Part()
    s = Sketch(part.xy())
    corners = [
        Point(s, 0, 0),
        Point(s, width, 0),
        Point(s, width, depth),
        Point(s, 0, depth),
    ]
    part.add_operation(
        Extrusion(
            Polygon([Line(corners[i], corners[(i + 1) % 4]) for i in range(4)]),
            thickness,
        )
    )
    if hole_d:
        cut = Extrusion(Circle(Point(s, width / 2, depth / 2), hole_d / 2), thickness)
        cut.cut.value = True
        part.add_operation(cut)
    return part


def rack(count=6, hole_d=4.0, moved=None, other=None):
    """`count` identical plates in a row; `moved` lifts one, `other` reshapes one."""
    asm = Assembly()
    for i in range(count):
        z = 30.0 if i == moved else 0.0
        asm.add_component(
            plate(hole_d=8.0 if i == other else hole_d), at=(i * 50.0, 0.0, z)
        )
    return asm


def broken_rack():
    """Three plates; the middle one has a hole of radius zero, which the kernel cannot build."""
    asm = Assembly()
    for i in range(3):
        part = plate(hole_d=4.0)
        if i == 1:
            s = Sketch(part.xy())
            part.add_operation(Extrusion(Circle(Point(s, 5.0, 5.0), 0.0), 5.0))
        asm.add_component(part, at=(i * 50.0, 0.0, 0.0))
    return asm


@pytest.fixture(autouse=True)
def new_sessions(monkeypatch):
    """Sessions are process-wide and remember what they built: each test starts without any."""
    monkeypatch.setattr(cs, "_sessions", {})


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """`fresh()` builds as a new Python process would: a new session, the same cache directory."""
    cache = tmp_path / "geometry"

    def build(obj):
        monkeypatch.setattr(cs, "_sessions", {})
        return castiron.build(obj, cache=cache)

    return build


def placed(result):
    """Instance name → world translation."""
    return {i["name"]: tuple(i["transform"][12:15]) for i in result.instances}


def test_builds_a_part():
    result = castiron.build(plate(), cache=False)
    assert result.errors == [] and result.unsupported == []
    assert result.volume == pytest.approx(40 * 20 * 5, rel=1e-6)
    assert len(result.instances) == 1 and result.mesh_count == 1
    assert result.stats["parts_built"] == 1
    assert result.source == ("handle" if HANDLE else "json")
    stl = result.stl()
    assert len(stl) == 84 + 50 * result.triangles
    mesh = result.mesh(0)
    assert mesh["triangles"] == result.triangles
    assert len(mesh["indices"]) == 12 * mesh["triangles"]
    assert len(mesh["positions"]) == 12 * mesh["vertices"]


def test_a_serialized_dag_builds_the_same_model():
    typed = castiron.build(rack(), cache=False)
    shown = show_dag(rack())
    for dag in (json.dumps(shown), json.dumps(shown).encode(), shown):
        text = castiron.build(dag, cache=False)
        assert text.source == "json"
        assert text.volume == pytest.approx(typed.volume, rel=1e-12)
        assert len(text.instances) == len(typed.instances) == 6
        assert placed(text) == placed(typed)
        if HANDLE:
            assert text.rev == typed.rev


def test_without_a_handle_the_dag_travels_as_json(monkeypatch):
    typed = castiron.build(rack(), cache=False)
    monkeypatch.setattr(cs, "_sessions", {})
    monkeypatch.setattr(cs, "_foundation_handle", lambda obj: None)
    text = castiron.build(rack(), cache=False)
    assert text.source == "json"
    assert text.stats["parts_built"] == typed.stats["parts_built"] == 1
    assert text.stl() == typed.stl()


def test_a_session_remembers_what_it_built():
    first = castiron.build(rack(), cache=False)
    second = castiron.build(rack(count=9), cache=False)  # the same plate, more of them
    assert first.stats["parts_built"] == 1
    assert second.stats["parts_built"] == 0 and second.stats["parts_cached"] == 9


def test_identical_parts_are_built_once():
    result = castiron.build(rack(count=25), cache=False)
    assert result.stats["parts_built"] == 1
    assert result.stats["parts_instanced"] == 24
    assert result.mesh_count == 1 and len(result.instances) == 25
    assert result.volume == pytest.approx(
        25 * castiron.build(plate(hole_d=4.0), cache=False).volume, rel=1e-9
    )


def test_the_cache_outlives_the_process(fresh):
    cold = fresh(rack())
    assert cold.stats["parts_built"] == 1 and not cold.stats["from_manifest"]

    again = fresh(rack())
    assert again.stats["parts_built"] == 0 and again.stats["ops_built"] == 0
    assert again.volume == pytest.approx(cold.volume, rel=1e-12)
    assert again.stl() == cold.stl()


@needs_handle
def test_a_model_built_before_is_answered_from_its_identity(fresh):
    model = rack()
    cold = fresh(model)
    assert cold.source == "handle"

    again = fresh(model)
    # the kernel never saw the DAG this time
    assert again.source == "identity" and again.stats["from_manifest"]
    assert again.stats["nodes"] == 0 and again.stats["read_us"] == 0
    assert again.stl() == cold.stl()
    assert again.rev == cold.rev


def test_a_move_reuses_every_shape_and_a_feature_edit_rebuilds_one(fresh):
    base = fresh(rack())

    moved = fresh(rack(moved=3))
    assert moved.stats["parts_built"] == 0
    assert moved.volume == pytest.approx(base.volume, rel=1e-12)
    assert placed(base)["part_3"] == (150.0, 0.0, 0.0)
    assert placed(moved)["part_3"] == (150.0, 0.0, 30.0)
    assert {k: v for k, v in placed(moved).items() if k != "part_3"} == {
        k: v for k, v in placed(base).items() if k != "part_3"
    }
    if HANDLE:
        assert moved.rev != base.rev

    edited = fresh(rack(other=2))
    assert edited.stats["parts_built"] == 1
    assert edited.mesh_count == 2
    assert edited.volume < base.volume


def drilled(hole_d, own_sketch):
    """A plate with seven holes; the last one on the plate's sketch or on its own."""
    part = Part()
    s = Sketch(part.xy())
    corners = [Point(s, 0, 0), Point(s, 200, 0), Point(s, 200, 40), Point(s, 0, 40)]
    part.add_operation(
        Extrusion(
            Polygon([Line(corners[i], corners[(i + 1) % 4]) for i in range(4)]), 5
        )
    )
    for i in range(6):
        cut = Extrusion(Circle(Point(s, 20 + i * 30, 20), 4), 5)
        cut.cut.value = True
        part.add_operation(cut)
    last = Extrusion(
        Circle(Point(Sketch(part.xy()) if own_sketch else s, 190, 20), hole_d / 2), 5
    )
    last.cut.value = True
    part.add_operation(last)
    return part


def test_a_live_session_reuses_operations_on_other_sketches_than_the_edited_one():
    first = castiron.build(drilled(4.0, own_sketch=True), cache=False)
    assert first.stats["ops_built"] == 8

    edited = castiron.build(drilled(6.0, own_sketch=True), cache=False)
    assert edited.stats["parts_built"] == 1
    assert edited.stats["ops_built"] == 1 and edited.stats["ops_cached"] == 7
    assert edited.volume < first.volume

    # The kernel keys an operation by its whole sketch: an edit on a shared
    # sketch rebuilds every operation drawn on it.
    castiron.build(drilled(4.0, own_sketch=False), cache=False)
    shared = castiron.build(drilled(6.0, own_sketch=False), cache=False)
    assert shared.stats["ops_built"] == 8 and shared.stats["ops_cached"] == 0


def test_a_changed_tolerance_is_another_cache(tmp_path):
    cache = tmp_path / "geometry"
    castiron.build(rack(), cache=cache)
    finer = castiron.build(rack(), cache=cache, tolerance=0.01, angular_tolerance=0.1)
    assert not finer.stats["from_manifest"] and finer.stats["parts_built"] == 1


def test_the_cache_can_be_switched_off(monkeypatch, tmp_path):
    monkeypatch.setenv(cs.CACHE_ENV, "off")
    assert cs.cache_dir() is None
    monkeypatch.setenv(cs.CACHE_ENV, str(tmp_path / "g"))
    assert cs.cache_dir() == tmp_path / "g"
    monkeypatch.delenv(cs.CACHE_ENV)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert cs.cache_dir() == tmp_path / "cadbuildr" / "geometry"


def test_step_text_of_a_model():
    text = cs.step(plate(), "plate")
    assert text.startswith("ISO-10303-21;") and "plate" in text


def test_a_failed_feature_is_reported_by_every_build(fresh, tmp_path):
    cache = tmp_path / "geometry"
    first = castiron.build(broken_rack(), cache=cache)
    assert first.errors and len(first.instances) == 3
    # the same session: not answered from its identity, not from cached parts
    again = castiron.build(broken_rack(), cache=cache)
    assert again.source != "identity"
    assert again.errors == first.errors
    # the next process
    later = fresh(broken_rack())
    assert later.source != "identity"
    assert later.errors == first.errors
    # errors name nodes by Foundation's ids, not the kernel's short ones
    ids = set(show_dag(broken_rack())["DAG"])
    assert any(i in first.errors[0] for i in ids)


def test_a_cache_directory_that_cannot_be_used_does_not_fail_a_build(tmp_path):
    in_the_way = tmp_path / "geometry"
    in_the_way.write_text("not a directory")
    with pytest.warns(RuntimeWarning, match="geometry cache"):
        result = castiron.build(rack(), cache=in_the_way)
    assert result.errors == [] and len(result.instances) == 6
    assert cs.session(in_the_way).cache_error


def test_any_thread_can_build_with_the_process_session():
    import threading

    castiron.build(rack(), cache=False)
    moved = json.dumps(show_dag(rack(moved=2)))
    done = []
    worker = threading.Thread(
        target=lambda: done.append(castiron.build(moved, cache=False))
    )
    worker.start()
    worker.join()
    assert done and done[0].errors == []
    assert done[0].stats["parts_built"] == 0


def test_a_build_can_be_copied():
    import copy

    result = castiron.build(plate(), cache=False)
    twin = copy.copy(result)
    assert twin.volume == result.volume and twin.rev == result.rev
