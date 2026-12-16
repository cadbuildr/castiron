# castiron

Compile a [CADbuildr Foundation](https://github.com/cadbuildr/foundation)
design into geometry in-process, on the
[IronStream](https://github.com/cadbuildr/ironstream) kernel (Rust, through its
[Python binding](https://github.com/cadbuildr/ironstream-python)). It is the
offline counterpart to Foundation's `show()`: no broker, no network, no
kernel-api, and a mesh or an STL file comes back.

![A chess pawn built by castiron in the browser playground](preview.png)

- Playground: <https://cadbuildr--castiron.cadbuildr.io> (edit a design, press
  Build, and IronStream meshes it in your browser)
- Hub: <https://hub.cadbuildr.com/projects/cadbuildr/castiron>
- PyPI: [`cadbuildr-castiron`](https://pypi.org/project/cadbuildr-castiron/)

## Install

```bash
pip install cadbuildr-castiron
```

## Quickstart

```python
from cadbuildr.foundation import Part, Sketch, Point, Line, Polygon, Extrusion
from castiron import compile

class Cube(Part):
    def __init__(self, size=20):
        s = Sketch(self.xy())
        p1, p2, p3, p4 = Point(s,0,0), Point(s,size,0), Point(s,size,size), Point(s,0,size)
        poly = Polygon([Line(p1,p2), Line(p2,p3), Line(p3,p4), Line(p4,p1)])
        self.add_operation(Extrusion(poly, size))

manifest = compile(Cube(20), format="stl")
print(manifest.files)   # ['.cadbuildr/build/<dag-hash>/cube.stl']
```

### Building again and again: `build`

`compile` writes files for one design. `build` is for a script you edit and rerun,
a viewer or a test suite: it returns placed part meshes and keeps what the
kernel built, in the process and in a cache on disk.

```python
from castiron import build

result = build(MyAssembly())
result.stl()         # bytes, world coordinates
result.instances     # [{"node_id", "name", "mesh", "transform"}, ...]
result.mesh(0)       # one distinct shape, in the part's own coordinates
result.stats         # parts_built, parts_cached, parts_from_disk, ops_built, timings
result.rev           # the model's revision id ("ck1:..."), as the viewer computes it
result.source        # "handle", "json" or "identity": how the model reached the kernel
```

| Change since the last build | Kernel work |
|---|---|
| None (same or another process) | none |
| 1,000 identical parts | one part built, 999 placed |
| A part moved | none |
| One feature of one part edited | that part rebuilt |

How the model reaches the kernel depends on the Foundation that is installed.
A Foundation with its Rust core hands its DAG over in memory
(`cadbuildr.foundation.handoff.dag_handle`): no JSON text is written or parsed,
and a model that was built before is answered from its identity without being
handed over at all. Any other Foundation, and a serialized DAG (`show_dag`
output or its JSON text), travel as JSON to the same kernel and cache.

The cache is in `$CADBUILDR_GEOMETRY_CACHE`, else `~/.cache/cadbuildr/geometry`;
`CADBUILDR_GEOMETRY_CACHE=off` (or `build(obj, cache=False)`) keeps it in
memory. Nothing has to be cleared after an upgrade: the cache is keyed by the
kernel build and the tessellation settings. A cache directory that cannot be
used gives one `RuntimeWarning` and a build without it. A model with features
the kernel could not build is never cached: `result.errors` lists them at
every build. `build` needs a `cadbuildr-ironstream`
that has `Session` and always uses the kernel's own walker; `castiron.session`
also has `step(obj)` (STEP text, always built from scratch).

### Which walker builds the geometry

With an `ironstream` wheel that ships `compile_dag`, castiron hands the DAG to the
kernel's own Rust walker (`ironstream-dag`, the same one the WASM build uses).
It builds 115 of the 120 documentation examples, against 93 for the Python
handlers in `nodes.py`. The Python handlers stay as the fallback:

- when the wheel is older and has no `compile_dag`;
- when the native walker raises, builds nothing, or lists node types it does not
  implement;
- when `CASTIRON_PY_WALKER=1` is set.

STEP export tries the Python handlers first, because their solids keep analytic
surfaces (real cylinders and cones) while the native walker's solids are faceted.

`compile()` accepts a foundation `Part`/`Assembly` (or an already-serialized DAG
dict from `foundation.dag_utils.show_dag`) and writes `stl`, `step`, or `json`
(glTF-like mesh). Output is content-addressed by DAG hash, so a repeated build is
a cache hit:

```
<out_dir>/<dag_hash>/<part_name>.<ext>
<out_dir>/<dag_hash>/manifest.json
```

## How it works

Two pieces (see `src/castiron/`):

1. **`dag.py`** — the DAG tool: parses foundation's `CompilerInputDAG`, inverts
   the numeric type table to type *names*, and topologically orders the nodes.
2. **`nodes.py`** — the conversion functions: one handler per foundation node
   type, each emitting IronStream binding calls (`make_polygon` → `make_face` →
   `make_prism`, `make_revol`, booleans, …). `placement.py` maps 2D sketch
   coordinates into 3D world space.

Adding a node type = writing one handler and registering it in `HANDLERS`.

## Coverage

**OCCT parity.** On the kernel_compare benchmark (every buildable design in the
CADbuildr corpus: stdlib catalog, Prusa i3, Sesame robot, LEGO, playground,
jewellery, …), castiron matches the OCCT kernel on **111 of 112** designs
(IoU ≥ 0.95, volume within 2 %, bbox within 1 %). It is about 6× faster than
OCCT (geometric mean of warm compile times) and uses ~25× less memory (median
peak RSS 37 MB vs 895 MB). The one exception is a lathed-ellipse ring: OCCT's own
mesh is 2 % under the exact volume, while castiron is within 0.3 % of exact.

Covered: parameters; points/lines/arcs/splines/3D points; closed shapes
(polygon, rectangle, square, hexagon, circle, ellipse, custom); sketches /
planes / frames (quaternion placement); `Extrusion` (with taper and holes),
`Hole`, `Lathe`, `Sphere`; `Mirror`, `Scale`, `Shell`, `Stitch`; `Loft` /
`SurfaceLoft` / `Sweep` / `MultiSectionSweep`; `Helix3D` threads; `Fillet` /
`Chamfer` with `EdgeFinder` rules; `LinearPattern` / `PolarPattern` / `MoveBody`
/ `BooleanOperation`; planar / extruded / revolved / ruled surfaces;
sheet-metal base + edge flange; `Assembly` (multi-part, frame-chained
placement); `SVGShape` and SVG `<text>` (with the `[svg]` extra).

How OCCT semantics are matched where it matters:

- **Sweep** places the profile on its sketch plane at the path start, corrects
  it orthogonal to the tangent and moves it by the exact helical motion (OCCT
  `genericSweep` with Frenet on a helix). A helix starts on `gp_Ax2`'s automatic
  X axis like `makeHelix`. Paths built from `Point3D` are mapped by their part's
  frame.
- **Solid modifiers** (`Fillet`, `Chamfer`, `Shell`) replace the part's running
  solid, as in the OCCT kernel's `PartRoot`.
- **Tessellation** follows OCCT's angular step (64 segments per full circle,
  arcs in proportion to their sweep). The kernel re-merges coplanar boolean
  fragments, so the median triangle count is ~1.4× OCCT's.

Approximations / gaps, in order of fidelity cost:

- **Fillet / Chamfer** are geometric, because IronStream solids have no B-rep
  edges. Sharp edges are found on the mesh and a swept section is cut per
  convex straight or circular edge. Where filleted edges meet, the corner is the
  intersection of the roll-offs, not OCCT's spherical vertex patch (a fully
  rounded cube is within 1 % of exact). Concave edges, partial arcs and
  freeform edges are not blended. `OnFaceRule` is a no-op, as in the OCCT kernel.
- **Draft / FullRound** forward the solid unchanged.
- **Sheet-metal bends** (Tab/Hem/Miter/Unfold) forward the base flange; no bend
  deformation.
- **Face-selected features** (`OffsetFace`, `Emboss`, `Wrap`, `TextOnPath`,
  `Rip`, the sheet-metal face ops) and `PartModifier` have no handler. They
  need face identity, which a mesh solid does not carry. See `KNOWN_GAPS` in
  `tests/test_compile.py`.
- **Threads** come out at about 5× OCCT's triangle count: helical facets are
  fragmented by the shank's facets in the mesh boolean.

## Development

Install alongside the sibling repos (`ironstream-python`, `cadbuildr-foundation`):

```bash
uv pip install -e .
pytest
```
