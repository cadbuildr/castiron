"""castiron — compile a CADbuildr foundation DAG into geometry via IronStream.

    from castiron import compile
    manifest = compile(my_part, format="stl")
    print(manifest.files)

    from castiron import build          # placed meshes, a geometry cache
    result = build(my_assembly)
    print(result.stats)
"""

from .compiler import BuildManifest, Compiler, NothingToBuildError, compile, compile_meshes
from .dag import Dag, DagNode
from .placement import Placement
from .session import Build, build

__all__ = [
    "compile", "compile_meshes", "Compiler", "BuildManifest",
    "build", "Build",
    "NothingToBuildError", "Dag", "DagNode", "Placement",
]
__version__ = "0.5.0"
