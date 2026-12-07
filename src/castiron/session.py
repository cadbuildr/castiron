"""Build with the kernel's session: parts built once, a cache that lasts.

``compile`` writes files for one DAG. ``build`` is for a program that builds
models again and again (a script you edit and rerun, a viewer, a test suite):
it keeps one kernel session per process and a geometry cache on disk, so

- identical parts are built once and placed many times,
- a part that only moved is not rebuilt,
- an edit rebuilds the part it touches,
- the next Python process starts from what the last one built.

::

    from castiron import build
    result = build(MyAssembly())
    result.stl()        # bytes, world coordinates
    result.instances    # [{node_id, name, mesh, transform}, ...]
    result.mesh(0)      # one distinct shape, in the part's own coordinates
    result.stats        # parts_built / parts_cached / ... and timings

How the model reaches the kernel depends on what is installed. With a
Foundation that has its Rust core, Foundation hands its DAG over in memory
(``cadbuildr.foundation.handoff.dag_handle``): no JSON text is written or parsed, and
a model that was built before is answered from its identity without being
handed over at all. Otherwise the DAG travels as JSON text.

Cache directory: ``$CADBUILDR_GEOMETRY_CACHE``, else
``~/.cache/cadbuildr/geometry``; ``CADBUILDR_GEOMETRY_CACHE=off`` keeps the
cache in memory only.
"""

from __future__ import annotations

import json
import os
import threading
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Union

import ironstream as ist

__all__ = ["Build", "SessionUnavailable", "available", "build", "cache_dir", "session", "step"]

CACHE_ENV = "CADBUILDR_GEOMETRY_CACHE"
_OFF = {"off", "0", "none", "false"}

_Key = Tuple[Optional[str], Optional[float], Optional[float]]
_sessions: Dict[_Key, Any] = {}
_sessions_lock = threading.Lock()
_warned: set = set()

Cache = Union[None, str, "os.PathLike[str]", bool]


class SessionUnavailable(RuntimeError):
    """The installed ``cadbuildr-ironstream`` has no ``Session``."""


def available() -> bool:
    """Whether the installed kernel binding has the session."""
    return hasattr(ist, "Session")


def cache_dir() -> Optional[Path]:
    """The geometry cache directory in effect, ``None`` when it is off."""
    raw = os.environ.get(CACHE_ENV, "").strip()
    if raw.lower() in _OFF:
        return None
    if raw:
        return Path(raw).expanduser()
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return root / "cadbuildr" / "geometry"


def session(
    cache: Cache = None,
    tolerance: Optional[float] = None,
    angular_tolerance: Optional[float] = None,
) -> Any:
    """The process-wide kernel session for these settings.

    ``cache``: a directory, ``False`` for memory only, ``None`` for
    :func:`cache_dir`.
    """
    if not available():
        raise SessionUnavailable(
            "cadbuildr-ironstream has no Session; install a release that has it "
            "(castiron.compile works without)."
        )
    if cache is False:
        directory: Optional[Path] = None
    elif cache is None or cache is True:
        directory = cache_dir()
    else:
        directory = Path(os.fspath(cache)).expanduser()
    key: _Key = (str(directory) if directory else None, tolerance, angular_tolerance)
    with _sessions_lock:
        found = _sessions.get(key)
        if found is None:
            found = ist.Session(
                cache_dir=str(directory) if directory else None,
                tolerance=tolerance,
                angular_tolerance=angular_tolerance,
            )
            _sessions[key] = found
    return found


def _warn_once(kernel: Any) -> None:
    """Say once when a session lost its cache directory (it builds on, in memory)."""
    problem = getattr(kernel, "cache_error", None)
    if problem and problem not in _warned:
        _warned.add(problem)
        warnings.warn(f"castiron: {problem}; building without the cache on disk", RuntimeWarning, stacklevel=3)


class Build:
    """What a build made (see ``ironstream.Build``), and the model's revision."""

    def __init__(self, native: Any, rev: Callable[[], Optional[str]]):
        self._native = native
        self._rev = rev

    def __getattr__(self, name: str) -> Any:
        # Private names are ours: looking one up before __init__ ran (copy,
        # pickle) must not ask `_native` for `_native`.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._native, name)

    @property
    def rev(self) -> Optional[str]:
        """The model's revision id (``ck1:...``), as the viewer computes it.

        ``None`` when the installed Foundation cannot compute one.
        """
        try:
            return self._rev()
        except AttributeError as e:
            # Not a missing attribute of this object: keep Python from asking
            # __getattr__ for `rev` and hiding the cause.
            raise RuntimeError(f"could not compute the model's revision: {e}") from e

    def __repr__(self) -> str:
        n = self._native
        return (
            f"<castiron.Build {len(n.instances)} parts, {n.mesh_count} meshes, "
            f"volume {n.volume:.6g}, via {n.source}>"
        )


def _foundation_handle(obj: Any) -> Any:
    """Foundation's in-memory DAG of ``obj``, or ``None`` if it has none to give."""
    try:
        from cadbuildr.foundation.handoff import dag_handle
    except ImportError:
        return None
    return dag_handle(obj)


def _foundation_rev(dag: Dict[str, Any]) -> Optional[str]:
    try:
        from cadbuildr.foundation.handoff import rev
    except ImportError:
        return None
    return rev(dag)  # type: ignore[no-any-return]


def _text(dag: Union[str, bytes, Dict[str, Any]]) -> str:
    if isinstance(dag, bytes):
        return dag.decode("utf-8")
    return dag if isinstance(dag, str) else json.dumps(dag)


def build(
    obj: Any,
    cache: Cache = None,
    tolerance: Optional[float] = None,
    angular_tolerance: Optional[float] = None,
) -> Build:
    """Build ``obj`` to placed part meshes.

    ``obj``: a Foundation ``Part`` / ``Assembly`` (or root), or a serialized
    DAG (``show_dag`` output, or its JSON text).

    The result's ``meshes`` are per distinct shape, in the part's own
    coordinates; ``instances`` place them. ``errors`` lists features the kernel
    could not build (the rest of the part is still there); ``unsupported``
    lists node types it does not know. ``source`` says how the model reached
    the kernel: ``"handle"``, ``"json"``, or ``"identity"`` when it did not
    have to.
    """
    kernel = session(cache, tolerance, angular_tolerance)
    if isinstance(obj, (str, bytes, dict)):
        dag = obj
        native = kernel.build(_text(dag))
        _warn_once(kernel)
        return Build(native, lambda: _foundation_rev(json.loads(_text(dag))))

    handle = _foundation_handle(obj)
    if handle is None:
        from cadbuildr.foundation.dag_utils import show_dag

        shown = show_dag(obj)
        native = kernel.build(json.dumps(shown))
        _warn_once(kernel)
        return Build(native, lambda: _foundation_rev(shown))
    native = kernel.lookup(handle.identity)
    if native is None:
        native = kernel.build(handle, identity=handle.identity)
        _warn_once(kernel)
    return Build(native, lambda: handle.rev)


def step(obj: Any, name: str = "model") -> str:
    """AP214 STEP text of ``obj`` (always built from scratch, exact faces)."""
    kernel = session(False)
    if isinstance(obj, (str, bytes, dict)):
        return kernel.step(_text(obj), name)  # type: ignore[no-any-return]
    handle = _foundation_handle(obj)
    if handle is None:
        from cadbuildr.foundation.dag_utils import show_dag

        return kernel.step(json.dumps(show_dag(obj)), name)  # type: ignore[no-any-return]
    return kernel.step(handle, name)  # type: ignore[no-any-return]
