"""Saqr module system: registry, user modules, circular-import detection,
search paths and the package manifest (``saqr.toml``-lite JSON) loader.

Builder 6/8 ownership.  The interpreter / VM builders (3/4) consume this as:

>>> from saqr.modules import load_module, register_all   # doctest: +SKIP
>>> env = register_all({})                               # doctest: +SKIP
>>> math = load_module("math")                           # doctest: +SKIP
>>> math["sqrt"](9)                                      # doctest: +SKIP
3.0

Semantics
---------
* ``MODULES`` (re-exported from :mod:`saqr.stdlib`) is the built-in registry:
  ``name -> namespace dict``.  ``import "math";`` binds ``math`` to that dict.
* User modules are ``.saqr`` files found on search paths.  Executing Saqr
  source is the interpreter's job, so :class:`ModuleSystem` takes an
  ``executor(source, namespace, module_name)`` callback.  The executor should
  run the source with ``namespace`` as its global environment (pre-seeded by
  :func:`register_all`, so user modules can ``import`` built-ins and other
  user modules through the same system).  Without an executor the namespace
  still carries ``__source__`` / ``__path__`` / ``__name__`` so tooling and
  tests can inspect it, and a later ``load_module`` with an executor set on
  the system will execute it.
* Circular imports are detected with an explicit loading stack and raise
  :class:`CircularImportError` naming the whole cycle, e.g.
  ``a -> b -> a``.  A module that fails to load is evicted from the cache so
  a fixed version can be retried.
* Loaded modules are cached per :class:`ModuleSystem` instance; the module
  level :func:`load_module` uses a shared default system.

Manifest (``saqr.toml``-lite)
-----------------------------
A JSON file (conventionally ``saqr.json`` or ``saqr.toml`` containing JSON)
or a minimal TOML subset::

    {
      "name": "myapp",
      "version": "0.1.0",
      "entry": "main.saqr",
      "search_paths": ["lib", "vendor"],
      "dependencies": {"mathx": "1.0"}
    }

``load_manifest(path)`` validates and returns a :class:`Manifest` whose
``search_paths`` are resolved relative to the manifest's directory.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

try:  # package import (normal) with a flat-import fallback for scripts/tests
    from .stdlib import MODULES, register_all, module_names
except ImportError:  # pragma: no cover - exercised only when run flat
    from stdlib import MODULES, register_all, module_names  # type: ignore

__all__ = [
    "MODULES",
    "register_all",
    "module_names",
    "ModuleError",
    "ModuleNotFound",
    "CircularImportError",
    "ManifestError",
    "Manifest",
    "ModuleSystem",
    "load_module",
    "load_manifest",
    "find_manifest",
    "default_system",
    "reset_default_system",
]

Executor = Callable[[str, Dict[str, Any], str], None]
PathLike = Union[str, Path]

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*([./][A-Za-z_][A-Za-z0-9_]*)*$")


class ModuleError(RuntimeError):
    """Base class for module-system failures."""


class ModuleNotFound(ModuleError):
    """No built-in or ``.saqr`` file matches the requested name."""


class CircularImportError(ModuleError):
    """A module (transitively) imports itself while it is still loading."""


class ManifestError(ModuleError):
    """The package manifest is missing, malformed or invalid."""


# --------------------------------------------------------------------------
# manifest
# --------------------------------------------------------------------------

@dataclass
class Manifest:
    """A validated ``saqr.toml``-lite package manifest."""

    name: str
    version: str = "0.1.0"
    entry: str = "main.saqr"
    search_paths: List[Path] = field(default_factory=list)
    dependencies: Dict[str, str] = field(default_factory=dict)
    root: Path = field(default_factory=Path.cwd)
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def entry_path(self) -> Path:
        return (self.root / self.entry).resolve()

    def module_system(self, executor: Optional[Executor] = None) -> "ModuleSystem":
        """A :class:`ModuleSystem` searching this package's paths + root."""
        return ModuleSystem(search_paths=[self.root, *self.search_paths],
                            executor=executor)


def _parse_toml_lite(text: str) -> Dict[str, Any]:
    """Parse the tiny TOML subset a saqr manifest needs.

    Supports ``key = "string"``, numbers, booleans, string arrays and one
    level of ``[section]`` tables.  Anything else raises ManifestError --
    use JSON for richer manifests.
    """
    data: Dict[str, Any] = {}
    section = data
    for lineno, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].strip()
            if not name or "." in name:
                raise ManifestError(f"manifest line {lineno}: unsupported section {line!r}")
            section = data.setdefault(name, {})
            if not isinstance(section, dict):
                raise ManifestError(f"manifest line {lineno}: duplicate section {name!r}")
            continue
        if "=" not in line:
            raise ManifestError(f"manifest line {lineno}: expected key = value, got {line!r}")
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", key):
            raise ManifestError(f"manifest line {lineno}: bad key {key!r}")
        section[key] = _toml_lite_value(value, lineno)
    return data


def _toml_lite_value(value: str, lineno: int) -> Any:
    if value.startswith('"') and value.endswith('"') and len(value) >= 2:
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"manifest line {lineno}: bad string ({exc})") from exc
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_toml_lite_value(part.strip(), lineno) for part in inner.split(",")]
    if value in ("true", "false"):
        return value == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        raise ManifestError(f"manifest line {lineno}: unsupported value {value!r}") from None


def load_manifest(path: PathLike) -> Manifest:
    """Load and validate a manifest from ``path`` (JSON or TOML-lite).

    ``path`` may point at the manifest file itself or at a directory
    containing ``saqr.json`` / ``saqr.toml``.
    """
    p = Path(path).expanduser()
    if p.is_dir():
        found = find_manifest(p)
        if found is None:
            raise ManifestError(f"no saqr.json / saqr.toml manifest in {p}")
        p = found
    if not p.is_file():
        raise ManifestError(f"manifest not found: {p}")
    text = p.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSON manifest {p}: {exc}") from exc
    else:
        data = _parse_toml_lite(text)
    if not isinstance(data, dict):
        raise ManifestError(f"manifest {p} must be a JSON object / TOML table")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ManifestError(f"manifest {p}: 'name' (non-empty string) is required")
    version = data.get("version", "0.1.0")
    entry = data.get("entry", "main.saqr")
    for key, val in (("version", version), ("entry", entry)):
        if not isinstance(val, str) or not val:
            raise ManifestError(f"manifest {p}: {key!r} must be a non-empty string")

    raw_paths = data.get("search_paths", data.get("searchPaths", []))
    if isinstance(raw_paths, str):
        raw_paths = [raw_paths]
    if not isinstance(raw_paths, list) or not all(isinstance(x, str) for x in raw_paths):
        raise ManifestError(f"manifest {p}: 'search_paths' must be a list of strings")

    deps = data.get("dependencies", {})
    if not isinstance(deps, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in deps.items()):
        raise ManifestError(f"manifest {p}: 'dependencies' must map names to version strings")

    root = p.resolve().parent
    return Manifest(
        name=name,
        version=version,
        entry=entry,
        search_paths=[(root / x).resolve() for x in raw_paths],
        dependencies=dict(deps),
        root=root,
        raw=data,
    )


def find_manifest(start: PathLike = ".") -> Optional[Path]:
    """Walk up from ``start`` looking for ``saqr.json`` then ``saqr.toml``."""
    current = Path(start).expanduser().resolve()
    if current.is_file():
        current = current.parent
    for directory in [current, *current.parents]:
        for candidate in ("saqr.json", "saqr.toml"):
            if (directory / candidate).is_file():
                return directory / candidate
    return None


# --------------------------------------------------------------------------
# module system
# --------------------------------------------------------------------------

class ModuleSystem:
    """Registry + loader for built-in and user (``.saqr``) modules.

    Parameters
    ----------
    search_paths:
        Directories searched, in order, for ``<name>.saqr`` user modules.
        Dotted/slashed names (``"pkg.util"`` / ``"pkg/util"``) map to nested
        paths.  The bundled ``stdlib/*.saqr`` directory (sibling of ``src/``)
        is appended automatically when it exists, so the Saqr-written
        libraries (``mathx``-style helpers in ``arrays.saqr`` etc. -- loaded
        by file stem) are importable too.
    executor:
        ``executor(source, namespace, module_name)`` runs a user module's
        source into its namespace.  Supplied by the interpreter builder.
    include_stdlib_dir:
        Set False to keep the search paths exactly as given (tests).
    """

    def __init__(self, search_paths: Optional[Sequence[PathLike]] = None,
                 executor: Optional[Executor] = None,
                 include_stdlib_dir: bool = True) -> None:
        self.search_paths: List[Path] = [Path(p).expanduser() for p in (search_paths or [])]
        if include_stdlib_dir:
            bundled = Path(__file__).resolve().parents[2] / "stdlib"
            if bundled.is_dir() and bundled not in self.search_paths:
                self.search_paths.append(bundled)
        self.executor = executor
        self.cache: Dict[str, Dict[str, Any]] = {}
        self._loading: List[str] = []          # stack, for cycle detection
        self._executed: set = set()            # user modules already run

    # -- introspection ----------------------------------------------------

    def available(self) -> List[str]:
        """Built-in module names plus discoverable user module stems."""
        names = set(MODULES)
        for directory in self.search_paths:
            if directory.is_dir():
                names.update(p.stem for p in directory.glob("*.saqr"))
        return sorted(names)

    def is_builtin(self, name: str) -> bool:
        return name in MODULES

    def find_user_module(self, name: str) -> Optional[Path]:
        relative = Path(*re.split(r"[./]", name)).with_suffix(".saqr")
        for directory in self.search_paths:
            candidate = directory / relative
            if candidate.is_file():
                return candidate.resolve()
        return None

    # -- loading ------------------------------------------------------------

    def load_module(self, name: str) -> Dict[str, Any]:
        """Return the namespace dict for ``name`` (built-in or user module).

        Raises :class:`ModuleNotFound` or :class:`CircularImportError`.
        Repeated loads return the identical cached dict.
        """
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ModuleNotFound(f"invalid module name: {name!r}")
        if name in self._loading:
            cycle = self._loading[self._loading.index(name):] + [name]
            raise CircularImportError(
                "circular import detected: " + " -> ".join(cycle))
        if name in MODULES:
            return MODULES[name]
        if name in self.cache:
            namespace = self.cache[name]
            self._maybe_execute(name, namespace)
            return namespace

        path = self.find_user_module(name)
        if path is None:
            searched = ", ".join(str(p) for p in self.search_paths) or "(no search paths)"
            raise ModuleNotFound(
                f"module {name!r} not found; built-ins: {', '.join(module_names())}; "
                f"searched: {searched}")

        namespace: Dict[str, Any] = {
            "__name__": name,
            "__path__": str(path),
            "__source__": path.read_text(encoding="utf-8"),
        }
        register_all(namespace)   # built-ins visible inside the user module
        namespace["__name__"] = name
        # Cache before executing so a (non-circular) re-entrant import of a
        # *different* module that imports back gets the cycle error above,
        # and evict on failure so the load can be retried after a fix.
        self.cache[name] = namespace
        try:
            self._maybe_execute(name, namespace)
        except BaseException:
            self.cache.pop(name, None)
            self._executed.discard(name)
            raise
        return namespace

    def _maybe_execute(self, name: str, namespace: Dict[str, Any]) -> None:
        if self.executor is None or name in self._executed:
            return
        self._loading.append(name)
        try:
            self.executor(namespace["__source__"], namespace, name)
        finally:
            self._loading.remove(name)
        self._executed.add(name)

    def import_into(self, env: Dict[str, Any], name: str,
                    alias: Optional[str] = None) -> Dict[str, Any]:
        """``import "name";`` semantics: bind the namespace into ``env``."""
        namespace = self.load_module(name)
        env[alias or name.split(".")[-1].split("/")[-1]] = namespace
        return namespace

    def register_all(self, env: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Insert all built-ins into ``env`` (see ``stdlib.register_all``)
        and add an ``import_module`` helper bound to this system, so Saqr
        code / the interpreter can resolve user modules dynamically."""
        register_all(env, **kwargs)
        env["import_module"] = self.load_module
        return env

    def clear_cache(self) -> None:
        self.cache.clear()
        self._executed.clear()
        self._loading.clear()


# --------------------------------------------------------------------------
# shared default system (module-level convenience API)
# --------------------------------------------------------------------------

_default_system: Optional[ModuleSystem] = None


def default_system() -> ModuleSystem:
    global _default_system
    if _default_system is None:
        _default_system = ModuleSystem()
    return _default_system


def reset_default_system(search_paths: Optional[Sequence[PathLike]] = None,
                         executor: Optional[Executor] = None) -> ModuleSystem:
    """Replace the shared system (interpreter startup / tests)."""
    global _default_system
    _default_system = ModuleSystem(search_paths=search_paths, executor=executor)
    return _default_system


def load_module(name: str) -> Dict[str, Any]:
    """Load ``name`` through the shared default :class:`ModuleSystem`."""
    return default_system().load_module(name)
