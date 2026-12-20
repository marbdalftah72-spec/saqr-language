"""Saqr standard library (Python side).

Builder 6/8 ownership: this file, ``modules.py``, ``stdlib/*.saqr`` and the
stdlib/module tests.

Design contract for the interpreter / VM builders (3/4)
--------------------------------------------------------
* ``MODULES`` is the registry: ``dict[str, dict[str, object]]`` mapping a
  module name (``"math"``, ``"io"``, ...) to its namespace dict.  A Saqr
  statement ``import "math";`` should bind the name ``math`` in the current
  environment to ``load_module("math")`` (see :mod:`saqr.modules`), after
  which ``math.sqrt(2)`` is a plain dict lookup + call.
* ``register_all(env)`` inserts every module namespace into ``env`` under its
  module name and returns ``env``.  Optional keyword arguments let the host
  sandbox ``io``, inject CLI ``args`` / environment variables for ``os`` and
  seed ``random`` deterministically.
* Every exported function is a plain Python callable accepting and returning
  Saqr values: ``None`` (nil), ``bool``, ``int``/``float`` (numbers), ``str``,
  ``list`` (arrays), ``dict`` (maps) and callables (closures / Saqr fns, which
  the interpreter represents as Python callables).  No wrapper types leak out.
* Errors raise :class:`SaqrStdlibError` (a ``RuntimeError``) with a message
  naming the module and function, except ``testing.assert_*`` which raise
  ``AssertionError`` so Saqr test programs fail loudly, and ``io`` sandbox
  escapes which raise :class:`SaqrSandboxError` (a ``PermissionError``).

Modules: math, strings, arrays, io, time, random, json, os, testing.
"""

from __future__ import annotations

import json as _json
import math as _math
import os as _os
import random as _random
import sys as _sys
import time as _time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "MODULES",
    "SaqrStdlibError",
    "SaqrSandboxError",
    "register_all",
    "module_names",
    "make_io",
    "make_os",
    "make_random",
    "make_testing",
]


class SaqrStdlibError(RuntimeError):
    """Raised for bad arguments / domain errors inside the stdlib."""


class SaqrSandboxError(PermissionError):
    """Raised when an ``io`` path escapes its sandbox root."""


# --------------------------------------------------------------------------
# argument helpers
# --------------------------------------------------------------------------

def _num(mod: str, fn: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SaqrStdlibError(f"{mod}.{fn}: expected number, got {type(value).__name__}")
    return float(value)


def _int(mod: str, fn: str, value: Any) -> int:
    if isinstance(value, bool):
        raise SaqrStdlibError(f"{mod}.{fn}: expected integer, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise SaqrStdlibError(f"{mod}.{fn}: expected integer, got {value!r}")


def _str(mod: str, fn: str, value: Any) -> str:
    if not isinstance(value, str):
        raise SaqrStdlibError(f"{mod}.{fn}: expected string, got {type(value).__name__}")
    return value


def _list(mod: str, fn: str, value: Any) -> list:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise SaqrStdlibError(f"{mod}.{fn}: expected array, got {type(value).__name__}")
    return list(value)


def _callable(mod: str, fn: str, value: Any) -> Callable:
    if not callable(value):
        raise SaqrStdlibError(f"{mod}.{fn}: expected function, got {type(value).__name__}")
    return value


# --------------------------------------------------------------------------
# math
# --------------------------------------------------------------------------

def _math_sqrt(x: Any) -> float:
    x = _num("math", "sqrt", x)
    if x < 0:
        raise SaqrStdlibError("math.sqrt: negative argument")
    return _math.sqrt(x)


def _math_pow(base: Any, exp: Any) -> float:
    base, exp = _num("math", "pow", base), _num("math", "pow", exp)
    try:
        return float(base ** exp)
    except (OverflowError, ZeroDivisionError) as exc:
        raise SaqrStdlibError(f"math.pow: {exc}") from exc


def _math_log(x: Any, base: Any = None) -> float:
    x = _num("math", "log", x)
    if x <= 0:
        raise SaqrStdlibError("math.log: argument must be positive")
    if base is None:
        return _math.log(x)
    base = _num("math", "log", base)
    if base <= 0 or base == 1:
        raise SaqrStdlibError("math.log: base must be positive and != 1")
    return _math.log(x, base)


def _math_gcd(a: Any, b: Any) -> int:
    return _math.gcd(_int("math", "gcd", a), _int("math", "gcd", b))


def _math_lcm(a: Any, b: Any) -> int:
    a, b = _int("math", "lcm", a), _int("math", "lcm", b)
    if a == 0 or b == 0:
        return 0
    return abs(a * b) // _math.gcd(a, b)


def _math_clamp(x: Any, lo: Any, hi: Any) -> float:
    x, lo, hi = (_num("math", "clamp", v) for v in (x, lo, hi))
    if lo > hi:
        raise SaqrStdlibError("math.clamp: lo > hi")
    return max(lo, min(hi, x))


def _math_min(*args: Any) -> float:
    vals = _flatten_nums("math", "min", args)
    return min(vals)


def _math_max(*args: Any) -> float:
    vals = _flatten_nums("math", "max", args)
    return max(vals)


def _flatten_nums(mod: str, fn: str, args: Sequence[Any]) -> List[float]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = tuple(args[0])
    if not args:
        raise SaqrStdlibError(f"{mod}.{fn}: expected at least one argument")
    return [_num(mod, fn, a) for a in args]


def _unary(name: str, func: Callable[[float], float]) -> Callable[[Any], float]:
    def wrapper(x: Any) -> float:
        try:
            return float(func(_num("math", name, x)))
        except ValueError as exc:
            raise SaqrStdlibError(f"math.{name}: {exc}") from exc

    wrapper.__name__ = name
    return wrapper


MATH: Dict[str, Any] = {
    "pi": _math.pi,
    "e": _math.e,
    "tau": _math.tau,
    "inf": _math.inf,
    "sqrt": _math_sqrt,
    "floor": lambda x: _math.floor(_num("math", "floor", x)),
    "ceil": lambda x: _math.ceil(_num("math", "ceil", x)),
    "round": lambda x, ndigits=0: round(_num("math", "round", x), _int("math", "round", ndigits)),
    "pow": _math_pow,
    "sin": _unary("sin", _math.sin),
    "cos": _unary("cos", _math.cos),
    "tan": _unary("tan", _math.tan),
    "asin": _unary("asin", _math.asin),
    "acos": _unary("acos", _math.acos),
    "atan": _unary("atan", _math.atan),
    "atan2": lambda y, x: _math.atan2(_num("math", "atan2", y), _num("math", "atan2", x)),
    "log": _math_log,
    "log2": lambda x: _math_log(x, 2),
    "log10": lambda x: _math_log(x, 10),
    "exp": _unary("exp", _math.exp),
    "abs": lambda x: abs(_num("math", "abs", x)),
    "gcd": _math_gcd,
    "lcm": _math_lcm,
    "clamp": _math_clamp,
    "min": _math_min,
    "max": _math_max,
    "is_nan": lambda x: _math.isnan(_num("math", "is_nan", x)),
    "is_inf": lambda x: _math.isinf(_num("math", "is_inf", x)),
    "hypot": lambda x, y: _math.hypot(_num("math", "hypot", x), _num("math", "hypot", y)),
    "degrees": _unary("degrees", _math.degrees),
    "radians": _unary("radians", _math.radians),
    "factorial": lambda n: _math.factorial(_nonneg_int("math", "factorial", n)),
}


def _nonneg_int(mod: str, fn: str, value: Any) -> int:
    n = _int(mod, fn, value)
    if n < 0:
        raise SaqrStdlibError(f"{mod}.{fn}: negative argument")
    return n


# --------------------------------------------------------------------------
# strings
# --------------------------------------------------------------------------

def _str_split(s: Any, sep: Any = None) -> List[str]:
    s = _str("strings", "split", s)
    if sep is None:
        return s.split()
    sep = _str("strings", "split", sep)
    if sep == "":
        raise SaqrStdlibError("strings.split: empty separator")
    return s.split(sep)


def _str_join(parts: Any, sep: Any = "") -> str:
    sep = _str("strings", "join", sep)
    items = _list("strings", "join", parts)
    return sep.join(_stringify(p) for p in items)


def _stringify(value: Any) -> str:
    """Saqr-flavoured string conversion used by join/format."""
    if value is None:
        return "nil"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    if isinstance(value, list):
        return "[" + ", ".join(_stringify(v) for v in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(f"{k}: {_stringify(v)}" for k, v in value.items())
        return "{" + inner + "}"
    return str(value)


def _str_replace(s: Any, old: Any, new: Any, count: Any = -1) -> str:
    s, old, new = (_str("strings", "replace", v) for v in (s, old, new))
    return s.replace(old, new, _int("strings", "replace", count))


def _str_index_of(s: Any, sub: Any) -> int:
    return _str("strings", "index_of", s).find(_str("strings", "index_of", sub))


def _str_repeat(s: Any, n: Any) -> str:
    return _str("strings", "repeat", s) * _nonneg_int("strings", "repeat", n)


def _str_pad(s: Any, width: Any, fill: Any = " ", side: str = "left") -> str:
    s = _str("strings", "pad", s)
    width = _nonneg_int("strings", "pad", width)
    fill = _str("strings", "pad", fill)
    if len(fill) != 1:
        raise SaqrStdlibError("strings.pad: fill must be a single character")
    return s.rjust(width, fill) if side == "left" else s.ljust(width, fill)


def _str_format(template: Any, *args: Any) -> str:
    """``strings.format("{} + {} = {}", 1, 2, 3)``; ``{{``/``}}`` escape."""
    template = _str("strings", "format", template)
    out: List[str] = []
    i, argi = 0, 0
    while i < len(template):
        ch = template[i]
        if template.startswith("{{", i):
            out.append("{"); i += 2
        elif template.startswith("}}", i):
            out.append("}"); i += 2
        elif template.startswith("{}", i):
            if argi >= len(args):
                raise SaqrStdlibError("strings.format: not enough arguments")
            out.append(_stringify(args[argi])); argi += 1; i += 2
        else:
            out.append(ch); i += 1
    if argi < len(args):
        raise SaqrStdlibError("strings.format: too many arguments")
    return "".join(out)


STRINGS: Dict[str, Any] = {
    "upper": lambda s: _str("strings", "upper", s).upper(),
    "lower": lambda s: _str("strings", "lower", s).lower(),
    "trim": lambda s: _str("strings", "trim", s).strip(),
    "trim_left": lambda s: _str("strings", "trim_left", s).lstrip(),
    "trim_right": lambda s: _str("strings", "trim_right", s).rstrip(),
    "split": _str_split,
    "join": _str_join,
    "replace": _str_replace,
    "contains": lambda s, sub: _str("strings", "contains", sub) in _str("strings", "contains", s),
    "starts_with": lambda s, p: _str("strings", "starts_with", s).startswith(_str("strings", "starts_with", p)),
    "ends_with": lambda s, p: _str("strings", "ends_with", s).endswith(_str("strings", "ends_with", p)),
    "length": lambda s: len(_str("strings", "length", s)),
    "index_of": _str_index_of,
    "repeat": _str_repeat,
    "reverse": lambda s: _str("strings", "reverse", s)[::-1],
    "pad_left": lambda s, w, fill=" ": _str_pad(s, w, fill, "left"),
    "pad_right": lambda s, w, fill=" ": _str_pad(s, w, fill, "right"),
    "format": _str_format,
    "to_string": _stringify,
    "chars": lambda s: list(_str("strings", "chars", s)),
    "is_empty": lambda s: _str("strings", "is_empty", s) == "",
    "capitalize": lambda s: _str("strings", "capitalize", s).capitalize(),
    "title": lambda s: _str("strings", "title", s).title(),
}


# --------------------------------------------------------------------------
# arrays
# --------------------------------------------------------------------------

def _arr_map(arr: Any, fn: Any) -> list:
    fn = _callable("arrays", "map", fn)
    return [fn(x) for x in _list("arrays", "map", arr)]


def _arr_filter(arr: Any, fn: Any) -> list:
    fn = _callable("arrays", "filter", fn)
    return [x for x in _list("arrays", "filter", arr) if fn(x)]


def _arr_reduce(arr: Any, fn: Any, init: Any = None, _has_init: bool = False) -> Any:
    fn = _callable("arrays", "reduce", fn)
    items = _list("arrays", "reduce", arr)
    if not items and not _has_init:
        raise SaqrStdlibError("arrays.reduce: empty array with no initial value")
    if _has_init:
        acc, rest = init, items
    else:
        acc, rest = items[0], items[1:]
    for x in rest:
        acc = fn(acc, x)
    return acc


def _arr_sort(arr: Any, key_fn: Any = None, reverse: Any = False) -> list:
    items = _list("arrays", "sort", arr)
    if key_fn is not None:
        key_fn = _callable("arrays", "sort", key_fn)
    try:
        return sorted(items, key=key_fn, reverse=bool(reverse))
    except TypeError as exc:
        raise SaqrStdlibError(f"arrays.sort: incomparable elements ({exc})") from exc


def _arr_slice(arr: Any, start: Any = 0, end: Any = None) -> list:
    items = _list("arrays", "slice", arr)
    start = _int("arrays", "slice", start)
    end = None if end is None else _int("arrays", "slice", end)
    return items[start:end]


def _arr_zip(*arrs: Any) -> List[list]:
    if not arrs:
        raise SaqrStdlibError("arrays.zip: expected at least one array")
    lists = [_list("arrays", "zip", a) for a in arrs]
    return [list(row) for row in zip(*lists)]


def _arr_enumerate(arr: Any, start: Any = 0) -> List[list]:
    start = _int("arrays", "enumerate", start)
    return [[i, x] for i, x in enumerate(_list("arrays", "enumerate", arr), start)]


def _arr_range(*args: Any) -> List[int]:
    if not 1 <= len(args) <= 3:
        raise SaqrStdlibError("arrays.range: expected range(stop) or range(start, stop[, step])")
    nums = [_int("arrays", "range", a) for a in args]
    if len(nums) == 3 and nums[2] == 0:
        raise SaqrStdlibError("arrays.range: step must not be zero")
    return list(range(*nums))


def _arr_sum(arr: Any) -> float:
    total: float = 0
    for x in _list("arrays", "sum", arr):
        total += _num("arrays", "sum", x)
    return total


def _arr_flatten(arr: Any) -> list:
    out: list = []
    for x in _list("arrays", "flatten", arr):
        if isinstance(x, (list, tuple)):
            out.extend(x)
        else:
            out.append(x)
    return out


def _arr_unique(arr: Any) -> list:
    out: list = []
    for x in _list("arrays", "unique", arr):
        if x not in out:
            out.append(x)
    return out


def _arr_chunk(arr: Any, size: Any) -> List[list]:
    size = _int("arrays", "chunk", size)
    if size <= 0:
        raise SaqrStdlibError("arrays.chunk: size must be positive")
    items = _list("arrays", "chunk", arr)
    return [items[i:i + size] for i in range(0, len(items), size)]


def _arr_find(arr: Any, fn: Any) -> Any:
    fn = _callable("arrays", "find", fn)
    for x in _list("arrays", "find", arr):
        if fn(x):
            return x
    return None


def _arr_any_all(name: str, arr: Any, fn: Any = None) -> bool:
    items = _list("arrays", name, arr)
    if fn is None:
        return any(items) if name == "any" else all(items)
    fn = _callable("arrays", name, fn)
    return any(fn(x) for x in items) if name == "any" else all(fn(x) for x in items)


ARRAYS: Dict[str, Any] = {
    "map": _arr_map,
    "filter": _arr_filter,
    # reduce(arr, fn) and reduce(arr, fn, init): distinguish "no init" from
    # an explicit nil init by arity.
    "reduce": lambda arr, fn, *rest: _arr_reduce(
        arr, fn, rest[0] if rest else None, _has_init=bool(rest)),
    "sort": _arr_sort,
    "reverse": lambda arr: list(reversed(_list("arrays", "reverse", arr))),
    "slice": _arr_slice,
    "zip": _arr_zip,
    "enumerate": _arr_enumerate,
    "range": _arr_range,
    "length": lambda arr: len(_list("arrays", "length", arr)),
    "sum": _arr_sum,
    "min": lambda arr: min(_flatten_nums("arrays", "min", (_list("arrays", "min", arr),))),
    "max": lambda arr: max(_flatten_nums("arrays", "max", (_list("arrays", "max", arr),))),
    "contains": lambda arr, x: x in _list("arrays", "contains", arr),
    "index_of": lambda arr, x: (_list("arrays", "index_of", arr).index(x)
                                if x in _list("arrays", "index_of", arr) else -1),
    "flatten": _arr_flatten,
    "unique": _arr_unique,
    "chunk": _arr_chunk,
    "find": _arr_find,
    "any": lambda arr, fn=None: _arr_any_all("any", arr, fn),
    "all": lambda arr, fn=None: _arr_any_all("all", arr, fn),
    "push": lambda arr, x: _list("arrays", "push", arr) + [x],
    "concat": lambda a, b: _list("arrays", "concat", a) + _list("arrays", "concat", b),
    "first": lambda arr: (_list("arrays", "first", arr) or [None])[0],
    "last": lambda arr: (_list("arrays", "last", arr) or [None])[-1],
    "join": _str_join,
}


# --------------------------------------------------------------------------
# io (sandboxed)
# --------------------------------------------------------------------------

def make_io(root: Any = None) -> Dict[str, Any]:
    """Build an ``io`` namespace confined to ``root`` (default: cwd).

    Every path argument is resolved against ``root``; absolute paths and
    ``..`` escapes that land outside ``root`` raise :class:`SaqrSandboxError`.
    Symlinks are resolved before the check, so a symlink inside the sandbox
    cannot be used to read or write outside it.
    """
    root_path = Path(root).expanduser().resolve() if root is not None else Path.cwd().resolve()

    def resolve(fn: str, path: Any) -> Path:
        path = _str("io", fn, path)
        if path == "":
            raise SaqrStdlibError(f"io.{fn}: empty path")
        candidate = (root_path / path).resolve()
        if candidate != root_path and root_path not in candidate.parents:
            raise SaqrSandboxError(f"io.{fn}: path {path!r} escapes sandbox root {root_path}")
        return candidate

    def read_file(path: Any) -> str:
        target = resolve("read_file", path)
        if not target.is_file():
            raise SaqrStdlibError(f"io.read_file: no such file: {path!r}")
        return target.read_text(encoding="utf-8")

    def write_file(path: Any, content: Any) -> bool:
        target = resolve("write_file", path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(_stringify(content) if not isinstance(content, str) else content,
                          encoding="utf-8")
        return True

    def append_file(path: Any, content: Any) -> bool:
        target = resolve("append_file", path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = content if isinstance(content, str) else _stringify(content)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(text)
        return True

    def exists(path: Any) -> bool:
        return resolve("exists", path).exists()

    def lines(path: Any) -> List[str]:
        return read_file(path).splitlines()

    def list_dir(path: Any = ".") -> List[str]:
        target = resolve("list_dir", path)
        if not target.is_dir():
            raise SaqrStdlibError(f"io.list_dir: not a directory: {path!r}")
        return sorted(p.name for p in target.iterdir())

    def remove(path: Any) -> bool:
        target = resolve("remove", path)
        if target == root_path:
            raise SaqrSandboxError("io.remove: refusing to remove the sandbox root")
        if not target.exists():
            return False
        if target.is_dir():
            raise SaqrStdlibError(f"io.remove: {path!r} is a directory")
        target.unlink()
        return True

    def print_(value: Any = "") -> None:
        print(_stringify(value))

    return {
        "root": str(root_path),
        "read_file": read_file,
        "write_file": write_file,
        "append_file": append_file,
        "exists": exists,
        "lines": lines,
        "list_dir": list_dir,
        "remove": remove,
        "is_file": lambda p: resolve("is_file", p).is_file(),
        "is_dir": lambda p: resolve("is_dir", p).is_dir(),
        "print": print_,
    }


# --------------------------------------------------------------------------
# time
# --------------------------------------------------------------------------

_START = _time.monotonic()


def _sleep_ms(ms: Any) -> None:
    ms = _num("time", "sleep_ms", ms)
    if ms < 0:
        raise SaqrStdlibError("time.sleep_ms: negative duration")
    _time.sleep(ms / 1000.0)


TIME: Dict[str, Any] = {
    "now": lambda: _time.time(),                       # epoch seconds (float)
    "clock": lambda: _time.monotonic() - _START,      # seconds since start
    "sleep_ms": _sleep_ms,
    "sleep": lambda s: _sleep_ms(_num("time", "sleep", s) * 1000),
    "iso_now": lambda: _time.strftime("%Y-%m-%dT%H:%M:%S", _time.localtime()),
    "year": lambda: _time.localtime().tm_year,
    "month": lambda: _time.localtime().tm_mon,
    "day": lambda: _time.localtime().tm_mday,
}


# --------------------------------------------------------------------------
# random (deterministic per instance)
# --------------------------------------------------------------------------

def make_random(seed: Any = 0) -> Dict[str, Any]:
    """Build a ``random`` namespace with its own seeded RNG.

    Two namespaces built with the same seed produce identical sequences;
    ``seed(n)`` resets the sequence.  The default registry instance is seeded
    with 0 so Saqr programs are reproducible unless they reseed.
    """
    rng = _random.Random(seed)

    def seed_fn(n: Any) -> None:
        rng.seed(_int("random", "seed", n))

    def randint(a: Any, b: Any) -> int:
        a, b = _int("random", "randint", a), _int("random", "randint", b)
        if a > b:
            raise SaqrStdlibError("random.randint: lo > hi")
        return rng.randint(a, b)

    def choice(arr: Any) -> Any:
        items = _list("random", "choice", arr)
        if not items:
            raise SaqrStdlibError("random.choice: empty array")
        return rng.choice(items)

    def shuffle(arr: Any) -> list:
        items = _list("random", "shuffle", arr)
        rng.shuffle(items)
        return items

    def sample(arr: Any, k: Any) -> list:
        items = _list("random", "sample", arr)
        k = _nonneg_int("random", "sample", k)
        if k > len(items):
            raise SaqrStdlibError("random.sample: k larger than array")
        return rng.sample(items, k)

    return {
        "seed": seed_fn,
        "randint": randint,
        "random": lambda: rng.random(),                # float in [0, 1)
        "uniform": lambda a, b: rng.uniform(_num("random", "uniform", a),
                                            _num("random", "uniform", b)),
        "choice": choice,
        "shuffle": shuffle,
        "sample": sample,
        "bool": lambda: rng.random() < 0.5,
    }


# --------------------------------------------------------------------------
# json
# --------------------------------------------------------------------------

def _json_parse(text: Any) -> Any:
    text = _str("json", "parse", text)
    try:
        return _json.loads(text)
    except _json.JSONDecodeError as exc:
        raise SaqrStdlibError(f"json.parse: {exc}") from exc


def _json_stringify(value: Any, indent: Any = None) -> str:
    if indent is not None:
        indent = _nonneg_int("json", "stringify", indent)
    try:
        return _json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=True)
    except (TypeError, ValueError) as exc:
        raise SaqrStdlibError(f"json.stringify: {exc}") from exc


JSON: Dict[str, Any] = {
    "parse": _json_parse,
    "stringify": _json_stringify,
    "is_valid": lambda text: _json_is_valid(text),
}


def _json_is_valid(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    try:
        _json.loads(text)
        return True
    except _json.JSONDecodeError:
        return False


# --------------------------------------------------------------------------
# os-lite
# --------------------------------------------------------------------------

def make_os(args: Optional[Sequence[str]] = None,
            env: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """Build an ``os`` namespace.  ``args``/``env`` default to the host's."""
    argv = list(_sys.argv[1:] if args is None else args)
    environ = dict(_os.environ if env is None else env)

    def get(name: Any, default: Any = None) -> Any:
        return environ.get(_str("os", "get", name), default)

    return {
        "args": lambda: list(argv),
        "arg": lambda i, default=None: (argv[_int("os", "arg", i)]
                                        if -len(argv) <= _int("os", "arg", i) < len(argv)
                                        else default),
        "env": lambda: dict(environ),
        "get": get,
        "has_env": lambda name: _str("os", "has_env", name) in environ,
        "cwd": lambda: str(Path.cwd()),
        "platform": _sys.platform,
        "exit": lambda code=0: (_ for _ in ()).throw(SystemExit(_int("os", "exit", code))),
    }


# --------------------------------------------------------------------------
# testing
# --------------------------------------------------------------------------

def make_testing() -> Dict[str, Any]:
    """Build a ``testing`` namespace with its own assertion counter."""
    state = {"passed": 0}

    def ok() -> bool:
        state["passed"] += 1
        return True

    def assert_eq(actual: Any, expected: Any, message: Any = None) -> bool:
        if actual != expected:
            detail = f" ({message})" if message else ""
            raise AssertionError(
                f"assert_eq failed{detail}: expected {_stringify(expected)!r}, "
                f"got {_stringify(actual)!r}")
        return ok()

    def assert_true(value: Any, message: Any = None) -> bool:
        if not value:
            detail = f" ({message})" if message else ""
            raise AssertionError(f"assert_true failed{detail}: got {_stringify(value)!r}")
        return ok()

    def assert_false(value: Any, message: Any = None) -> bool:
        if value:
            detail = f" ({message})" if message else ""
            raise AssertionError(f"assert_false failed{detail}: got {_stringify(value)!r}")
        return ok()

    def assert_near(actual: Any, expected: Any, eps: Any = 1e-9) -> bool:
        a, e = _num("testing", "assert_near", actual), _num("testing", "assert_near", expected)
        if abs(a - e) > _num("testing", "assert_near", eps):
            raise AssertionError(f"assert_near failed: expected {e}, got {a}")
        return ok()

    def assert_raises(fn: Any) -> bool:
        fn = _callable("testing", "assert_raises", fn)
        try:
            fn()
        except Exception:
            return ok()
        raise AssertionError("assert_raises failed: no exception raised")

    return {
        "assert_eq": assert_eq,
        "assert_true": assert_true,
        "assert_false": assert_false,
        "assert_near": assert_near,
        "assert_raises": assert_raises,
        "count": lambda: state["passed"],
        "reset": lambda: state.update(passed=0) or True,
    }


# --------------------------------------------------------------------------
# registry
# --------------------------------------------------------------------------

MODULES: Dict[str, Dict[str, Any]] = {
    "math": MATH,
    "strings": STRINGS,
    "arrays": ARRAYS,
    "io": make_io(),
    "time": TIME,
    "random": make_random(0),
    "json": JSON,
    "os": make_os(),
    "testing": make_testing(),
}


def module_names() -> List[str]:
    """Sorted names of every built-in stdlib module."""
    return sorted(MODULES)


def register_all(env: Dict[str, Any], *, io_root: Any = None,
                 args: Optional[Sequence[str]] = None,
                 environ: Optional[Dict[str, str]] = None,
                 seed: Any = None) -> Dict[str, Any]:
    """Insert every stdlib module namespace into ``env`` and return ``env``.

    ``io_root`` re-sandboxes ``io``; ``args``/``environ`` feed ``os``;
    ``seed`` builds a fresh deterministic ``random``.  Without overrides the
    shared registry namespaces from :data:`MODULES` are inserted as-is, so
    ``env["math"] is MODULES["math"]``.
    """
    if not isinstance(env, dict):
        raise SaqrStdlibError("register_all: env must be a dict")
    for name, namespace in MODULES.items():
        env[name] = namespace
    if io_root is not None:
        env["io"] = make_io(io_root)
    if args is not None or environ is not None:
        env["os"] = make_os(args=args, env=environ)
    if seed is not None:
        env["random"] = make_random(seed)
    return env
