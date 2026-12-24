"""Runtime values for the Saqr educational compiler/interpreter lab.

This module defines every value type the tree-walking interpreter can
manipulate, together with the small helper functions that give Saqr its
semantics: truthiness, stringification, type names and structural
equality.

Value mapping (Saqr -> Python):

==================  =====================================================
Saqr                Python representation
==================  =====================================================
``null``            ``None``
``true``/``false``  ``bool``
integer             ``int`` (never ``bool`` -- see :func:`is_number`)
float               ``float``
string              ``str``
array               ``list``
map                 ``dict`` (keys: string / number / bool / null)
function            :class:`SaqrFunction` (a closure)
builtin             :class:`BuiltinFunction`
bound method        :class:`BoundMethod`
class               :class:`SaqrClass`
instance            :class:`SaqrInstance`
==================  =====================================================

The interpreter (``saqr.interpreter``) is the only intended consumer,
but the helpers here are deliberately free of interpreter state so they
can be unit-tested and reused by a future compiler/VM backend.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SaqrError(Exception):
    """Base class for every error raised by Saqr code.

    ``line`` is the 1-based source line that caused the error when it is
    known, otherwise ``None``.  The string form prefixes the message
    with ``[line N]`` so CLI users see where things went wrong.
    """

    def __init__(self, message: str, line: Optional[int] = None) -> None:
        super().__init__(message)
        self.message = message
        self.line = line

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.line is not None:
            return "[line %d] %s" % (self.line, self.message)
        return self.message


class SaqrRuntimeError(SaqrError):
    """A runtime error in Saqr code (type error, undefined name, ...)."""


class SaqrSyntaxError(SaqrError):
    """A syntax error detected while parsing Saqr source."""


class StepLimitExceeded(SaqrRuntimeError):
    """Raised when the interpreter's configured step limit is exceeded."""


# ---------------------------------------------------------------------------
# Callable values
# ---------------------------------------------------------------------------


class SaqrFunction:
    """A user-defined Saqr function together with its captured scope.

    ``declaration`` is the AST node (whatever shape the parser produces);
    the interpreter extracts parameter names and the body from it at call
    time.  ``closure`` is the environment in effect where the function
    was *defined* -- captured by reference, so later assignments to
    captured variables are visible inside the function and vice versa.

    ``is_initializer`` marks ``init`` methods: calling one returns the
    instance (``self``) regardless of any explicit ``return`` value.
    """

    __slots__ = ("name", "declaration", "closure", "is_initializer")

    def __init__(
        self,
        name: Optional[str],
        declaration: Any,
        closure: Any,
        is_initializer: bool = False,
    ) -> None:
        self.name = name or "<anonymous>"
        self.declaration = declaration
        self.closure = closure
        self.is_initializer = is_initializer

    @property
    def arity(self) -> Optional[int]:
        """Number of declared parameters, if it can be determined."""
        params = getattr(self.declaration, "params", None)
        if params is None:
            params = getattr(self.declaration, "parameters", None)
        if params is None:
            return None
        return len(params)

    def __repr__(self) -> str:
        return "<fn %s>" % self.name


class BuiltinFunction:
    """A function implemented in Python and exposed to Saqr code.

    The wrapped callable receives ``(interpreter, args, line)`` and
    returns a Saqr value.  ``min_arity``/``max_arity`` (``None`` meaning
    unbounded) are checked by the interpreter before the call so arity
    errors get consistent messages and line numbers.
    """

    __slots__ = ("name", "func", "min_arity", "max_arity")

    def __init__(
        self,
        name: str,
        func: Callable[..., Any],
        min_arity: int = 0,
        max_arity: Optional[int] = None,
    ) -> None:
        self.name = name
        self.func = func
        self.min_arity = min_arity
        self.max_arity = max_arity

    def check_arity(self, count: int, line: Optional[int] = None) -> None:
        if count < self.min_arity:
            raise SaqrRuntimeError(
                "%s() expects at least %d argument(s), got %d"
                % (self.name, self.min_arity, count),
                line,
            )
        if self.max_arity is not None and count > self.max_arity:
            raise SaqrRuntimeError(
                "%s() expects at most %d argument(s), got %d"
                % (self.name, self.max_arity, count),
                line,
            )

    def __repr__(self) -> str:
        return "<builtin fn %s>" % self.name


class BoundMethod:
    """A method bound to a receiver (instance, array, string or map).

    For user-defined methods ``function`` is a :class:`SaqrFunction` and
    the interpreter prepends ``receiver`` as ``self`` when the method
    declares a leading ``self`` parameter.  For builtin methods (e.g.
    ``"abc".upper``) ``function`` is a :class:`BuiltinFunction` whose
    wrapped callable already closes over the receiver.
    """

    __slots__ = ("receiver", "function")

    def __init__(self, receiver: Any, function: Any) -> None:
        self.receiver = receiver
        self.function = function

    @property
    def name(self) -> str:
        return getattr(self.function, "name", "<method>")

    def __repr__(self) -> str:
        return "<bound method %s>" % self.name


# ---------------------------------------------------------------------------
# Classes and instances
# ---------------------------------------------------------------------------


class SaqrClass:
    """A Saqr class: a name, an optional superclass and a method table.

    Classes are callable: calling one creates an instance and runs the
    ``init`` method (if any) with the call arguments.
    """

    __slots__ = ("name", "superclass", "methods")

    def __init__(
        self,
        name: str,
        superclass: Optional["SaqrClass"],
        methods: Dict[str, SaqrFunction],
    ) -> None:
        self.name = name
        self.superclass = superclass
        self.methods = dict(methods)

    def find_method(self, name: str) -> Optional[SaqrFunction]:
        """Look up ``name`` on this class, walking up the superclass chain."""
        klass: Optional[SaqrClass] = self
        while klass is not None:
            method = klass.methods.get(name)
            if method is not None:
                return method
            klass = klass.superclass
        return None

    def is_subclass_of(self, other: "SaqrClass") -> bool:
        klass: Optional[SaqrClass] = self
        while klass is not None:
            if klass is other:
                return True
            klass = klass.superclass
        return False

    def __repr__(self) -> str:
        return "<class %s>" % self.name


class SaqrInstance:
    """An instance of a :class:`SaqrClass` with its own field table."""

    __slots__ = ("klass", "fields")

    def __init__(self, klass: SaqrClass) -> None:
        self.klass = klass
        self.fields: Dict[str, Any] = {}

    def get_field(self, name: str) -> Any:
        """Return field ``name`` or a bound method of the same name.

        Fields shadow methods, matching the usual dynamic-language rule
        that instance data wins over class behaviour.
        """
        if name in self.fields:
            return self.fields[name]
        method = self.klass.find_method(name)
        if method is not None:
            return BoundMethod(self, method)
        raise KeyError(name)

    def set_field(self, name: str, value: Any) -> None:
        self.fields[name] = value

    def has_field(self, name: str) -> bool:
        return name in self.fields or self.klass.find_method(name) is not None

    def __repr__(self) -> str:
        return "<%s instance>" % self.klass.name


# ---------------------------------------------------------------------------
# Type predicates and names
# ---------------------------------------------------------------------------


def is_number(value: Any) -> bool:
    """True for Saqr numbers.  ``bool`` is *not* a number in Saqr."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_callable(value: Any) -> bool:
    return isinstance(value, (SaqrFunction, BuiltinFunction, BoundMethod, SaqrClass))


def type_name(value: Any) -> str:
    """The Saqr type name of ``value``, as returned by ``type()``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if is_integer(value):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "map"
    if isinstance(value, SaqrClass):
        return "class"
    if isinstance(value, SaqrInstance):
        return value.klass.name
    if is_callable(value):
        return "function"
    return type(value).__name__  # pragma: no cover - defensive


# ---------------------------------------------------------------------------
# Truthiness
# ---------------------------------------------------------------------------


def is_truthy(value: Any) -> bool:
    """Saqr truthiness.

    Falsy: ``false``, ``null``, ``0``, ``0.0``, ``""``, ``[]`` and
    ``{}``.  Everything else -- including ``"false"``, ``[0]`` and any
    function/class/instance -- is truthy.
    """
    if value is None or value is False:
        return False
    if is_number(value):
        return value != 0 and not (isinstance(value, float) and math.isnan(value))
    if isinstance(value, (str, list, dict)):
        return len(value) > 0
    return True


# ---------------------------------------------------------------------------
# Stringification
# ---------------------------------------------------------------------------


def stringify(value: Any, _seen: Optional[set] = None) -> str:
    """Convert a Saqr value to its display string (used by ``print``/``str``).

    Strings print as themselves at the top level but are quoted inside
    arrays/maps so ``print(["a", 1])`` reads as ``["a", 1]``.  Cyclic
    structures render the repeated part as ``[...]`` / ``{...}`` instead
    of recursing forever.
    """
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if is_integer(value):
        return str(value)
    if isinstance(value, float):
        return _stringify_float(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        seen = _seen if _seen is not None else set()
        if id(value) in seen:
            return "[...]"
        seen.add(id(value))
        try:
            inner = ", ".join(_stringify_nested(item, seen) for item in value)
        finally:
            seen.discard(id(value))
        return "[%s]" % inner
    if isinstance(value, dict):
        seen = _seen if _seen is not None else set()
        if id(value) in seen:
            return "{...}"
        seen.add(id(value))
        try:
            inner = ", ".join(
                "%s: %s" % (_stringify_nested(k, seen), _stringify_nested(v, seen))
                for k, v in value.items()
            )
        finally:
            seen.discard(id(value))
        return "{%s}" % inner
    if isinstance(value, SaqrInstance):
        # A user-defined str()/to_string() method is honoured by the
        # interpreter before it ever gets here; this is the fallback.
        return "<%s instance>" % value.klass.name
    if isinstance(value, SaqrClass):
        return "<class %s>" % value.name
    if isinstance(value, (SaqrFunction, BuiltinFunction, BoundMethod)):
        return "<fn %s>" % value.name
    return str(value)  # pragma: no cover - defensive


def _stringify_nested(value: Any, seen: set) -> str:
    if isinstance(value, str):
        return '"%s"' % value.replace("\\", "\\\\").replace('"', '\\"')
    return stringify(value, seen)


def _stringify_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if value == int(value) and abs(value) < 1e16:
        # 3.0 prints as "3.0" so floats stay visibly floats.
        return "%.1f" % value
    return repr(value)


# ---------------------------------------------------------------------------
# Equality
# ---------------------------------------------------------------------------


def values_equal(left: Any, right: Any) -> bool:
    """Structural equality for Saqr's ``==`` operator.

    Numbers compare across int/float (``1 == 1.0``) but booleans are
    distinct from numbers (``true == 1`` is ``false``).  Arrays and
    maps compare element-wise; functions, classes and instances compare
    by identity.  Cyclic structures are handled coinductively: a pair
    already being compared is assumed equal.
    """
    return _values_equal(left, right, set())


def _values_equal(left: Any, right: Any, seen: set) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if is_number(left) and is_number(right):
        return left == right
    if type(left) is not type(right):
        # None/str/list/dict vs anything else, and int vs float was
        # handled above.  Instances of different classes land here too
        # only if the Python types differ, which they do not -- the
        # identity check below covers them.
        if left is None or right is None:
            return left is right
        if isinstance(left, (str, list, dict)) or isinstance(right, (str, list, dict)):
            return False
    if isinstance(left, list):
        if len(left) != len(right):
            return False
        pair = (id(left), id(right))
        if pair in seen:
            return True
        seen.add(pair)
        return all(_values_equal(a, b, seen) for a, b in zip(left, right))
    if isinstance(left, dict):
        if len(left) != len(right):
            return False
        pair = (id(left), id(right))
        if pair in seen:
            return True
        seen.add(pair)
        for key, value in left.items():
            if key not in right:
                return False
            if not _values_equal(value, right[key], seen):
                return False
        return True
    return left is right or left == right


def hashable_key(value: Any, line: Optional[int] = None) -> Any:
    """Validate ``value`` as a map key / index key and return it.

    Only strings, numbers, booleans and null may key a map; arrays,
    maps, functions and instances raise a runtime error.
    """
    if value is None or isinstance(value, (str, bool)) or is_number(value):
        return value
    raise SaqrRuntimeError(
        "unhashable type: %s cannot be used as a map key" % type_name(value), line
    )


__all__ = [
    "SaqrError",
    "SaqrRuntimeError",
    "SaqrSyntaxError",
    "StepLimitExceeded",
    "SaqrFunction",
    "BuiltinFunction",
    "BoundMethod",
    "SaqrClass",
    "SaqrInstance",
    "is_number",
    "is_integer",
    "is_callable",
    "type_name",
    "is_truthy",
    "stringify",
    "values_equal",
    "hashable_key",
]
