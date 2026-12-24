"""Semantic infrastructure for the Saqr educational compiler/interpreter lab.

This module is deliberately independent of the concrete AST classes
produced by :mod:`saqr.parser` / :mod:`saqr.ast_nodes` (owned by the
front-end builder).  Everything here works by *duck typing*: a node is
any object whose class name identifies its kind (``LetDecl``,
``Binary``, ...) and whose attributes follow the common spec, with a
handful of accepted aliases per field (``value`` / ``init`` /
``initializer`` and so on).  That keeps the type checker working even
if a field is renamed, and lets the unit tests build tiny stand-in
nodes without importing the parser at all.

Contents
--------
* :class:`Diagnostic` -- one severity/line/col/message/code record.
* :class:`SaqrType` -- the gradual type representation plus the
  compatibility / widening / join rules.
* :class:`Symbol`, :class:`Scope` -- lexical scope resolution.
* :class:`ClassInfo`, :class:`FunctionSignature` -- class field and
  method tables and callable signatures.
* AST access helpers (:func:`node_kind`, :func:`field`,
  :func:`node_position`, :func:`param_parts`, ...).
* Pure inference helpers for literals and binary/unary operators.
"""

from __future__ import annotations

from dataclasses import dataclass, field as _dc_field
from typing import Any, Iterable, Iterator, Optional

__all__ = [
    "Diagnostic",
    "SaqrType",
    "ANY", "UNKNOWN", "INT", "FLOAT", "STRING", "BOOL", "NULL",
    "VOID", "ARRAY", "MAP", "FUNCTION", "MODULE",
    "PRIMITIVE_TYPES",
    "parse_type_annotation",
    "is_compatible",
    "join_types",
    "widen",
    "literal_type",
    "binary_result_type",
    "unary_result_type",
    "Symbol",
    "Scope",
    "FunctionSignature",
    "ClassInfo",
    "node_kind",
    "field",
    "node_position",
    "name_of",
    "param_parts",
    "annotation_of",
    "statements_of",
    "is_constant",
    "constant_value",
]


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

SEVERITIES = ("error", "warning", "info")


@dataclass
class Diagnostic:
    """A single semantic diagnostic.

    ``severity`` is one of ``"error"``, ``"warning"`` or ``"info"``;
    ``line``/``col`` are 1-based (0 when unknown); ``code`` is a stable
    machine-readable tag such as ``"undefined-variable"`` so callers
    (and tests) never have to match on message text alone.
    """

    severity: str
    line: int
    col: int
    message: str
    code: str = ""

    # ``column`` alias: the front-end errors module spells it that way.
    @property
    def column(self) -> int:
        return self.col

    @property
    def is_error(self) -> bool:
        return self.severity == "error"

    @property
    def is_warning(self) -> bool:
        return self.severity == "warning"

    def __str__(self) -> str:  # e.g. "3:5: error: undefined variable 'x'"
        where = f"{self.line}:{self.col}" if self.line else "?:?"
        return f"{where}: {self.severity}: {self.message}"


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SaqrType:
    """A gradual Saqr type.

    ``name`` is one of the primitives (``int``, ``float``, ``string``,
    ``bool``, ``array``, ``map``, ``any``, ``null``, ``void``,
    ``function``, ``module``, ``unknown``) or a class name.
    ``element`` is the array element hint / map value hint, ``key`` the
    map key hint, and ``params``/``returns`` describe function types.
    """

    name: str
    element: Optional["SaqrType"] = None
    key: Optional["SaqrType"] = None
    params: tuple = ()
    returns: Optional["SaqrType"] = None

    def __str__(self) -> str:
        if self.name == "array":
            return f"array<{self.element}>" if self.element else "array"
        if self.name == "map":
            if self.key or self.element:
                return f"map<{self.key or ANY}, {self.element or ANY}>"
            return "map"
        if self.name == "function":
            ps = ", ".join(str(p) for p in self.params)
            return f"fn({ps}) -> {self.returns or ANY}"
        return self.name

    @property
    def is_any(self) -> bool:
        return self.name in ("any", "unknown")

    @property
    def is_numeric(self) -> bool:
        return self.name in ("int", "float")

    @property
    def is_class(self) -> bool:
        return self.name not in PRIMITIVE_TYPES


ANY = SaqrType("any")
UNKNOWN = SaqrType("unknown")
INT = SaqrType("int")
FLOAT = SaqrType("float")
STRING = SaqrType("string")
BOOL = SaqrType("bool")
NULL = SaqrType("null")
VOID = SaqrType("void")
ARRAY = SaqrType("array")
MAP = SaqrType("map")
FUNCTION = SaqrType("function")
MODULE = SaqrType("module")

PRIMITIVE_TYPES = frozenset({
    "any", "unknown", "int", "float", "string", "bool", "null",
    "void", "array", "map", "function", "module",
})

# Annotation spellings accepted in source, mapped to canonical names.
_TYPE_ALIASES = {
    "int": "int", "integer": "int", "float": "float",
    "double": "float", "number": "float", "string": "string",
    "str": "string", "bool": "bool", "boolean": "bool",
    "array": "array", "list": "array", "map": "map", "dict": "map",
    "any": "any", "void": "void", "null": "null", "fn": "function",
    "function": "function",
}


def parse_type_annotation(annotation: Any) -> Optional[SaqrType]:
    """Turn an annotation into a :class:`SaqrType` (``None`` if absent).

    Accepts a plain string (``"int"``, ``"array<int>"``,
    ``"map<string, float>"``), an annotation AST node (anything with a
    ``name``/``type_name``/``value`` attribute), or an already-built
    :class:`SaqrType`.  Unknown names are treated as class names --
    the checker reports them separately if no such class exists.
    """
    if annotation is None:
        return None
    if isinstance(annotation, SaqrType):
        return annotation
    if not isinstance(annotation, str):
        # Annotation node from the parser: dig out its name, and any
        # generic arguments it may carry.
        name = field(annotation, "name", "type_name", "value", "kind")
        args = field(annotation, "args", "type_args", "params",
                     "element", "inner", default=None)
        if name is None:
            return ANY
        base = parse_type_annotation(str(name))
        if args:
            if not isinstance(args, (list, tuple)):
                args = [args]
            parsed = [parse_type_annotation(a) or ANY for a in args]
            if base.name == "array" and parsed:
                return SaqrType("array", element=parsed[0])
            if base.name == "map" and parsed:
                return SaqrType("map", key=parsed[0],
                                element=parsed[1] if len(parsed) > 1 else ANY)
        return base

    text = annotation.strip()
    if not text:
        return None
    if text.endswith("[]"):  # int[] spelling
        inner = parse_type_annotation(text[:-2]) or ANY
        return SaqrType("array", element=inner)
    if "<" in text and text.endswith(">"):
        head, _, rest = text.partition("<")
        inner = rest[:-1]
        parts = _split_top_level(inner)
        base = _TYPE_ALIASES.get(head.strip().lower(), head.strip())
        parsed = [parse_type_annotation(p) or ANY for p in parts]
        if base == "array":
            return SaqrType("array", element=parsed[0] if parsed else ANY)
        if base == "map":
            return SaqrType("map",
                            key=parsed[0] if parsed else ANY,
                            element=parsed[1] if len(parsed) > 1 else ANY)
        return SaqrType(base)
    canonical = _TYPE_ALIASES.get(text.lower())
    if canonical:
        return SaqrType(canonical)
    return SaqrType(text)  # a class name, kept verbatim


def _split_top_level(text: str) -> list:
    """Split ``a, map<b, c>`` on commas that are not inside ``<>``."""
    parts, depth, current = [], 0, ""
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    if current.strip():
        parts.append(current.strip())
    return parts


def is_compatible(expected: Optional[SaqrType],
                  actual: Optional[SaqrType]) -> bool:
    """Gradual compatibility: can a value of ``actual`` flow into a
    slot annotated ``expected``?

    Rules: ``any``/``unknown`` on either side always passes; exact
    match passes; ``int`` widens to ``float``; ``null`` fits any
    non-primitive slot and ``any`` (but not ``int`` etc. -- a null
    where a number is promised is exactly what annotations catch);
    array/map hints are checked element-wise when both are known.
    """
    if expected is None or actual is None:
        return True
    if expected.is_any or actual.is_any:
        return True
    if expected.name == actual.name:
        if expected.name == "array":
            return is_compatible(expected.element, actual.element)
        if expected.name == "map":
            return (is_compatible(expected.key, actual.key)
                    and is_compatible(expected.element, actual.element))
        if expected.name == "function":
            return True  # arity is checked at call sites, not here
        return True
    if expected.name == "float" and actual.name == "int":
        return True  # int -> float widening
    if actual.name == "null" and expected.is_class:
        return True
    if expected.name == "array" and actual.name == "array":
        return True
    return False


def widen(a: SaqrType, b: SaqrType) -> SaqrType:
    """Numeric widening of two operand types."""
    if a.name == "float" or b.name == "float":
        return FLOAT
    if a.name == "int" and b.name == "int":
        return INT
    return ANY


def join_types(types: Iterable[SaqrType]) -> SaqrType:
    """Least upper bound of a set of types (array elements, map
    values, multiple return statements).  Mixed concrete types join
    to ``any``; ``int``+``float`` joins to ``float``; ``null`` is
    absorbed by any other type."""
    concrete = [t for t in types if t is not None and not t.is_any]
    if not concrete:
        return ANY
    non_null = [t for t in concrete if t.name != "null"]
    if non_null:
        concrete = non_null
    first = concrete[0]
    if all(t.name == first.name for t in concrete):
        if first.name == "array":
            return SaqrType("array", element=join_types(
                [t.element or ANY for t in concrete]))
        if first.name == "map":
            return SaqrType("map",
                            key=join_types([t.key or ANY for t in concrete]),
                            element=join_types(
                                [t.element or ANY for t in concrete]))
        return first
    if all(t.is_numeric for t in concrete):
        return FLOAT
    return ANY


def literal_type(value: Any) -> SaqrType:
    """Type of a Python value coming out of a ``Literal`` node.

    ``bool`` must be tested before ``int`` (it is a subclass).
    """
    if value is None:
        return NULL
    if isinstance(value, bool):
        return BOOL
    if isinstance(value, int):
        return INT
    if isinstance(value, float):
        return FLOAT
    if isinstance(value, str):
        return STRING
    if isinstance(value, (list, tuple)):
        return ARRAY
    if isinstance(value, dict):
        return MAP
    return ANY


_COMPARISON_OPS = {"<", ">", "<=", ">=", "==", "!=", "===", "!=="}
_LOGICAL_OPS = {"&&", "||", "and", "or"}
_ARITHMETIC_OPS = {"+", "-", "*", "/", "%", "**", "^"}


def binary_result_type(op: str, left: SaqrType,
                       right: SaqrType) -> tuple:
    """``(result_type, error_message_or_None)`` for a binary operator.

    Gradual: if either side is ``any`` the result is ``any`` (or the
    obvious boolean for comparisons) with no complaint.  Known-bad
    combinations (``"a" - 1``, ``true + 1``, ``[1] * 2``) produce an
    error message for the checker to report.
    """
    op = (op or "").strip()
    if op in _COMPARISON_OPS:
        if (not left.is_any and not right.is_any
                and left.name != right.name
                and not (left.is_numeric and right.is_numeric)
                and left.name != "null" and right.name != "null"
                and op in ("<", ">", "<=", ">=")):
            return BOOL, (f"cannot compare {left} with {right} "
                          f"using '{op}'")
        return BOOL, None
    if op in _LOGICAL_OPS:
        for side in (left, right):
            if not side.is_any and side.name != "bool":
                return BOOL, (f"operand of '{op}' should be bool, "
                              f"got {side}")
        return BOOL, None
    if op == "+":
        if left.name == "string" or right.name == "string":
            other = right if left.name == "string" else left
            if other.name in ("string", "any", "unknown"):
                return STRING, None
            return STRING, f"cannot add {left} and {right}"
        if left.name == "array" and right.name == "array":
            return SaqrType("array", element=join_types(
                [left.element or ANY, right.element or ANY])), None
    if op in _ARITHMETIC_OPS:
        if left.is_any or right.is_any:
            known = right if left.is_any else left
            if known.is_numeric:
                return (FLOAT if op == "/" else known), None
            if op == "+" and known.name == "string":
                return STRING, None
            return ANY, None
        if left.is_numeric and right.is_numeric:
            if op == "/":
                return FLOAT, None
            if op == "%":
                return (INT if left.name == right.name == "int"
                        else FLOAT), None
            return widen(left, right), None
        return ANY, f"cannot apply '{op}' to {left} and {right}"
    if op in ("&", "|", "<<", ">>"):
        if left.is_numeric and right.is_numeric:
            return INT, None
        if left.is_any or right.is_any:
            return ANY, None
        return ANY, f"cannot apply '{op}' to {left} and {right}"
    return ANY, None  # unknown operator: stay gradual, do not guess


def unary_result_type(op: str, operand: SaqrType) -> tuple:
    """``(result_type, error_message_or_None)`` for a unary operator."""
    op = (op or "").strip()
    if op in ("!", "not"):
        if not operand.is_any and operand.name != "bool":
            return BOOL, f"operand of '{op}' should be bool, got {operand}"
        return BOOL, None
    if op in ("-", "+"):
        if operand.is_any:
            return ANY, None
        if operand.is_numeric:
            return operand, None
        return ANY, f"cannot apply unary '{op}' to {operand}"
    if op == "~":
        if operand.is_any or operand.name == "int":
            return INT, None
        return ANY, f"cannot apply '~' to {operand}"
    return ANY, None


# ---------------------------------------------------------------------------
# Symbols and scopes
# ---------------------------------------------------------------------------

@dataclass
class Symbol:
    """One declared name in a scope."""

    name: str
    type: SaqrType = ANY
    kind: str = "variable"  # variable|parameter|function|class|field|module|loop
    line: int = 0
    col: int = 0
    annotated: bool = False       # type came from an annotation
    signature: Optional["FunctionSignature"] = None
    class_info: Optional["ClassInfo"] = None
    used: bool = False

    def __repr__(self) -> str:
        return f"<Symbol {self.kind} {self.name}: {self.type}>"


class Scope:
    """A lexical scope: a symbol table plus a parent pointer.

    ``kind`` is ``"global"``, ``"function"``, ``"block"``,
    ``"class"`` or ``"loop"`` -- used for shadowing policy and for
    deciding whether a ``return``/``break`` is legal (the checker
    tracks that separately, but the scope chain is the record).
    """

    __slots__ = ("parent", "kind", "symbols", "name")

    def __init__(self, parent: Optional["Scope"] = None,
                 kind: str = "block", name: str = "") -> None:
        self.parent = parent
        self.kind = kind
        self.name = name
        self.symbols: dict = {}

    def child(self, kind: str = "block", name: str = "") -> "Scope":
        return Scope(parent=self, kind=kind, name=name)

    def define(self, symbol: Symbol) -> Optional[Symbol]:
        """Insert ``symbol``; return the previous symbol of the same
        name *in this scope* if there was one (redeclaration)."""
        previous = self.symbols.get(symbol.name)
        self.symbols[symbol.name] = symbol
        return previous

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)

    def lookup(self, name: str) -> Optional[Symbol]:
        scope: Optional[Scope] = self
        while scope is not None:
            found = scope.symbols.get(name)
            if found is not None:
                return found
            scope = scope.parent
        return None

    def lookup_owner(self, name: str) -> Optional["Scope"]:
        """The scope that actually defines ``name``, if any."""
        scope: Optional[Scope] = self
        while scope is not None:
            if name in scope.symbols:
                return scope
            scope = scope.parent
        return None

    def shadows(self, name: str) -> bool:
        """True if an *enclosing* scope already defines ``name``."""
        return self.parent is not None and self.parent.lookup(name) is not None

    def all_names(self) -> list:
        names, scope = [], self
        while scope is not None:
            names.extend(scope.symbols)
            scope = scope.parent
        return names

    def __contains__(self, name: str) -> bool:
        return self.lookup(name) is not None

    def __repr__(self) -> str:
        return f"<Scope {self.kind} {sorted(self.symbols)}>"


@dataclass
class FunctionSignature:
    """Callable shape: parameter names/types and the return type.

    ``min_args``/``max_args`` allow builtins with optional arguments;
    for user functions both equal ``len(params)``.  ``is_method``
    signatures include ``self`` in ``params``; call sites through an
    instance drop it (see :meth:`callable_arity`).
    """

    name: str
    params: list = _dc_field(default_factory=list)  # list[(name, SaqrType)]
    returns: SaqrType = ANY
    is_method: bool = False
    annotated_return: bool = False
    variadic: bool = False

    @property
    def arity(self) -> int:
        return len(self.params)

    def callable_arity(self) -> tuple:
        """``(min, max)`` argument counts at an ordinary call site."""
        n = len(self.params) - (1 if self.is_method and self.params else 0)
        if self.variadic:
            return (0, 10 ** 9)
        return (n, n)

    def param_type(self, index: int) -> SaqrType:
        """Expected type of the ``index``-th call argument."""
        offset = 1 if self.is_method and self.params else 0
        i = index + offset
        if 0 <= i < len(self.params):
            return self.params[i][1]
        return ANY

    def as_type(self) -> SaqrType:
        return SaqrType("function",
                        params=tuple(t for _, t in self.params),
                        returns=self.returns)


@dataclass
class ClassInfo:
    """Field and method tables for one declared class.

    Fields are discovered from ``self.x = ...`` assignments (usually
    in ``init``) and from any explicit field declarations the parser
    may produce; methods come from the class body.  Field types are
    inferred from the first assignment and joined on later ones.
    """

    name: str
    fields: dict = _dc_field(default_factory=dict)    # name -> SaqrType
    methods: dict = _dc_field(default_factory=dict)   # name -> FunctionSignature
    line: int = 0
    col: int = 0

    @property
    def constructor(self) -> Optional[FunctionSignature]:
        return self.methods.get("init") or self.methods.get("constructor")

    def add_field(self, name: str, ftype: SaqrType) -> None:
        if name in self.fields:
            self.fields[name] = join_types([self.fields[name], ftype])
        else:
            self.fields[name] = ftype

    def member_type(self, name: str) -> Optional[SaqrType]:
        if name in self.fields:
            return self.fields[name]
        sig = self.methods.get(name)
        if sig is not None:
            return sig.as_type()
        return None


# ---------------------------------------------------------------------------
# Duck-typed AST access
# ---------------------------------------------------------------------------

def node_kind(node: Any) -> str:
    """Kind name of an AST node: its class name (or ``kind``/``type``
    for dict-shaped nodes)."""
    if node is None:
        return "None"
    if isinstance(node, dict):
        return str(node.get("kind") or node.get("type") or "dict")
    return type(node).__name__


def field(node: Any, *names: str, default: Any = None) -> Any:
    """First present attribute/key among ``names`` on ``node``.

    A present-but-``None`` attribute counts as absent so that, e.g.,
    ``value=None`` on a ``LetDecl`` falls through to ``init``.
    """
    if node is None:
        return default
    for name in names:
        if isinstance(node, dict):
            if node.get(name) is not None:
                return node[name]
        else:
            value = getattr(node, name, None)
            if value is not None:
                return value
    return default


def node_position(node: Any) -> tuple:
    """Best-effort ``(line, col)`` for a node, 0/0 when unknown.

    Understands ``line``/``col``, ``line``/``column``, a ``token``
    attribute, and a ``span``/``pos`` tuple or object.
    """
    if node is None:
        return (0, 0)
    line = field(node, "line", "lineno", "line_no")
    col = field(node, "col", "column", "colno", "col_no")
    if line is None:
        token = field(node, "token", "tok")
        if token is not None:
            line = field(token, "line", "lineno")
            col = field(token, "col", "column")
    if line is None:
        span = field(node, "span", "pos", "position", "loc")
        if isinstance(span, (list, tuple)) and len(span) >= 2:
            line, col = span[0], span[1]
        elif span is not None:
            line = field(span, "line", "start_line")
            col = field(span, "col", "column", "start_col")
    try:
        return (int(line or 0), int(col or 0))
    except (TypeError, ValueError):
        return (0, 0)


def name_of(node: Any) -> Optional[str]:
    """The declared/referenced name of a node, as a string.

    Handles plain strings, ``Identifier`` nodes, and token objects
    with a ``value``/``lexeme``/``text`` attribute.
    """
    if node is None:
        return None
    if isinstance(node, str):
        return node
    raw = field(node, "name", "identifier", "id", "value", "lexeme",
                "text", "module", "path")
    if raw is None:
        return None
    if isinstance(raw, str):
        return raw
    return name_of(raw)


def annotation_of(node: Any) -> Optional[SaqrType]:
    """Parsed type annotation attached to a declaration/parameter."""
    raw = field(node, "type_annotation", "annotation", "declared_type",
                "annotated_type", "type_hint", "return_type",
                "returns", "ret_type")
    # ``type`` is only an annotation when it is a string / node with a
    # name -- never when it is a Python type or a kind tag.
    if raw is None:
        candidate = field(node, "type")
        if isinstance(candidate, str) and candidate.lower() in _TYPE_ALIASES:
            raw = candidate
        elif candidate is not None and not isinstance(candidate, type) \
                and node_kind(candidate) not in ("str", "dict"):
            raw = candidate
    return parse_type_annotation(raw)


def param_parts(param: Any) -> tuple:
    """``(name, SaqrType_or_None)`` for one parameter, accepting a
    string, a ``(name, annotation)`` tuple, or a Param node."""
    if isinstance(param, str):
        return (param, None)
    if isinstance(param, (list, tuple)):
        name = str(param[0]) if param else "?"
        ann = parse_type_annotation(param[1]) if len(param) > 1 else None
        return (name, ann)
    name = name_of(param) or "?"
    return (name, annotation_of(param))


def statements_of(node: Any) -> list:
    """Statement list of a Program/Block node (or the node itself if
    it is already a list)."""
    if node is None:
        return []
    if isinstance(node, (list, tuple)):
        return list(node)
    body = field(node, "statements", "body", "stmts", "items",
                 "declarations", "members")
    if body is None:
        return [node]
    if isinstance(body, (list, tuple)):
        return list(body)
    return [body]


def is_constant(node: Any) -> bool:
    """True for literal / constant-foldable condition expressions."""
    return constant_value(node) is not _NOT_CONSTANT


class _NotConstant:
    pass


_NOT_CONSTANT = _NotConstant()


def constant_value(node: Any) -> Any:
    """Fold a literal condition to a Python value, or return the
    ``_NOT_CONSTANT`` sentinel.  Handles literals, ``!literal`` and
    comparisons/arithmetic over numeric literals (``1 == 1``)."""
    kind = node_kind(node)
    if kind == "Literal":
        return field(node, "value")
    if kind in ("Unary", "UnaryExpr", "UnaryOp"):
        op = field(node, "op", "operator")
        inner = constant_value(field(node, "operand", "expr",
                                     "expression", "value"))
        if inner is _NOT_CONSTANT:
            return _NOT_CONSTANT
        if op in ("!", "not"):
            return not inner
        if op == "-" and isinstance(inner, (int, float)):
            return -inner
        return _NOT_CONSTANT
    if kind in ("Binary", "BinaryExpr", "BinaryOp"):
        op = field(node, "op", "operator")
        left = constant_value(field(node, "left", "lhs"))
        right = constant_value(field(node, "right", "rhs"))
        if left is _NOT_CONSTANT or right is _NOT_CONSTANT:
            return _NOT_CONSTANT
        try:
            if op == "==":
                return left == right
            if op == "!=":
                return left != right
            if op == "<":
                return left < right
            if op == ">":
                return left > right
            if op == "<=":
                return left <= right
            if op == ">=":
                return left >= right
            if op == "&&" or op == "and":
                return bool(left) and bool(right)
            if op == "||" or op == "or":
                return bool(left) or bool(right)
        except TypeError:
            return _NOT_CONSTANT
    return _NOT_CONSTANT


def iter_child_nodes(node: Any) -> Iterator[Any]:
    """Yield direct AST children of a node (generic fallback walk).

    Used only for node kinds the checker does not know, so that
    undefined names inside an unrecognised construct are still
    reported instead of silently skipped.
    """
    if node is None or isinstance(node, (str, int, float, bool)):
        return
    values = node.values() if isinstance(node, dict) \
        else vars(node).values() if hasattr(node, "__dict__") else []
    for value in values:
        if isinstance(value, (list, tuple)):
            for item in value:
                if item is not None and not isinstance(
                        item, (str, int, float, bool)):
                    yield item
        elif value is not None and not isinstance(
                value, (str, int, float, bool)):
            yield value
