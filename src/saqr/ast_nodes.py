"""Abstract syntax tree nodes for Saqr, plus dumping / pretty-printing.

Every node is a plain ``dataclass``.  Statement nodes derive from
:class:`Stmt`, expression nodes from :class:`Expr`, and both carry an
optional 1-based ``line`` / ``column`` of the token that started the
construct (excluded from equality so tests can compare trees built by
hand against trees produced by the parser).

Two renderers live here:

* :func:`dump_ast` -- an indented tree dump for debugging and tests::

      Program
        FunctionDecl name='fib' params=[n]
          IfStmt
            BinOp op='<'
              Name id='n'
              IntLiteral value=2
            ...

* :func:`pretty_print` -- reconstructs readable Saqr source from a
  tree (round-trippable for the constructs in the common spec).

:func:`walk` yields every node in a tree (pre-order), which later
stages (type checker, compiler) can use without writing their own
traversal.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Iterator, Optional

__all__ = [
    "Node", "Stmt", "Expr", "TypeAnnotation", "Param",
    "Program", "Block", "LetStmt", "FnDecl", "ClassDecl", "FieldDecl",
    "MethodDecl", "IfStmt", "WhileStmt", "ForStmt", "ForInStmt",
    "ReturnStmt", "BreakStmt", "ContinueStmt", "ImportStmt", "ExprStmt",
    "IntLiteral", "FloatLiteral", "StringLiteral", "BoolLiteral",
    "NullLiteral", "Name", "SelfExpr", "SuperExpr", "ArrayLiteral",
    "MapLiteral", "MapEntry", "BinOp", "UnaryOp", "AssignExpr",
    "CallExpr", "IndexExpr", "MemberExpr", "LambdaExpr", "TernaryExpr",
    "dump_ast", "pretty_print", "walk", "NODE_TYPES",
]


# ----------------------------------------------------------------------
# base classes
# ----------------------------------------------------------------------
@dataclass
class Node:
    """Base of every AST node; carries the start position."""

    line: int = field(default=0, compare=False, repr=False)
    column: int = field(default=0, compare=False, repr=False)


@dataclass
class Stmt(Node):
    """Base class for statements."""


@dataclass
class Expr(Node):
    """Base class for expressions."""


@dataclass
class TypeAnnotation(Node):
    """A type as written in source: ``int``, ``array<int>``, ``string?``.

    ``name`` is the head type (a built-in such as ``int`` or a class
    name), ``args`` holds generic arguments (``map<string, int>``),
    ``nullable`` records a trailing ``?`` and ``array_depth`` counts
    trailing ``[]`` suffixes (``int[][]`` -> depth 2).
    """

    name: str = "any"
    args: tuple["TypeAnnotation", ...] = ()
    nullable: bool = False
    array_depth: int = 0

    def __str__(self) -> str:
        text = self.name
        if self.args:
            text += "<" + ", ".join(str(a) for a in self.args) + ">"
        text += "[]" * self.array_depth
        if self.nullable:
            text += "?"
        return text


@dataclass
class Param(Node):
    """One formal parameter: ``name``, optional ``: type``, ``= default``."""

    name: str = ""
    annotation: Optional[TypeAnnotation] = None
    default: Optional[Expr] = None


# ----------------------------------------------------------------------
# statements
# ----------------------------------------------------------------------
@dataclass
class Program(Node):
    """Root node: the whole compilation unit."""

    body: list[Stmt] = field(default_factory=list)


@dataclass
class Block(Stmt):
    """A ``{ ... }`` sequence of statements introducing a scope."""

    body: list[Stmt] = field(default_factory=list)


@dataclass
class LetStmt(Stmt):
    """``let x = 5;`` / ``let y: int = 5;`` / ``const PI = 3.14;``.

    ``value`` is ``None`` for a bare declaration (``let x: int;``).
    """

    name: str = ""
    annotation: Optional[TypeAnnotation] = None
    value: Optional[Expr] = None
    is_const: bool = False


@dataclass
class FnDecl(Stmt):
    """``fn fib(n) { ... }`` -- also used for nested functions."""

    name: str = ""
    params: list[Param] = field(default_factory=list)
    return_type: Optional[TypeAnnotation] = None
    body: Optional[Block] = None


@dataclass
class FieldDecl(Stmt):
    """A class field: ``let x: int = 0;`` inside a class body."""

    name: str = ""
    annotation: Optional[TypeAnnotation] = None
    value: Optional[Expr] = None
    is_static: bool = False


@dataclass
class MethodDecl(Stmt):
    """A class method: ``fn norm2(self) { ... }`` (``static`` allowed)."""

    name: str = ""
    params: list[Param] = field(default_factory=list)
    return_type: Optional[TypeAnnotation] = None
    body: Optional[Block] = None
    is_static: bool = False


@dataclass
class ClassDecl(Stmt):
    """``class Point { ... }`` / ``class Dog extends Animal { ... }``."""

    name: str = ""
    superclass: Optional[str] = None
    fields: list[FieldDecl] = field(default_factory=list)
    methods: list[MethodDecl] = field(default_factory=list)


@dataclass
class IfStmt(Stmt):
    """``if cond { } else if cond2 { } else { }``.

    An ``else if`` chain is represented as ``else_branch`` holding a
    nested :class:`IfStmt` (not wrapped in a block), so walkers see
    the chain naturally.
    """

    condition: Optional[Expr] = None
    then_branch: Optional[Stmt] = None
    else_branch: Optional[Stmt] = None


@dataclass
class WhileStmt(Stmt):
    """``while cond { ... }``."""

    condition: Optional[Expr] = None
    body: Optional[Stmt] = None


@dataclass
class ForInStmt(Stmt):
    """``for x in arr { ... }`` -- iterate over an array/map/string."""

    variable: str = ""
    iterable: Optional[Expr] = None
    body: Optional[Stmt] = None


@dataclass
class ForStmt(Stmt):
    """C-style ``for (let i = 0; i < 10; i += 1) { ... }`` (bonus form)."""

    init: Optional[Stmt] = None
    condition: Optional[Expr] = None
    update: Optional[Expr] = None
    body: Optional[Stmt] = None


@dataclass
class ReturnStmt(Stmt):
    """``return expr;`` or bare ``return;`` (value is ``None``)."""

    value: Optional[Expr] = None


@dataclass
class BreakStmt(Stmt):
    """``break;`` -- exit the innermost loop."""


@dataclass
class ContinueStmt(Stmt):
    """``continue;`` -- skip to the next loop iteration."""


@dataclass
class ImportStmt(Stmt):
    """``import "math";`` / ``import "math" as m;`` / ``import math;``."""

    path: str = ""
    alias: Optional[str] = None


@dataclass
class ExprStmt(Stmt):
    """An expression used as a statement: ``print(x);`` / ``x += 1;``."""

    expr: Optional[Expr] = None


# ----------------------------------------------------------------------
# expressions
# ----------------------------------------------------------------------
@dataclass
class IntLiteral(Expr):
    value: int = 0


@dataclass
class FloatLiteral(Expr):
    value: float = 0.0


@dataclass
class StringLiteral(Expr):
    value: str = ""


@dataclass
class BoolLiteral(Expr):
    value: bool = False


@dataclass
class NullLiteral(Expr):
    """The ``null`` literal."""


@dataclass
class Name(Expr):
    """A variable reference."""

    id: str = ""


@dataclass
class SelfExpr(Expr):
    """``self`` inside a method."""


@dataclass
class SuperExpr(Expr):
    """``super`` inside a method of a subclass."""


@dataclass
class ArrayLiteral(Expr):
    """``[1, 2, 3]`` (trailing comma allowed)."""

    elements: list[Expr] = field(default_factory=list)


@dataclass
class MapEntry(Node):
    """One ``key: value`` pair inside a map literal."""

    key: Optional[Expr] = None
    value: Optional[Expr] = None


@dataclass
class MapLiteral(Expr):
    """``{"a": 1, "b": 2}`` (trailing comma allowed)."""

    entries: list[MapEntry] = field(default_factory=list)


@dataclass
class BinOp(Expr):
    """Binary operation; ``op`` is the operator text (``+``, ``==``...).

    Word aliases are normalised by the parser: ``and`` -> ``&&``,
    ``or`` -> ``||``.
    """

    op: str = ""
    left: Optional[Expr] = None
    right: Optional[Expr] = None


@dataclass
class UnaryOp(Expr):
    """Prefix operation: ``-x``, ``!flag`` (``not`` normalised to ``!``)."""

    op: str = ""
    operand: Optional[Expr] = None


@dataclass
class AssignExpr(Expr):
    """Assignment as an expression: ``x = 5``, ``a[i] += 1``, ``o.f = 2``.

    ``op`` is one of ``=  +=  -=  *=  /=  %=`` and ``target`` is a
    :class:`Name`, :class:`IndexExpr` or :class:`MemberExpr`.
    Assignment is right-associative: ``a = b = 5`` parses as
    ``a = (b = 5)``.
    """

    target: Optional[Expr] = None
    op: str = "="
    value: Optional[Expr] = None


@dataclass
class CallExpr(Expr):
    """``callee(arg, ...)`` -- callee may be any expression."""

    callee: Optional[Expr] = None
    args: list[Expr] = field(default_factory=list)


@dataclass
class IndexExpr(Expr):
    """``obj[index]``."""

    obj: Optional[Expr] = None
    index: Optional[Expr] = None


@dataclass
class MemberExpr(Expr):
    """``obj.field`` -- ``field`` is a plain name, not an expression."""

    obj: Optional[Expr] = None
    field_name: str = ""


@dataclass
class LambdaExpr(Expr):
    """Anonymous function: ``fn(x) { return x * 2; }`` (a closure)."""

    params: list[Param] = field(default_factory=list)
    return_type: Optional[TypeAnnotation] = None
    body: Optional[Block] = None


@dataclass
class TernaryExpr(Expr):
    """``cond ? then : otherwise`` (bonus form)."""

    condition: Optional[Expr] = None
    then_expr: Optional[Expr] = None
    else_expr: Optional[Expr] = None


#: Every concrete node class, for introspection by later stages.
NODE_TYPES: tuple[type, ...] = (
    Program, Block, LetStmt, FnDecl, ClassDecl, FieldDecl, MethodDecl,
    IfStmt, WhileStmt, ForStmt, ForInStmt, ReturnStmt, BreakStmt,
    ContinueStmt, ImportStmt, ExprStmt, IntLiteral, FloatLiteral,
    StringLiteral, BoolLiteral, NullLiteral, Name, SelfExpr, SuperExpr,
    ArrayLiteral, MapLiteral, MapEntry, BinOp, UnaryOp, AssignExpr,
    CallExpr, IndexExpr, MemberExpr, LambdaExpr, TernaryExpr,
    TypeAnnotation, Param,
)


# ----------------------------------------------------------------------
# traversal
# ----------------------------------------------------------------------
def _children(node: Node) -> Iterator[Node]:
    for f in dataclasses.fields(node):
        if f.name in ("line", "column"):
            continue
        value = getattr(node, f.name)
        if isinstance(value, Node):
            yield value
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, Node):
                    yield item


def walk(node: Node) -> Iterator[Node]:
    """Yield *node* and every descendant, pre-order."""
    yield node
    for child in _children(node):
        yield from walk(child)


# ----------------------------------------------------------------------
# tree dump
# ----------------------------------------------------------------------
_SCALARS = (str, int, float, bool)


def dump_ast(node: Node, indent: int = 0) -> str:
    """Return an indented tree dump of *node* (see module docstring)."""
    pad = "  " * indent
    label = type(node).__name__
    extras: list[str] = []
    child_lines: list[str] = []
    for f in dataclasses.fields(node):
        if f.name in ("line", "column"):
            continue
        value = getattr(node, f.name)
        if isinstance(value, Node):
            child_lines.append(dump_ast(value, indent + 1))
        elif isinstance(value, (list, tuple)):
            if value and all(isinstance(v, Node) for v in value):
                for item in value:
                    child_lines.append(dump_ast(item, indent + 1))
            elif value:
                extras.append(f"{f.name}={list(value)!r}")
        elif value is not None and isinstance(value, _SCALARS):
            extras.append(f"{f.name}={value!r}")
    head = pad + label + (" " + " ".join(extras) if extras else "")
    return "\n".join([head, *child_lines])


# ----------------------------------------------------------------------
# pretty-printer (AST -> Saqr source)
# ----------------------------------------------------------------------
def _params(params: list[Param]) -> str:
    parts = []
    for p in params:
        text = p.name
        if p.annotation is not None:
            text += f": {p.annotation}"
        if p.default is not None:
            text += f" = {_expr(p.default)}"
        parts.append(text)
    return ", ".join(parts)


def _expr(node: Optional[Expr]) -> str:
    if node is None:
        return ""
    if isinstance(node, IntLiteral):
        return str(node.value)
    if isinstance(node, FloatLiteral):
        return repr(node.value)
    if isinstance(node, StringLiteral):
        escaped = (
            node.value.replace("\\", "\\\\").replace('"', '\\"')
            .replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r")
        )
        return f'"{escaped}"'
    if isinstance(node, BoolLiteral):
        return "true" if node.value else "false"
    if isinstance(node, NullLiteral):
        return "null"
    if isinstance(node, Name):
        return node.id
    if isinstance(node, SelfExpr):
        return "self"
    if isinstance(node, SuperExpr):
        return "super"
    if isinstance(node, ArrayLiteral):
        return "[" + ", ".join(_expr(e) for e in node.elements) + "]"
    if isinstance(node, MapLiteral):
        inner = ", ".join(
            f"{_expr(e.key)}: {_expr(e.value)}" for e in node.entries
        )
        return "{" + inner + "}"
    if isinstance(node, BinOp):
        return f"({_expr(node.left)} {node.op} {_expr(node.right)})"
    if isinstance(node, UnaryOp):
        return f"({node.op}{_expr(node.operand)})"
    if isinstance(node, AssignExpr):
        return f"{_expr(node.target)} {node.op} {_expr(node.value)}"
    if isinstance(node, CallExpr):
        return f"{_expr(node.callee)}({', '.join(_expr(a) for a in node.args)})"
    if isinstance(node, IndexExpr):
        return f"{_expr(node.obj)}[{_expr(node.index)}]"
    if isinstance(node, MemberExpr):
        return f"{_expr(node.obj)}.{node.field_name}"
    if isinstance(node, LambdaExpr):
        ret = f" -> {node.return_type}" if node.return_type else ""
        return f"fn({_params(node.params)}){ret} {_block(node.body, 0)}"
    if isinstance(node, TernaryExpr):
        return (f"({_expr(node.condition)} ? {_expr(node.then_expr)}"
                f" : {_expr(node.else_expr)})")
    raise TypeError(f"cannot pretty-print expression {node!r}")


def _block(block: Optional[Block], depth: int) -> str:
    if block is None:
        return "{}"
    if not block.body:
        return "{}"
    inner = "\n".join(_stmt(s, depth + 1) for s in block.body)
    return "{\n" + inner + "\n" + "  " * depth + "}"


def _stmt(node: Stmt, depth: int) -> str:
    pad = "  " * depth
    if isinstance(node, Block):
        return pad + _block(node, depth)
    if isinstance(node, LetStmt):
        kw = "const" if node.is_const else "let"
        ann = f": {node.annotation}" if node.annotation else ""
        val = f" = {_expr(node.value)}" if node.value is not None else ""
        return f"{pad}{kw} {node.name}{ann}{val};"
    if isinstance(node, FnDecl):
        ret = f" -> {node.return_type}" if node.return_type else ""
        return (f"{pad}fn {node.name}({_params(node.params)}){ret} "
                f"{_block(node.body, depth)}")
    if isinstance(node, ClassDecl):
        ext = f" extends {node.superclass}" if node.superclass else ""
        lines = [f"{pad}class {node.name}{ext} {{"]
        for fld in node.fields:
            ann = f": {fld.annotation}" if fld.annotation else ""
            val = f" = {_expr(fld.value)}" if fld.value is not None else ""
            stat = "static " if fld.is_static else ""
            lines.append(f"{pad}  {stat}let {fld.name}{ann}{val};")
        for m in node.methods:
            ret = f" -> {m.return_type}" if m.return_type else ""
            stat = "static " if m.is_static else ""
            lines.append(
                f"{pad}  {stat}fn {m.name}({_params(m.params)}){ret} "
                f"{_block(m.body, depth + 1)}"
            )
        lines.append(pad + "}")
        return "\n".join(lines)
    if isinstance(node, IfStmt):
        text = f"{pad}if {_expr(node.condition)} {_block(_as_block(node.then_branch), depth)}"
        if node.else_branch is not None:
            if isinstance(node.else_branch, IfStmt):
                text += " else " + _stmt(node.else_branch, depth).lstrip()
            else:
                text += f" else {_block(_as_block(node.else_branch), depth)}"
        return text
    if isinstance(node, WhileStmt):
        return f"{pad}while {_expr(node.condition)} {_block(_as_block(node.body), depth)}"
    if isinstance(node, ForInStmt):
        return (f"{pad}for {node.variable} in {_expr(node.iterable)} "
                f"{_block(_as_block(node.body), depth)}")
    if isinstance(node, ForStmt):
        init = _stmt(node.init, 0).strip() if node.init else ";"
        return (f"{pad}for ({init} {_expr(node.condition)}; "
                f"{_expr(node.update)}) {_block(_as_block(node.body), depth)}")
    if isinstance(node, ReturnStmt):
        val = f" {_expr(node.value)}" if node.value is not None else ""
        return f"{pad}return{val};"
    if isinstance(node, BreakStmt):
        return pad + "break;"
    if isinstance(node, ContinueStmt):
        return pad + "continue;"
    if isinstance(node, ImportStmt):
        alias = f" as {node.alias}" if node.alias else ""
        return f'{pad}import "{node.path}"{alias};'
    if isinstance(node, ExprStmt):
        return f"{pad}{_expr(node.expr)};"
    raise TypeError(f"cannot pretty-print statement {node!r}")


def _as_block(stmt: Optional[Stmt]) -> Block:
    if isinstance(stmt, Block):
        return stmt
    return Block(body=[stmt] if stmt is not None else [])


def pretty_print(node: Node) -> str:
    """Reconstruct readable Saqr source from an AST *node*.

    Accepts a :class:`Program`, any statement, or any expression.
    Binary/unary expressions are fully parenthesised, so the output
    re-parses to an equal tree for spec constructs.
    """
    if isinstance(node, Program):
        return "\n".join(_stmt(s, 0) for s in node.body)
    if isinstance(node, Stmt):
        return _stmt(node, 0)
    if isinstance(node, Expr):
        return _expr(node)
    raise TypeError(f"cannot pretty-print {node!r}")
