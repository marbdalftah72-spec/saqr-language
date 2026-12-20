"""Saqr optimizer: AST optimization passes + bytecode peephole.

Design notes
------------
Builders 1/4 own ``ast_nodes.py`` / ``bytecode.py`` / ``compiler.py`` /
``vm.py``.  This module therefore never assumes one exact node layout:
it works by *duck typing* on class names and attribute aliases, so it
accepts the real Saqr AST when present and equally accepts synthetic
dataclass nodes with slightly different field names, e.g.::

    Binary(op="+", left=..., right=...)      # or operator=/lhs=/rhs=
    If(condition=..., then_branch=[...], else_branch=[...])
    Let(name="x", value=..., mutable=False)  # or initializer=/is_mutable=
    Variable(name="x")                       # or Identifier(id="x")
    Literal(value=3)                         # or Number/String/Boolean

When a fold produces a new literal, the optimizer first tries to build
it with the project's own literal class (discovered from
``saqr.ast_nodes`` if importable, or from a literal node already seen
in the tree) so the compiler downstream sees the node type it expects.
Only when no such class exists does it fall back to :class:`Literal`
defined here.

Correctness rules (never violated, each covered by tests):
  * division / modulo by zero is never folded (the runtime must raise);
  * huge powers / string repeats are never folded (DoS guard);
  * ``x * 0 -> 0`` style identities only fire when ``x`` is provably
    pure *and* total (no calls, no indexing, no attribute access,
    no division), so no side effect or exception is dropped;
  * constant propagation only for immutable ``let`` bindings whose
    name is never assigned anywhere in the program;
  * loop-invariant hoisting only for pure, total expressions built
    from known constants (see :meth:`Optimizer._hoist_from_loop`);
  * bytecode deletions remap numeric jump targets, and jump
    threading refuses to follow cycles.

Public API:
    Optimizer().optimize(node) -> node          (stats on .stats)
    optimize(node) -> (node, OptimizationStats)
    PeepholeOptimizer().optimize(instructions) -> list
    optimize_bytecode(instructions) -> (list, OptimizationStats)
    OptimizationStats.report() -> str table
"""
from __future__ import annotations

import copy
import dataclasses
import inspect
import operator as _op
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

__all__ = [
    "Literal", "Block", "OptimizationStats", "Optimizer", "optimize",
    "PeepholeOptimizer", "optimize_bytecode", "count_nodes",
    "is_pure", "free_variables", "assigned_names",
]

# ---------------------------------------------------------------------------
# Fallback node types (used only when the project AST is unavailable)
# ---------------------------------------------------------------------------

@dataclass
class Literal:
    """Fallback literal node, shaped like a typical Saqr AST literal."""
    value: Any = None
    line: int = 0


@dataclass
class Block:
    """Fallback block node wrapping a list of statements."""
    statements: list = field(default_factory=list)
    line: int = 0


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

@dataclass
class OptimizationStats:
    nodes_before: int = 0
    nodes_after: int = 0
    instructions_before: int = 0
    instructions_after: int = 0
    constant_folds: int = 0
    algebraic_simplifications: int = 0
    dead_branches_removed: int = 0
    unreachable_removed: int = 0
    constants_propagated: int = 0
    loop_invariants_hoisted: int = 0
    peephole_rewrites: int = 0
    jumps_threaded: int = 0

    @property
    def total_rewrites(self) -> int:
        return (self.constant_folds + self.algebraic_simplifications
                + self.dead_branches_removed + self.unreachable_removed
                + self.constants_propagated + self.loop_invariants_hoisted
                + self.peephole_rewrites + self.jumps_threaded)

    def as_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["total_rewrites"] = self.total_rewrites
        return d

    def report(self) -> str:
        rows = [
            ("AST nodes", self.nodes_before, self.nodes_after),
            ("Bytecode instructions",
             self.instructions_before, self.instructions_after),
        ]
        lines = ["Saqr optimization report", "=" * 44,
                 f"{'metric':<28}{'before':>8}{'after':>8}"]
        for name, before, after in rows:
            lines.append(f"{name:<28}{before:>8}{after:>8}")
        lines.append("-" * 44)
        for label, value in [
                ("constant folds", self.constant_folds),
                ("algebraic simplifications", self.algebraic_simplifications),
                ("dead branches removed", self.dead_branches_removed),
                ("unreachable statements removed", self.unreachable_removed),
                ("constants propagated", self.constants_propagated),
                ("loop invariants hoisted", self.loop_invariants_hoisted),
                ("peephole rewrites", self.peephole_rewrites),
                ("jumps threaded", self.jumps_threaded),
                ("total rewrites", self.total_rewrites)]:
            lines.append(f"{label:<36}{value:>8}")
        return "\n".join(lines)

    __str__ = report


# ---------------------------------------------------------------------------
# Duck-typing helpers
# ---------------------------------------------------------------------------

_MISSING = object()
_SCALARS = (str, int, float, bool, type(None), bytes)


def _is_node(obj: Any) -> bool:
    return (obj is not None and not isinstance(obj, _SCALARS)
            and not isinstance(obj, (list, tuple, dict, set))
            and hasattr(obj, "__dict__"))


def _cls(obj: Any) -> str:
    return type(obj).__name__.lower()


def _get(node: Any, *names: str, default: Any = _MISSING) -> Any:
    for name in names:
        if hasattr(node, name):
            return getattr(node, name)
    return default


def _set(node: Any, names: Iterable[str], value: Any) -> bool:
    for name in names:
        if hasattr(node, name):
            try:
                setattr(node, name, value)
                return True
            except Exception:
                return False
    return False


def _children(node: Any) -> Iterable[tuple[str, Any]]:
    try:
        items = list(vars(node).items())
    except TypeError:
        return []
    return [(k, v) for k, v in items if not k.startswith("_")]


def count_nodes(node: Any, _seen: Optional[set] = None) -> int:
    """Count AST nodes (objects), recursing through lists/dicts/tuples."""
    if _seen is None:
        _seen = set()
    if isinstance(node, (list, tuple, set)):
        return sum(count_nodes(x, _seen) for x in node)
    if isinstance(node, dict):
        return sum(count_nodes(v, _seen) for v in node.values())
    if not _is_node(node) or id(node) in _seen:
        return 0
    _seen.add(id(node))
    return 1 + sum(count_nodes(v, _seen) for _, v in _children(node))


# Attribute alias groups ------------------------------------------------------
_COND = ("condition", "cond", "test", "predicate")
_THEN = ("then_branch", "then", "consequence", "then_body", "body")
_ELSE = ("else_branch", "otherwise", "alternative", "orelse", "else_body")
_BODY = ("body", "statements", "block", "suite")
_VALUE = ("value", "initializer", "init", "expr", "expression")
_NAME = ("name", "id", "identifier")
_LEFT = ("left", "lhs", "operand_left")
_RIGHT = ("right", "rhs", "operand_right")
_OP = ("op", "operator", "operation")
_OPERAND = ("operand", "expr", "expression", "value", "argument")

_LITERAL_CLASSES = {"literal", "number", "numberliteral", "string",
                    "stringliteral", "boolean", "booleanliteral", "bool",
                    "constant", "nullliteral", "none", "floatliteral",
                    "intliteral"}
_VAR_CLASSES = {"variable", "identifier", "name", "var", "variableref",
                "varref"}
_BINARY_CLASSES = {"binary", "binaryexpr", "binaryexpression", "binop",
                   "binaryop", "binaryoperation"}
_UNARY_CLASSES = {"unary", "unaryexpr", "unaryexpression", "unaryop",
                  "unaryoperation"}
_CALL_CLASSES = {"call", "callexpr", "callexpression", "functioncall",
                 "invoke"}
_LET_CLASSES = {"let", "letdecl", "letdeclaration", "vardecl",
                "vardeclaration", "variabledeclaration", "constdecl",
                "constdeclaration", "declaration", "declare"}
_ASSIGN_CLASSES = {"assign", "assignment", "assignstmt", "setvariable"}
_IF_CLASSES = {"if", "ifstmt", "ifstatement", "ifexpr", "ifexpression",
               "conditional"}
_WHILE_CLASSES = {"while", "whilestmt", "whilestatement", "whileloop"}
_FOR_CLASSES = {"for", "forstmt", "forstatement", "forloop", "foreach"}
_FUNC_CLASSES = {"fn", "function", "functiondecl", "functiondeclaration",
                 "funcdecl", "lambda", "closure", "method", "methoddecl"}
_CLASS_CLASSES = {"class", "classdecl", "classdeclaration"}
_BLOCK_CLASSES = {"block", "blockstmt", "program", "module"}
_TERMINATORS = {"return", "returnstmt", "break", "breakstmt", "continue",
                "continuestmt", "throw", "throwstmt", "raise", "raisestmt"}
_IMPURE_CLASSES = _CALL_CLASSES | _ASSIGN_CLASSES | {
    "index", "indexexpr", "subscript", "get", "getattr", "attribute",
    "member", "set", "setattr", "await", "yield", "new", "instantiate",
    "import", "importstmt"}


def _op_str(op: Any) -> str:
    if op is None:
        return ""
    if isinstance(op, str):
        return op
    for attr in ("value", "name"):
        v = getattr(op, attr, None)
        if isinstance(v, str):
            return v
    return str(op)


def _literal_value(node: Any) -> Any:
    """Return the constant value of a literal node, else _MISSING."""
    if isinstance(node, _SCALARS) and node is not None:
        return node
    if not _is_node(node) or _cls(node) not in _LITERAL_CLASSES:
        return _MISSING
    v = _get(node, "value", "literal", "val")
    if v is _MISSING:
        # e.g. a NullLiteral class with no value field
        if "null" in _cls(node) or _cls(node) == "none":
            return None
        return _MISSING
    return v


def _var_name(node: Any) -> Optional[str]:
    if _is_node(node) and _cls(node) in _VAR_CLASSES:
        n = _get(node, *_NAME)
        if isinstance(n, str):
            return n
    return None


def free_variables(node: Any) -> set:
    out: set = set()

    def walk(n: Any) -> None:
        if isinstance(n, (list, tuple, set)):
            for x in n:
                walk(x)
        elif isinstance(n, dict):
            for v in n.values():
                walk(v)
        elif _is_node(n):
            name = _var_name(n)
            if name:
                out.add(name)
            for _, v in _children(n):
                walk(v)
    walk(node)
    return out


def assigned_names(node: Any) -> set:
    """Names assigned (not merely declared) anywhere in the tree."""
    out: set = set()

    def walk(n: Any) -> None:
        if isinstance(n, (list, tuple, set)):
            for x in n:
                walk(x)
        elif isinstance(n, dict):
            for v in n.values():
                walk(v)
        elif _is_node(n):
            if _cls(n) in _ASSIGN_CLASSES:
                target = _get(n, "target", "name", "variable", "lhs")
                if isinstance(target, str):
                    out.add(target)
                elif _is_node(target):
                    nm = _var_name(target) or _get(target, *_NAME)
                    if isinstance(nm, str):
                        out.add(nm)
            for _, v in _children(n):
                walk(v)
    walk(node)
    return out


def is_pure(node: Any) -> bool:
    """Pure *and total*: no side effects and cannot raise.

    Deliberately conservative: calls, indexing, attribute access,
    division/modulo/power are all treated as impure for the purpose
    of dropping a sub-expression, because each can raise or observe
    state.  Literals, variables, array/map literals of pure items and
    +-*/comparison/boolean combinations of pure operands qualify.
    """
    if isinstance(node, _SCALARS):
        return True
    if isinstance(node, (list, tuple)):
        return all(is_pure(x) for x in node)
    if isinstance(node, dict):
        return all(is_pure(v) for v in node.values())
    if not _is_node(node):
        return False
    cls = _cls(node)
    if cls in _IMPURE_CLASSES:
        return False
    if cls in _BINARY_CLASSES and _op_str(_get(node, *_OP)) in (
            "/", "//", "%", "**", "^pow"):
        return False
    return all(is_pure(v) for _, v in _children(node)
               if _is_node(v) or isinstance(v, (list, tuple, dict)))


# ---------------------------------------------------------------------------
# Constant evaluation
# ---------------------------------------------------------------------------

_BINARY_OPS = {
    "+": _op.add, "-": _op.sub, "*": _op.mul, "/": _op.truediv,
    "//": _op.floordiv, "%": _op.mod, "**": _op.pow,
    "==": _op.eq, "!=": _op.ne, "<": _op.lt, "<=": _op.le,
    ">": _op.gt, ">=": _op.ge, "&": _op.and_, "|": _op.or_,
    "^": _op.xor, "<<": _op.lshift, ">>": _op.rshift,
}
_WORD_OPS = {"and": "and", "or": "or", "&&": "and", "||": "or",
             "eq": "==", "ne": "!=", "lt": "<", "le": "<=",
             "gt": ">", "ge": ">=", "add": "+", "sub": "-",
             "mul": "*", "div": "/", "mod": "%", "pow": "**"}


def _norm_op(op: Any) -> str:
    s = _op_str(op).strip()
    return _WORD_OPS.get(s.lower(), s)


def _safe_eval_binary(op: str, a: Any, b: Any) -> Any:
    """Evaluate ``a op b`` or return _MISSING if folding is unsafe."""
    op = _norm_op(op)
    if op in ("/", "//", "%") and b == 0:
        return _MISSING                      # runtime must raise
    if op == "**":
        if isinstance(b, (int, float)) and abs(b) > 1000:
            return _MISSING
        if isinstance(a, int) and isinstance(b, int) and b > 0 \
                and abs(a) > 1 and b * max(1, abs(a).bit_length()) > 100_000:
            return _MISSING                  # gigantic integer guard
        if a == 0 and isinstance(b, (int, float)) and b < 0:
            return _MISSING
    if op == "*" and isinstance(a, (str, list)) and isinstance(b, int) \
            and len(a) * max(b, 0) > 100_000:
        return _MISSING
    if op == "*" and isinstance(b, (str, list)) and isinstance(a, int) \
            and len(b) * max(a, 0) > 100_000:
        return _MISSING
    if op in ("<<", ">>") and isinstance(b, int) and not 0 <= b <= 10_000:
        return _MISSING
    try:
        if op == "and":
            return bool(a) and bool(b)
        if op == "or":
            return bool(a) or bool(b)
        fn = _BINARY_OPS.get(op)
        if fn is None:
            return _MISSING
        result = fn(a, b)
    except Exception:
        return _MISSING
    if isinstance(result, (int, float, str, bool)) or result is None:
        return result
    return _MISSING


def _safe_eval_unary(op: str, a: Any) -> Any:
    op = _op_str(op).strip().lower()
    try:
        if op in ("-", "neg", "minus"):
            return -a
        if op in ("+", "pos"):
            return +a
        if op in ("not", "!", "logical_not"):
            return not a
        if op in ("~", "bitnot", "invert"):
            return ~a
    except Exception:
        return _MISSING
    return _MISSING


# ---------------------------------------------------------------------------
# AST optimizer
# ---------------------------------------------------------------------------

class Optimizer:
    """Multi-pass AST optimizer.  Input tree is deep-copied, never mutated."""

    def __init__(self, *, fold: bool = True, algebraic: bool = True,
                 dead_branch: bool = True, unreachable: bool = True,
                 propagate: bool = True, hoist: bool = True):
        self.fold = fold
        self.algebraic = algebraic
        self.dead_branch = dead_branch
        self.unreachable = unreachable
        self.propagate = propagate
        self.hoist = hoist
        self.stats = OptimizationStats()
        self._assigned: set = set()
        self._literal_cls: Any = None
        self._literal_template: Any = None

    # -- public ------------------------------------------------------------
    def optimize(self, node: Any) -> Any:
        self.stats = OptimizationStats(nodes_before=count_nodes(node))
        self._assigned = assigned_names(node)
        self._discover_literal_class(node)
        work = copy.deepcopy(node)
        result = self._transform(work, {})
        if isinstance(result, list):
            result = self._wrap_block(result, node)
        elif result is None:
            result = self._wrap_block([], node)
        self.stats.nodes_after = count_nodes(result)
        return result

    # -- literal construction ---------------------------------------------
    def _discover_literal_class(self, node: Any) -> None:
        self._literal_cls = None
        try:  # prefer the project's own AST module when it exists
            from saqr import ast_nodes as _ast  # type: ignore
            for name in ("Literal", "NumberLiteral", "Constant",
                         "Number", "StringLiteral"):
                cls = getattr(_ast, name, None)
                if isinstance(cls, type):
                    self._literal_cls = cls
                    return
        except Exception:
            pass
        # otherwise remember a literal node seen in the tree as template
        stack = [node]
        while stack:
            n = stack.pop()
            if isinstance(n, (list, tuple)):
                stack.extend(n)
            elif isinstance(n, dict):
                stack.extend(n.values())
            elif _is_node(n):
                if _cls(n) in _LITERAL_CLASSES \
                        and _literal_value(n) is not _MISSING:
                    self._literal_template = n
                    self._literal_cls = type(n)
                    return
                stack.extend(v for _, v in _children(n))

    def _make_literal(self, value: Any, like: Any = None) -> Any:
        line = _get(like, "line", "lineno", default=0) if _is_node(like) else 0
        cls = self._literal_cls
        if cls is not None:
            try:
                params = inspect.signature(cls).parameters
                kwargs: dict = {}
                for pname in params:
                    if pname in ("value", "literal", "val"):
                        kwargs[pname] = value
                    elif pname in ("line", "lineno"):
                        kwargs[pname] = line if isinstance(line, int) else 0
                    elif pname in ("column", "col"):
                        kwargs[pname] = 0
                if kwargs:
                    return cls(**kwargs)
                return cls(value)
            except Exception:
                pass
        return Literal(value=value, line=line if isinstance(line, int) else 0)

    def _wrap_block(self, statements: list, like: Any = None) -> Any:
        if _is_node(like) and _cls(like) in _BLOCK_CLASSES:
            node = copy.deepcopy(like)
            _set(node, _BODY, statements)
            return node
        return Block(statements=statements)

    # -- main dispatch ------------------------------------------------------
    def _transform(self, node: Any, env: dict) -> Any:
        """Return transformed node, a list of statements, or None (removed)."""
        if isinstance(node, list):
            return self._transform_stmt_list(node, env)
        if isinstance(node, tuple):
            return tuple(self._transform(x, dict(env)) for x in node)
        if isinstance(node, dict):
            return {k: self._transform(v, dict(env)) for k, v in node.items()}
        if not _is_node(node):
            return node
        cls = _cls(node)
        if cls in _VAR_CLASSES:
            return self._transform_variable(node, env)
        if cls in _LET_CLASSES:
            return self._transform_let(node, env)
        if cls in _IF_CLASSES:
            return self._transform_if(node, env)
        if cls in _WHILE_CLASSES:
            return self._transform_loop(node, env, is_for=False)
        if cls in _FOR_CLASSES:
            return self._transform_loop(node, env, is_for=True)
        if cls in _FUNC_CLASSES or cls in _CLASS_CLASSES:
            return self._transform_scope(node, env)
        if cls in _BINARY_CLASSES:
            return self._transform_binary(node, env)
        if cls in _UNARY_CLASSES:
            return self._transform_unary(node, env)
        if cls in _BLOCK_CLASSES:
            body = _get(node, *_BODY)
            if isinstance(body, list):
                _set(node, _BODY, self._transform_stmt_list(body, dict(env)))
            elif _is_node(body):
                _set(node, _BODY, self._transform(body, dict(env)))
            return node
        # generic node: transform every child field in place
        for key, value in _children(node):
            if _is_node(value) or isinstance(value, (list, tuple, dict)):
                new = self._transform(value, dict(env))
                try:
                    setattr(node, key, new if new is not None else value)
                except Exception:
                    pass
        return node

    def _transform_stmt_list(self, stmts: list, env: dict) -> list:
        out: list = []
        for stmt in stmts:
            if self.unreachable and out and _is_node(out[-1]) \
                    and _cls(out[-1]) in _TERMINATORS:
                self.stats.unreachable_removed += 1
                continue
            new = self._transform(stmt, env)
            if new is None:
                continue
            if isinstance(new, list):
                out.extend(new)
            else:
                out.append(new)
        return out

    # -- individual node kinds ---------------------------------------------
    def _transform_variable(self, node: Any, env: dict) -> Any:
        name = _var_name(node)
        if self.propagate and name in env and name not in self._assigned:
            self.stats.constants_propagated += 1
            return self._make_literal(copy.deepcopy(env[name]), node)
        return node

    def _is_mutable_decl(self, node: Any) -> bool:
        for attr in ("mutable", "is_mutable"):
            v = _get(node, attr)
            if isinstance(v, bool):
                return v
        kind = _get(node, "kind", "decl_kind", "keyword")
        if isinstance(kind, str):
            return kind.lower() in ("var", "mut", "mutable")
        # Saqr: `let` is immutable; a bare VarDecl is mutable.
        return _cls(node).startswith("var")

    def _transform_let(self, node: Any, env: dict) -> Any:
        value = _get(node, *_VALUE)
        if _is_node(value) or isinstance(value, (list, dict)):
            value = self._transform(value, dict(env))
            _set(node, _VALUE, value)
        name = _get(node, *_NAME)
        if isinstance(name, str):
            const = _literal_value(value) if value is not _MISSING else _MISSING
            if (self.propagate and const is not _MISSING
                    and not self._is_mutable_decl(node)
                    and name not in self._assigned):
                env[name] = const
            else:
                env.pop(name, None)   # shadowing with a non-constant
        return node

    def _branch_stmts(self, branch: Any, env: dict) -> Any:
        if isinstance(branch, list):
            return self._transform_stmt_list(branch, dict(env))
        if _is_node(branch):
            return self._transform(branch, dict(env))
        return branch

    def _transform_if(self, node: Any, env: dict) -> Any:
        cond = _get(node, *_COND)
        if _is_node(cond):
            cond = self._transform(cond, dict(env))
            _set(node, _COND, cond)
        then = _get(node, *_THEN)
        otherwise = _get(node, *_ELSE, default=None)
        const = _literal_value(cond) if _is_node(cond) else _MISSING
        if self.dead_branch and const is not _MISSING:
            self.stats.dead_branches_removed += 1
            taken = then if const else otherwise
            if taken is None or taken is _MISSING:
                return []               # whole if disappears
            result = self._branch_stmts(taken, env)
            return result if result is not None else []
        if then is not _MISSING:
            _set(node, _THEN, self._branch_stmts(then, env))
        if otherwise is not None and otherwise is not _MISSING:
            _set(node, _ELSE, self._branch_stmts(otherwise, env))
        return node

    def _transform_scope(self, node: Any, env: dict) -> Any:
        """Function/class: fresh scope; outer immutable constants visible,
        parameters shadow them."""
        inner = dict(env)
        params = _get(node, "params", "parameters", "args", default=None)
        if isinstance(params, (list, tuple)):
            for p in params:
                pname = p if isinstance(p, str) else _get(p, *_NAME, default=None)
                if isinstance(pname, str):
                    inner.pop(pname, None)
        for key, value in _children(node):
            if key in ("params", "parameters", "args"):
                continue
            if isinstance(value, list):
                setattr(node, key, self._transform_stmt_list(value, inner))
            elif _is_node(value):
                setattr(node, key, self._transform(value, dict(inner)))
        return node

    def _transform_loop(self, node: Any, env: dict, *, is_for: bool) -> Any:
        inner = dict(env)
        if is_for:
            iterable = _get(node, "iterable", "iter", "collection", "range")
            if _is_node(iterable):
                _set(node, ("iterable", "iter", "collection", "range"),
                     self._transform(iterable, dict(env)))
            var = _get(node, "variable", "var", "target", "name", "item")
            vname = var if isinstance(var, str) else (
                _var_name(var) if _is_node(var) else None)
            if vname:
                inner.pop(vname, None)
        else:
            cond = _get(node, *_COND)
            if _is_node(cond):
                cond = self._transform(cond, dict(env))
                _set(node, _COND, cond)
                const = _literal_value(cond)
                if self.dead_branch and const is not _MISSING and not const:
                    self.stats.dead_branches_removed += 1
                    return []           # while false: body never runs
        body = _get(node, *_BODY)
        hoisted: list = []
        if isinstance(body, list):
            body = self._transform_stmt_list(body, inner)
            if self.hoist:
                hoisted, body = self._hoist_from_loop(body, env, node)
            _set(node, _BODY, body)
        elif _is_node(body):
            _set(node, _BODY, self._transform(body, inner))
        return hoisted + [node] if hoisted else node

    def _hoist_from_loop(self, body: list, env: dict, loop: Any):
        """Hoist loop-invariant immutable lets with pure, total inits.

        Safe subset only: the initializer (after folding/propagation)
        must be a literal, or built solely from literals and variables
        that are known immutable constants in ``env`` via total
        operators (+, -, *, comparisons, boolean ops).  Anything that
        could raise, observe state, or allocate a fresh mutable
        container per iteration stays in the loop.
        """
        loop_assigned = assigned_names(body)
        declared_in_loop = {
            _get(s, *_NAME) for s in body
            if _is_node(s) and _cls(s) in _LET_CLASSES}
        hoisted, kept = [], []
        for stmt in body:
            if (_is_node(stmt) and _cls(stmt) in _LET_CLASSES
                    and not self._is_mutable_decl(stmt)):
                name = _get(stmt, *_NAME)
                value = _get(stmt, *_VALUE)
                if (isinstance(name, str) and name not in env
                        and name not in loop_assigned
                        and name not in self._assigned
                        and self._is_total_constant_expr(value, env)
                        and not (free_variables(value) & declared_in_loop)):
                    hoisted.append(stmt)
                    self.stats.loop_invariants_hoisted += 1
                    continue
            kept.append(stmt)
        return hoisted, kept

    def _is_total_constant_expr(self, node: Any, env: dict) -> bool:
        if _literal_value(node) is not _MISSING:
            return True
        name = _var_name(node)
        if name is not None:
            return name in env
        if _is_node(node) and _cls(node) in _BINARY_CLASSES:
            if _norm_op(_get(node, *_OP)) not in (
                    "+", "-", "*", "==", "!=", "<", "<=", ">", ">=",
                    "and", "or"):
                return False
            return (self._is_total_constant_expr(_get(node, *_LEFT), env)
                    and self._is_total_constant_expr(_get(node, *_RIGHT), env))
        if _is_node(node) and _cls(node) in _UNARY_CLASSES:
            return self._is_total_constant_expr(_get(node, *_OPERAND), env)
        return False

    # -- expressions ---------------------------------------------------------
    def _transform_binary(self, node: Any, env: dict) -> Any:
        left = self._transform(_get(node, *_LEFT), dict(env))
        right = self._transform(_get(node, *_RIGHT), dict(env))
        _set(node, _LEFT, left)
        _set(node, _RIGHT, right)
        op = _norm_op(_get(node, *_OP))
        lv, rv = _literal_value(left), _literal_value(right)

        if self.fold and lv is not _MISSING and rv is not _MISSING:
            result = _safe_eval_binary(op, lv, rv)
            if result is not _MISSING:
                self.stats.constant_folds += 1
                return self._make_literal(result, node)

        if self.algebraic:
            simplified = self._algebraic(op, left, right, lv, rv, node)
            if simplified is not _MISSING:
                self.stats.algebraic_simplifications += 1
                return simplified
        return node

    def _algebraic(self, op, left, right, lv, rv, node) -> Any:
        def lit(v):
            return self._make_literal(v, node)
        # Short-circuit identities: the dropped side is never evaluated
        # in the original either, so purity is irrelevant.
        if op == "and" and lv is not _MISSING:
            return right if lv else lit(False)
        if op == "or" and lv is not _MISSING:
            return lit(True) if lv else right
        # Identities that keep the non-constant side.
        if op == "+" and rv == 0 and isinstance(rv, (int, float)) \
                and not isinstance(rv, bool):
            return left
        if op == "+" and lv == 0 and isinstance(lv, (int, float)) \
                and not isinstance(lv, bool):
            return right
        if op == "-" and rv == 0 and isinstance(rv, (int, float)):
            return left
        if op == "*" and rv == 1 and isinstance(rv, (int, float)):
            return left
        if op == "*" and lv == 1 and isinstance(lv, (int, float)):
            return right
        if op == "/" and rv == 1:
            return left
        if op == "**" and rv == 1:
            return left
        # Identities that drop a side: only when it is pure and total.
        if op == "*" and rv == 0 and is_pure(left):
            return lit(0)
        if op == "*" and lv == 0 and is_pure(right):
            return lit(0)
        if op == "**" and rv == 0 and is_pure(left):
            return lit(1)
        if op in ("-", "==", "!=") and _var_name(left) is not None \
                and _var_name(left) == _var_name(right):
            return lit(0 if op == "-" else op == "==")
        return _MISSING

    def _transform_unary(self, node: Any, env: dict) -> Any:
        operand = self._transform(_get(node, *_OPERAND), dict(env))
        _set(node, _OPERAND, operand)
        op = _op_str(_get(node, *_OP))
        value = _literal_value(operand)
        if self.fold and value is not _MISSING:
            result = _safe_eval_unary(op, value)
            if result is not _MISSING:
                self.stats.constant_folds += 1
                return self._make_literal(result, node)
        if self.algebraic and _is_node(operand) \
                and _cls(operand) in _UNARY_CLASSES \
                and _op_str(_get(operand, *_OP)).lower() == op.lower() \
                and op.lower() in ("-", "not", "!", "~"):
            self.stats.algebraic_simplifications += 1
            return _get(operand, *_OPERAND)
        return node


def optimize(node: Any, **kwargs) -> tuple:
    """Optimize an AST; return ``(optimized_node, stats)``."""
    opt = Optimizer(**kwargs)
    result = opt.optimize(node)
    return result, opt.stats


# ---------------------------------------------------------------------------
# Bytecode peephole
# ---------------------------------------------------------------------------
# Instructions are duck-typed too: objects with .opcode/.op and
# .arg/.operand/.value, tuples/lists ``(opcode, arg)``, dicts with
# opcode/arg keys, or bare opcode strings.  The output preserves the
# input representation.

_JUMP_OPS = {"JUMP", "JMP", "GOTO", "JUMP_IF_FALSE", "JUMP_IF_TRUE",
             "JUMP_IF", "POP_JUMP_IF_FALSE", "POP_JUMP_IF_TRUE",
             "JUMP_IF_FALSE_OR_POP", "JUMP_IF_TRUE_OR_POP"}
_UNCOND_JUMPS = {"JUMP", "JMP", "GOTO"}
_LOAD_CONST = {"LOAD_CONST", "LOAD_CONSTANT", "PUSH_CONST", "CONST",
               "LOAD_LITERAL"}
_LOAD = {"LOAD", "LOAD_VAR", "LOAD_LOCAL", "LOAD_GLOBAL", "LOAD_NAME",
         "GET_VAR"}
_STORE = {"STORE", "STORE_VAR", "STORE_LOCAL", "STORE_GLOBAL",
          "STORE_NAME", "SET_VAR"}
_POP = {"POP", "POP_TOP", "DISCARD"}
_BINOP_OPCODES = {
    "BINARY_ADD": "+", "ADD": "+", "BINARY_SUBTRACT": "-", "SUB": "-",
    "BINARY_MULTIPLY": "*", "MUL": "*", "BINARY_DIVIDE": "/",
    "DIV": "/", "BINARY_FLOOR_DIVIDE": "//", "BINARY_MODULO": "%",
    "MOD": "%", "BINARY_POWER": "**", "POW": "**",
    "COMPARE_EQ": "==", "EQ": "==", "COMPARE_NE": "!=", "NE": "!=",
    "COMPARE_LT": "<", "LT": "<", "COMPARE_LE": "<=", "LE": "<=",
    "COMPARE_GT": ">", "GT": ">", "COMPARE_GE": ">=", "GE": ">=",
}
_UNARY_OPCODES = {"UNARY_NEGATIVE": "-", "NEG": "-", "UNARY_NOT": "not",
                  "NOT": "not", "UNARY_INVERT": "~"}


def _instr_op(instr: Any) -> str:
    if isinstance(instr, str):
        return instr.upper()
    if isinstance(instr, (tuple, list)):
        return _op_str(instr[0]).upper() if instr else ""
    if isinstance(instr, dict):
        return _op_str(instr.get("opcode", instr.get("op", ""))).upper()
    return _op_str(_get(instr, "opcode", "op", "name", default="")).upper()


def _instr_arg(instr: Any) -> Any:
    if isinstance(instr, str):
        return None
    if isinstance(instr, (tuple, list)):
        return instr[1] if len(instr) > 1 else None
    if isinstance(instr, dict):
        for k in ("arg", "operand", "value", "target"):
            if k in instr:
                return instr[k]
        return None
    v = _get(instr, "arg", "operand", "value", "target")
    return None if v is _MISSING else v


def _with_arg(instr: Any, arg: Any) -> Any:
    """Copy of instruction with a new argument, same representation."""
    if isinstance(instr, tuple):
        return (instr[0], arg) + tuple(instr[2:])
    if isinstance(instr, list):
        return [instr[0], arg] + list(instr[2:])
    if isinstance(instr, dict):
        new = dict(instr)
        for k in ("arg", "operand", "value", "target"):
            if k in new:
                new[k] = arg
                return new
        new["arg"] = arg
        return new
    if isinstance(instr, str):
        return (instr, arg)
    new = copy.deepcopy(instr)
    if not _set(new, ("arg", "operand", "value", "target"), arg):
        try:
            new.arg = arg
        except Exception:
            pass
    return new


def _with_op_arg(instr: Any, opcode: str, arg: Any) -> Any:
    if isinstance(instr, tuple):
        return (opcode, arg) + tuple(instr[2:])
    if isinstance(instr, list):
        return [opcode, arg] + list(instr[2:])
    if isinstance(instr, dict):
        new = dict(instr)
        new["opcode" if "opcode" in new else "op"] = opcode
        return _with_arg(new, arg)
    if isinstance(instr, str):
        return (opcode, arg)
    new = copy.deepcopy(instr)
    _set(new, ("opcode", "op", "name"), opcode)
    return _with_arg(new, arg)


class PeepholeOptimizer:
    """Bytecode peephole: constant-op fusion, redundant load/store and
    load/pop removal, constant conditional jumps, jump-to-next removal,
    and jump threading.  Numeric jump targets are remapped after every
    deletion; label targets are threaded through LABEL instructions."""

    def __init__(self, max_passes: int = 10):
        self.max_passes = max_passes
        self.stats = OptimizationStats()

    def optimize(self, instructions: list) -> list:
        self.stats = OptimizationStats(
            instructions_before=len(instructions))
        current = list(instructions)
        for _ in range(self.max_passes):
            nxt = self._one_pass(current)
            if len(nxt) == len(current) and all(
                    _instr_op(a) == _instr_op(b)
                    and _instr_arg(a) == _instr_arg(b)
                    for a, b in zip(nxt, current)):
                current = nxt
                break
            current = nxt
        current = self._thread_jumps(current)
        self.stats.instructions_after = len(current)
        return current

    # -- one pass with index remapping --------------------------------------
    def _one_pass(self, instrs: list) -> list:
        out: list = []            # (old_index, instruction)
        i, n = 0, len(instrs)
        while i < n:
            op, arg = _instr_op(instrs[i]), _instr_arg(instrs[i])
            nxt = instrs[i + 1] if i + 1 < n else None
            nxt2 = instrs[i + 2] if i + 2 < n else None

            # LOAD_CONST a; LOAD_CONST b; BINOP -> LOAD_CONST (a op b)
            if (op in _LOAD_CONST and nxt is not None and nxt2 is not None
                    and _instr_op(nxt) in _LOAD_CONST
                    and _instr_op(nxt2) in _BINOP_OPCODES):
                result = _safe_eval_binary(
                    _BINOP_OPCODES[_instr_op(nxt2)], arg, _instr_arg(nxt))
                if result is not _MISSING:
                    out.append((i, _with_arg(instrs[i], result)))
                    self.stats.peephole_rewrites += 1
                    self.stats.constant_folds += 1
                    i += 3
                    continue
            # LOAD_CONST a; UNARY -> LOAD_CONST
            if (op in _LOAD_CONST and nxt is not None
                    and _instr_op(nxt) in _UNARY_OPCODES):
                result = _safe_eval_unary(_UNARY_OPCODES[_instr_op(nxt)], arg)
                if result is not _MISSING:
                    out.append((i, _with_arg(instrs[i], result)))
                    self.stats.peephole_rewrites += 1
                    self.stats.constant_folds += 1
                    i += 2
                    continue
            # LOAD_CONST bool; JUMP_IF_FALSE/TRUE
            if (op in _LOAD_CONST and isinstance(arg, bool)
                    and nxt is not None
                    and _instr_op(nxt) in ("JUMP_IF_FALSE", "JUMP_IF_TRUE",
                                           "POP_JUMP_IF_FALSE",
                                           "POP_JUMP_IF_TRUE")):
                jump_taken = arg if "TRUE" in _instr_op(nxt) else not arg
                if jump_taken:
                    out.append((i, _with_op_arg(nxt, "JUMP",
                                                _instr_arg(nxt))))
                # else both vanish: value pushed then popped, no jump
                self.stats.peephole_rewrites += 1
                self.stats.dead_branches_removed += 1
                i += 2
                continue
            # LOAD x; STORE x  (no-op round trip)
            if (op in _LOAD and nxt is not None
                    and _instr_op(nxt) in _STORE
                    and _instr_arg(nxt) == arg):
                self.stats.peephole_rewrites += 1
                i += 2
                continue
            # LOAD/LOAD_CONST; POP
            if (op in _LOAD | _LOAD_CONST and nxt is not None
                    and _instr_op(nxt) in _POP):
                self.stats.peephole_rewrites += 1
                i += 2
                continue
            # STORE x; LOAD x; POP  -> STORE x
            if (op in _STORE and nxt is not None and nxt2 is not None
                    and _instr_op(nxt) in _LOAD
                    and _instr_arg(nxt) == arg
                    and _instr_op(nxt2) in _POP):
                out.append((i, instrs[i]))
                self.stats.peephole_rewrites += 1
                i += 3
                continue
            # unconditional jump to the very next instruction
            if op in _UNCOND_JUMPS and isinstance(arg, int) \
                    and arg == i + 1:
                self.stats.peephole_rewrites += 1
                i += 1
                continue
            out.append((i, instrs[i]))
            i += 1
        return self._remap_targets(out, n)

    @staticmethod
    def _remap_targets(out: list, old_len: int) -> list:
        """Rewrite numeric jump targets to new indices.

        A target pointing at a deleted instruction maps to the next
        surviving instruction (the fused instruction keeps the old
        index of the pattern's first instruction, so targets into the
        middle of a fused pattern land on the fused result's successor
        only when the pattern was fully deleted)."""
        old_to_new: dict = {}
        for new_idx, (old_idx, _) in enumerate(out):
            old_to_new[old_idx] = new_idx
        surviving = sorted(old_to_new)

        def map_target(t: int) -> int:
            if t in old_to_new:
                return old_to_new[t]
            for s in surviving:            # next surviving instruction
                if s > t:
                    return old_to_new[s]
            return len(out)                # jump to end

        result = []
        for _, instr in out:
            if _instr_op(instr) in _JUMP_OPS:
                arg = _instr_arg(instr)
                if isinstance(arg, int) and not isinstance(arg, bool):
                    instr = _with_arg(instr, map_target(arg))
            result.append(instr)
        return result

    # -- jump threading -------------------------------------------------------
    def _thread_jumps(self, instrs: list) -> list:
        labels = {}
        for idx, instr in enumerate(instrs):
            if _instr_op(instr) == "LABEL":
                labels[_instr_arg(instr)] = idx

        def resolve(target: Any) -> Any:
            seen: set = set()
            cur = target
            while True:
                idx = cur if isinstance(cur, int) else labels.get(cur)
                if idx is None or idx in seen or not 0 <= idx < len(instrs):
                    return cur
                seen.add(idx)
                if _instr_op(instrs[idx]) in _UNCOND_JUMPS:
                    nxt = _instr_arg(instrs[idx])
                    if nxt == cur:
                        return cur
                    cur = nxt
                    continue
                return cur

        out = []
        for instr in instrs:
            if _instr_op(instr) in _JUMP_OPS:
                target = _instr_arg(instr)
                threaded = resolve(target)
                if threaded != target:
                    self.stats.jumps_threaded += 1
                    instr = _with_arg(instr, threaded)
            out.append(instr)
        return out


def optimize_bytecode(instructions: list) -> tuple:
    """Peephole-optimize bytecode; return ``(instructions, stats)``."""
    opt = PeepholeOptimizer()
    result = opt.optimize(instructions)
    return result, opt.stats
