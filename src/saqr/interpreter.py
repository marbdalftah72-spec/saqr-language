"""Tree-walking interpreter for the Saqr educational compiler/interpreter lab.

Public API
----------
>>> out = []
>>> interp = Interpreter(output=out)
>>> interp.run('let x = 5; print(x * 2);')
>>> out
['10']
>>> interp.evaluate('x + 1')
6

``Interpreter(output=...)`` accepts:

* ``None`` (default) -- ``print`` writes to real stdout;
* a ``list`` -- each printed line is appended as a string (no trailing
  newline), which is what tests and embedders usually want;
* a callable -- called once per printed line;
* a file-like object with ``write`` -- receives ``line + "\\n"``.

``step_limit=`` (alias ``max_steps=``) caps the number of statements /
expressions executed; exceeding it raises
:class:`~saqr.values.StepLimitExceeded`.  This makes ``while true {}``
safe to run in tests and sandboxes.

AST adapter
-----------
The lexer/parser/AST live in ``saqr.lexer`` / ``saqr.parser`` /
``saqr.ast_nodes`` (a sibling module).  Rather than hard-coding one
exact node layout, this interpreter dispatches on the node *class name*
and reads fields through alias tables (``callee``/``func``/``function``,
``args``/``arguments``, ``initializer``/``value``/``init`` ...).  Any
reasonable dataclass-style AST for the Saqr grammar therefore works,
including the small built-in fallback parser at the bottom of this file
that is used only when ``saqr.parser`` is not importable yet.

Lab example-syntax semantics (summary)
----------------------------
* Lexical scoping; closures capture variables **by reference**.
* ``let`` declares in the current scope; plain assignment walks outward
  to the scope that declared the name (error if none did).
* Truthiness: ``false``, ``null``, ``0``, ``0.0``, ``""``, ``[]`` and
  ``{}`` are falsy; everything else is truthy.
* ``/`` is float division (``7 / 2 == 3.5``, ``6 / 3 == 2.0``);
  ``%`` is modulo with the sign of the divisor (Python style).
  Division/modulo by zero is a runtime error, never a crash.
* ``+`` concatenates strings (stringifying the other side), adds
  numbers, and concatenates arrays into a *new* array.  ``*`` repeats
  strings/arrays by an integer count.
* ``==`` is structural for arrays/maps; ``true == 1`` is ``false``.
* ``&&``/``||`` short-circuit and return the deciding operand.
* Classes: ``class Point { fn init(self, x, y) { ... } }``; calling a
  class creates an instance and runs ``init``.  Single inheritance via
  ``extends`` when the parser produces a superclass; ``super.method()``
  is supported when the parser produces a super node.
* ``for x in iterable`` iterates arrays, strings (characters), maps
  (keys) and ``range(...)`` results.  ``break``/``continue`` work in
  both loop forms.
* ``import "math";`` binds a ``math`` map of numeric helpers.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence

from .values import (
    BoundMethod,
    BuiltinFunction,
    SaqrClass,
    SaqrError,
    SaqrFunction,
    SaqrInstance,
    SaqrRuntimeError,
    SaqrSyntaxError,
    StepLimitExceeded,
    hashable_key,
    is_integer,
    is_number,
    is_truthy,
    stringify,
    type_name,
    values_equal,
)

__all__ = ["Interpreter", "Environment", "interpret", "SaqrRuntimeError"]


# ---------------------------------------------------------------------------
# Control-flow signals (internal; never escape the interpreter)
# ---------------------------------------------------------------------------


class _ReturnSignal(Exception):
    __slots__ = ("value",)

    def __init__(self, value: Any) -> None:
        self.value = value


class _BreakSignal(Exception):
    pass


class _ContinueSignal(Exception):
    pass


# ---------------------------------------------------------------------------
# Environments / scopes
# ---------------------------------------------------------------------------


class Environment:
    """One lexical scope: a name->value table plus an enclosing scope.

    Closures keep a reference to the Environment object itself, which is
    what makes capture-by-reference (and therefore counters, shared
    state between sibling closures, and recursion) work.
    """

    __slots__ = ("values", "enclosing")

    def __init__(self, enclosing: Optional["Environment"] = None) -> None:
        self.values: Dict[str, Any] = {}
        self.enclosing = enclosing

    def define(self, name: str, value: Any) -> Any:
        """Declare ``name`` in *this* scope (shadowing any outer one)."""
        self.values[name] = value
        return value

    def get(self, name: str, line: Optional[int] = None) -> Any:
        env: Optional[Environment] = self
        while env is not None:
            if name in env.values:
                return env.values[name]
            env = env.enclosing
        raise SaqrRuntimeError("undefined variable '%s'" % name, line)

    def assign(self, name: str, value: Any, line: Optional[int] = None) -> Any:
        """Assign to the nearest enclosing scope that declared ``name``."""
        env: Optional[Environment] = self
        while env is not None:
            if name in env.values:
                env.values[name] = value
                return value
            env = env.enclosing
        raise SaqrRuntimeError(
            "cannot assign to undefined variable '%s' (declare it with 'let' first)"
            % name,
            line,
        )

    def lookup_env(self, name: str) -> Optional["Environment"]:
        env: Optional[Environment] = self
        while env is not None:
            if name in env.values:
                return env
            env = env.enclosing
        return None

    def child(self) -> "Environment":
        return Environment(self)

    def __contains__(self, name: str) -> bool:
        return self.lookup_env(name) is not None

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<Environment %s>" % sorted(self.values)


# ---------------------------------------------------------------------------
# AST adapter: node kind + field access tolerant of naming variants
# ---------------------------------------------------------------------------

#: Class-name (lower-cased, suffixes stripped) -> canonical kind.
_KIND_ALIASES = {
    "program": "program",
    "module": "program",
    "block": "block",
    "blockstmt": "block",
    "let": "let",
    "letdecl": "let",
    "vardecl": "let",
    "variabledecl": "let",
    "declaration": "let",
    "fn": "function_decl",
    "fndecl": "function_decl",
    "functiondecl": "function_decl",
    "functiondeclaration": "function_decl",
    "funcdecl": "function_decl",
    "class": "class_decl",
    "classdecl": "class_decl",
    "classdeclaration": "class_decl",
    "method": "function_decl",
    "methoddecl": "function_decl",
    "return": "return",
    "returnstmt": "return",
    "if": "if",
    "ifstmt": "if",
    "while": "while",
    "whilestmt": "while",
    "for": "for",
    "forstmt": "for",
    "foreach": "for",
    "break": "break",
    "breakstmt": "break",
    "continue": "continue",
    "continuestmt": "continue",
    "exprstmt": "expr_stmt",
    "expressionstmt": "expr_stmt",
    "import": "import",
    "importstmt": "import",
    "literal": "literal",
    "number": "literal",
    "string": "literal",
    "boolean": "literal",
    "null": "literal",
    "identifier": "identifier",
    "variable": "identifier",
    "name": "identifier",
    "binary": "binary",
    "binaryexpr": "binary",
    "binop": "binary",
    "logical": "binary",
    "logicalexpr": "binary",
    "unary": "unary",
    "unaryexpr": "unary",
    "call": "call",
    "callexpr": "call",
    "assign": "assign",
    "assignment": "assign",
    "assignexpr": "assign",
    "augassign": "assign",
    "compoundassign": "assign",
    "index": "index",
    "indexexpr": "index",
    "subscript": "index",
    "member": "member",
    "memberexpr": "member",
    "get": "member",
    "getexpr": "member",
    "property": "member",
    "set": "assign",
    "setexpr": "assign",
    "array": "array",
    "arrayliteral": "array",
    "list": "array",
    "listliteral": "array",
    "map": "map",
    "mapliteral": "map",
    "dict": "map",
    "dictliteral": "map",
    "objectliteral": "map",
    "lambda": "lambda",
    "lambdaexpr": "lambda",
    "anonymousfunction": "lambda",
    "functionexpr": "lambda",
    "closure": "lambda",
    "super": "super",
    "superexpr": "super",
    "this": "identifier",
    "self": "identifier",
    "grouping": "grouping",
    "paren": "grouping",
    "conditional": "conditional",
    "ternary": "conditional",
}

#: Field-name aliases, canonical name first.
_FIELD_ALIASES = {
    "statements": ("statements", "body", "items", "children", "decls", "declarations"),
    "body": ("body", "statements", "block", "then_branch", "then"),
    "name": ("name", "identifier", "id", "var_name", "variable"),
    "initializer": ("initializer", "value", "init", "expr", "expression"),
    "value": ("value", "expr", "expression", "initializer", "literal"),
    "params": ("params", "parameters", "args", "arguments"),
    "args": ("args", "arguments", "params", "parameters"),
    "callee": ("callee", "func", "function", "target", "object", "expr", "expression"),
    "left": ("left", "lhs", "a", "first"),
    "right": ("right", "rhs", "b", "second"),
    "operator": ("operator", "op", "oper", "symbol"),
    "operand": ("operand", "expr", "expression", "value", "argument", "right"),
    "condition": ("condition", "cond", "test", "predicate"),
    "then_branch": ("then_branch", "then", "consequent", "body", "if_branch"),
    "else_branch": ("else_branch", "else_", "otherwise", "alternate", "alternative", "else_body"),
    "iterable": ("iterable", "collection", "source", "expr", "expression", "range"),
    "variable": ("variable", "var_name", "name", "identifier", "item", "loop_var"),
    "target": ("target", "lhs", "left", "dest", "destination", "object"),
    "object": ("object", "obj", "target", "expr", "expression", "receiver", "instance"),
    "index": ("index", "key", "subscript", "expr"),
    "property": ("property", "name", "member", "field", "attr", "attribute"),
    "elements": ("elements", "items", "values", "entries", "elems"),
    "pairs": ("pairs", "entries", "items", "properties", "fields"),
    "methods": ("methods", "members", "body", "functions"),
    "superclass": ("superclass", "base", "base_class", "extends", "parent", "super_class", "inherits"),
    "path": ("path", "module", "name", "source", "file"),
    "increment": ("increment", "update", "step", "incr"),
}


def _node_kind(node: Any) -> str:
    """Canonical kind string for an AST node of unknown provenance."""
    kind = getattr(node, "kind", None)
    if isinstance(kind, str) and kind:
        return _KIND_ALIASES.get(kind.lower().replace("_", ""), kind.lower())
    if isinstance(node, dict):
        raw = node.get("kind") or node.get("type") or ""
        return _KIND_ALIASES.get(str(raw).lower().replace("_", ""), str(raw).lower())
    name = type(node).__name__
    lowered = name.lower()
    for suffix in ("statement", "expression", "stmt", "expr", "node"):
        if lowered.endswith(suffix) and len(lowered) > len(suffix):
            lowered = lowered[: -len(suffix)]
            break
    return _KIND_ALIASES.get(lowered.replace("_", ""), lowered)


def _field(node: Any, canonical: str, default: Any = None) -> Any:
    """Read ``canonical`` field from ``node`` trying every known alias."""
    for alias in _FIELD_ALIASES.get(canonical, (canonical,)):
        if isinstance(node, dict):
            if alias in node:
                return node[alias]
        elif hasattr(node, alias):
            return getattr(node, alias)
    return default


def _line_of(node: Any) -> Optional[int]:
    for attr in ("line", "lineno", "line_number"):
        value = node.get(attr) if isinstance(node, dict) else getattr(node, attr, None)
        if isinstance(value, int):
            return value
    token = getattr(node, "token", None)
    if token is not None:
        value = getattr(token, "line", None)
        if isinstance(value, int):
            return value
    return None


def _name_of(value: Any) -> Optional[str]:
    """Coerce a name-ish AST fragment (str / token / identifier) to str."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    for attr in ("name", "lexeme", "value", "text", "identifier"):
        inner = getattr(value, attr, None)
        if isinstance(inner, str):
            return inner
    return None


def _operator_of(node: Any) -> str:
    """Coerce an operator fragment (str / token / enum) to its symbol."""
    op = _field(node, "operator")
    if op is None:
        return ""
    if isinstance(op, str):
        return _OPERATOR_WORDS.get(op, op)
    for attr in ("lexeme", "value", "symbol", "name", "type"):
        inner = getattr(op, attr, None)
        if isinstance(inner, str) and inner:
            return _OPERATOR_WORDS.get(inner, inner)
        if inner is not None and not isinstance(inner, str):
            text = getattr(inner, "name", None) or getattr(inner, "value", None)
            if isinstance(text, str):
                return _OPERATOR_WORDS.get(text, text)
    return str(op)


_OPERATOR_WORDS = {
    "PLUS": "+", "MINUS": "-", "STAR": "*", "SLASH": "/", "PERCENT": "%",
    "EQUAL": "=", "EQUAL_EQUAL": "==", "BANG_EQUAL": "!=", "BANG": "!",
    "LESS": "<", "LESS_EQUAL": "<=", "GREATER": ">", "GREATER_EQUAL": ">=",
    "AND": "&&", "OR": "||", "PLUS_EQUAL": "+=", "MINUS_EQUAL": "-=",
    "STAR_EQUAL": "*=", "SLASH_EQUAL": "/=", "PERCENT_EQUAL": "%=",
    "and": "&&", "or": "||", "not": "!",
}


# ---------------------------------------------------------------------------
# The interpreter
# ---------------------------------------------------------------------------


class Interpreter:
    """Tree-walking interpreter for Saqr programs.

    Parameters
    ----------
    output:
        Where ``print`` goes: ``None`` (stdout), a list to append lines
        to, a callable taking one line, or a file-like with ``write``.
    step_limit / max_steps:
        Optional cap on executed statements+expressions.  ``None``
        (default) means unlimited.
    globals:
        Optional dict of extra names pre-defined in the global scope
        (handy for embedding/tests).
    """

    def __init__(
        self,
        output: Any = None,
        step_limit: Optional[int] = None,
        max_steps: Optional[int] = None,
        globals: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.output = output
        self.step_limit = step_limit if step_limit is not None else max_steps
        self.steps = 0
        self.globals = Environment()
        self.environment = self.globals
        self._install_builtins()
        if globals:
            for name, value in globals.items():
                self.globals.define(name, value)

    # -- output -----------------------------------------------------------

    def emit(self, line: str) -> None:
        """Send one printed line to the configured output sink."""
        sink = self.output
        if sink is None:
            sys.stdout.write(line + "\n")
        elif isinstance(sink, list):
            sink.append(line)
        elif callable(sink):
            sink(line)
        elif hasattr(sink, "write"):
            sink.write(line + "\n")
        else:  # pragma: no cover - defensive
            raise TypeError("unsupported output sink: %r" % (sink,))

    # -- step accounting ----------------------------------------------------

    def _tick(self, line: Optional[int] = None) -> None:
        self.steps += 1
        if self.step_limit is not None and self.steps > self.step_limit:
            raise StepLimitExceeded(
                "step limit of %d exceeded (possible infinite loop)"
                % self.step_limit,
                line,
            )

    # -- public entry points ------------------------------------------------

    def run(self, source: str) -> Any:
        """Parse and execute ``source``; return the last expression value.

        State persists across calls, so a REPL can ``run`` line by line
        and later lines see earlier ``let`` declarations.
        """
        program = _parse_source(source)
        return self.run_ast(program)

    def run_ast(self, program: Any) -> Any:
        """Execute an already-parsed program node; return its last value."""
        self.steps = 0
        try:
            return self._execute(program, self.globals)
        except _ReturnSignal as signal:
            # A top-level `return` simply ends the program.
            return signal.value
        except (_BreakSignal, _ContinueSignal):
            raise SaqrRuntimeError("'break'/'continue' outside of a loop")
        except RecursionError:
            raise SaqrRuntimeError(
                "maximum recursion depth exceeded (stack overflow)"
            )

    def evaluate(self, source_or_node: Any) -> Any:
        """Evaluate one expression (source text or AST node) and return it."""
        self.steps = 0
        if isinstance(source_or_node, str):
            node = _parse_expression(source_or_node)
        else:
            node = source_or_node
        try:
            return self._evaluate(node, self.globals)
        except RecursionError:
            raise SaqrRuntimeError(
                "maximum recursion depth exceeded (stack overflow)"
            )

    #: Alias matching the spelling some embedders expect.
    eval = evaluate

    def get_global(self, name: str, default: Any = None) -> Any:
        try:
            return self.globals.get(name)
        except SaqrRuntimeError:
            return default

    # -- statement execution --------------------------------------------------

    def _execute(self, node: Any, env: Environment) -> Any:
        """Execute one statement; return its value (for expr statements)."""
        if node is None:
            return None
        if isinstance(node, (list, tuple)):
            result = None
            for stmt in node:
                result = self._execute(stmt, env)
            return result
        self._tick(_line_of(node))
        kind = _node_kind(node)
        handler = self._STATEMENT_HANDLERS.get(kind)
        if handler is not None:
            return handler(self, node, env)
        # Anything else is treated as an expression statement.
        return self._evaluate(node, env)

    def _execute_block(self, statements: Sequence[Any], env: Environment) -> Any:
        result = None
        for stmt in statements or []:
            result = self._execute(stmt, env)
        return result

    def _statements_of(self, node: Any) -> List[Any]:
        stmts = _field(node, "statements")
        if stmts is None:
            return []
        if isinstance(stmts, (list, tuple)):
            return list(stmts)
        return [stmts]

    def _body_statements(self, node: Any) -> List[Any]:
        """Statements of a body that may be a Block node or a raw list."""
        body = _field(node, "body")
        if body is None:
            return []
        if isinstance(body, (list, tuple)):
            return list(body)
        if _node_kind(body) == "block":
            return self._statements_of(body)
        return [body]

    # Individual statement kinds -------------------------------------------

    def _exec_program(self, node: Any, env: Environment) -> Any:
        return self._execute_block(self._statements_of(node), env)

    def _exec_block(self, node: Any, env: Environment) -> Any:
        return self._execute_block(self._statements_of(node), env.child())

    def _exec_expr_stmt(self, node: Any, env: Environment) -> Any:
        expr = _field(node, "value")
        if expr is None:
            expr = node
        return self._evaluate(expr, env)

    def _exec_let(self, node: Any, env: Environment) -> Any:
        name = _name_of(_field(node, "name"))
        if name is None:
            raise SaqrRuntimeError("variable declaration without a name", _line_of(node))
        initializer = _field(node, "initializer")
        value = self._evaluate(initializer, env) if initializer is not None else None
        env.define(name, value)
        return value

    def _exec_function_decl(self, node: Any, env: Environment) -> Any:
        name = _name_of(_field(node, "name"))
        function = SaqrFunction(name, node, env)
        if name:
            env.define(name, function)
        return function

    def _exec_class_decl(self, node: Any, env: Environment) -> Any:
        line = _line_of(node)
        name = _name_of(_field(node, "name")) or "<anonymous class>"
        superclass = None
        super_node = _field(node, "superclass")
        if super_node is not None:
            if isinstance(super_node, str):
                superclass = env.get(super_node, line)
            else:
                superclass = self._evaluate(super_node, env)
            if not isinstance(superclass, SaqrClass):
                raise SaqrRuntimeError(
                    "superclass of '%s' is not a class (got %s)"
                    % (name, type_name(superclass)),
                    line,
                )
        methods: Dict[str, SaqrFunction] = {}
        raw_methods = _field(node, "methods") or []
        if isinstance(raw_methods, dict):
            raw_methods = list(raw_methods.values())
        for method_node in raw_methods:
            method_name = _name_of(_field(method_node, "name"))
            if method_name is None:
                continue
            methods[method_name] = SaqrFunction(
                method_name,
                method_node,
                env,
                is_initializer=(method_name == "init"),
            )
        klass = SaqrClass(name, superclass, methods)
        env.define(name, klass)
        return klass

    def _exec_return(self, node: Any, env: Environment) -> Any:
        value_node = _field(node, "value")
        value = self._evaluate(value_node, env) if value_node is not None else None
        raise _ReturnSignal(value)

    def _exec_if(self, node: Any, env: Environment) -> Any:
        condition = self._evaluate(_field(node, "condition"), env)
        if is_truthy(condition):
            return self._execute_branch(_field(node, "then_branch"), env)
        else_branch = _field(node, "else_branch")
        if else_branch is not None:
            return self._execute_branch(else_branch, env)
        return None

    def _execute_branch(self, branch: Any, env: Environment) -> Any:
        """Execute an if/loop branch, giving blocks their own scope."""
        if branch is None:
            return None
        if isinstance(branch, (list, tuple)):
            return self._execute_block(list(branch), env.child())
        if _node_kind(branch) == "block":
            return self._execute_block(self._statements_of(branch), env.child())
        return self._execute(branch, env)

    def _exec_while(self, node: Any, env: Environment) -> Any:
        condition_node = _field(node, "condition")
        body = _field(node, "body")
        result = None
        while is_truthy(self._evaluate(condition_node, env)):
            self._tick(_line_of(node))
            try:
                result = self._execute_branch(body, env)
            except _BreakSignal:
                break
            except _ContinueSignal:
                continue
        return result

    def _exec_for(self, node: Any, env: Environment) -> Any:
        line = _line_of(node)
        iterable_node = _field(node, "iterable")
        var_name = _name_of(_field(node, "variable"))
        body = _field(node, "body")
        if iterable_node is None or var_name is None:
            # C-style for (init; condition; increment) if the parser
            # produces one: fields initializer/condition/increment.
            return self._exec_c_style_for(node, env)
        iterable = self._evaluate(iterable_node, env)
        items = self._iterate(iterable, line)
        result = None
        for item in items:
            self._tick(line)
            loop_env = env.child()
            loop_env.define(var_name, item)
            try:
                result = self._execute_branch(body, loop_env)
            except _BreakSignal:
                break
            except _ContinueSignal:
                continue
        return result

    def _exec_c_style_for(self, node: Any, env: Environment) -> Any:
        loop_env = env.child()
        initializer = _field(node, "initializer")
        if initializer is not None:
            self._execute(initializer, loop_env)
        condition_node = _field(node, "condition")
        increment = _field(node, "increment")
        body = _field(node, "body")
        result = None
        while condition_node is None or is_truthy(
            self._evaluate(condition_node, loop_env)
        ):
            self._tick(_line_of(node))
            try:
                result = self._execute_branch(body, loop_env)
            except _BreakSignal:
                break
            except _ContinueSignal:
                pass
            if increment is not None:
                self._execute(increment, loop_env)
        return result

    def _iterate(self, iterable: Any, line: Optional[int]) -> List[Any]:
        if isinstance(iterable, list):
            return list(iterable)  # snapshot: body may mutate the array
        if isinstance(iterable, str):
            return list(iterable)
        if isinstance(iterable, dict):
            return list(iterable.keys())
        raise SaqrRuntimeError(
            "value of type %s is not iterable" % type_name(iterable), line
        )

    def _exec_break(self, node: Any, env: Environment) -> Any:
        raise _BreakSignal()

    def _exec_continue(self, node: Any, env: Environment) -> Any:
        raise _ContinueSignal()

    def _exec_import(self, node: Any, env: Environment) -> Any:
        line = _line_of(node)
        raw_path = _field(node, "path")
        path = _name_of(raw_path)
        if path is None and raw_path is not None:
            evaluated = self._evaluate(raw_path, env)
            path = evaluated if isinstance(evaluated, str) else None
        if not path:
            raise SaqrRuntimeError("import without a module name", line)
        module = _load_builtin_module(path)
        if module is None:
            raise SaqrRuntimeError("unknown module '%s'" % path, line)
        bind_name = path.replace("\\", "/").rstrip("/").split("/")[-1]
        if bind_name.endswith(".saqr"):
            bind_name = bind_name[: -len(".saqr")]
        env.define(bind_name, module)
        return module

    _STATEMENT_HANDLERS: Dict[str, Callable[..., Any]] = {}
