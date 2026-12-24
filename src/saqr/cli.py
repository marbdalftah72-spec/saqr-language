"""Command line interface for the Saqr (صقر) educational compiler/interpreter lab.

Usage
-----
    saqr run   file.saqr [--vm | --interp] [--optimize] [--time]
    saqr repl  [--vm | --interp]
    saqr check file.saqr [--ast]
    saqr dis   file.saqr [--optimize]
    saqr bench file.saqr [-n ITERATIONS] [--vm | --interp] [--optimize]
    saqr eval  "print(1 + 2);"
    saqr serve [--host 127.0.0.1] [--port 8765]
    saqr --version | --help
    saqr file.saqr            (shorthand for ``saqr run file.saqr``)

Exit codes
----------
    0  success
    1  the program raised a lex/parse/runtime error
    2  usage error (bad flags, missing/unreadable file)
    3  a required backend component (interpreter / VM / parser /
       compiler) is not available in this installation

Backend adaptation
------------------
The interpreter, VM, parser and compiler live in sibling modules owned
by other builders.  This module deliberately codes against the
*documented* API and probes a few reasonable variations at runtime so
the CLI keeps working whichever exact shape those modules take:

* interpreter : ``saqr.interpreter.Interpreter(output).run(source)``
  (also ``interpret`` / ``execute``; ``output`` may be a callable, a
  file-like object, or omitted entirely -- ``print`` is captured too)
* VM          : ``saqr.compiler.compile_source(source)`` feeding
  ``saqr.vm.VM(output).run(chunk)`` (also ``interpret`` / ``execute``)
* parser      : ``saqr.parser.parse(source)`` or
  ``Parser(source).parse()`` / ``Parser(Lexer(source).tokenize()).parse()``
* optimizer   : ``saqr.optimizer.optimize(node_or_chunk)`` (optional)
* disassembler: ``saqr.compiler.disassemble(chunk)``,
  ``saqr.vm.disassemble(chunk)`` or ``chunk.disassemble()``

If none of those exist yet, every command that needs one fails
cleanly with exit code 3 and an explanatory message instead of a
traceback.  ``--help`` / ``--version`` / argument and file errors
always work.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import importlib
import io
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

__all__ = [
    "VERSION",
    "EXIT_OK",
    "EXIT_PROGRAM_ERROR",
    "EXIT_USAGE",
    "EXIT_BACKEND_MISSING",
    "BackendUnavailable",
    "Backend",
    "load_backend",
    "format_value",
    "format_ast",
    "format_bytecode",
    "format_error",
    "build_parser",
    "main",
    "handle_api_run",
    "serve_playground",
]

VERSION = "0.1.0"

EXIT_OK = 0
EXIT_PROGRAM_ERROR = 1
EXIT_USAGE = 2
EXIT_BACKEND_MISSING = 3

BANNER = f"Saqr صقر {VERSION} — an educational compiler lab with let/fn/class/closures in its example syntax"


class BackendUnavailable(RuntimeError):
    """Raised when a needed sibling module (interp/VM/parser) is absent."""


# ---------------------------------------------------------------------------
# Small formatting helpers (shared with repl.py and the playground API)
# ---------------------------------------------------------------------------

def format_value(value: Any) -> str:
    """Render a Saqr value the way ``print`` / the REPL echo should."""
    if value is None:
        return "nil"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e16:
        return str(int(value))
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(format_value(v) for v in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(
            f"{format_value(k)}: {format_value(v)}" for k, v in value.items()
        )
        return "{" + inner + "}"
    # Objects from the interpreter/VM often define a friendly __str__.
    text = str(value)
    return text if text else repr(value)


def _is_ast_node(value: Any) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)


def format_ast(node: Any, indent: int = 0) -> str:
    """Pretty-print an AST of dataclasses / dicts / lists as a tree."""
    pad = "  " * indent
    if node is None:
        return pad + "nil"
    if isinstance(node, (str, int, float, bool)):
        return pad + repr(node)
    if isinstance(node, (list, tuple)):
        if not node:
            return pad + "[]"
        lines = [pad + "["]
        for item in node:
            lines.append(format_ast(item, indent + 1) + ",")
        lines.append(pad + "]")
        return "\n".join(lines)
    if isinstance(node, dict):
        if not node:
            return pad + "{}"
        lines = [pad + "{"]
        for key, val in node.items():
            rendered = format_ast(val, indent + 1).lstrip()
            lines.append(f"{pad}  {key!r}: {rendered}")
        lines.append(pad + "}")
        return "\n".join(lines)
    if _is_ast_node(node):
        fields = [
            (f.name, getattr(node, f.name))
            for f in dataclasses.fields(node)
            if f.name not in ("line", "column", "col", "span", "token")
        ]
        name = type(node).__name__
        if not fields:
            return pad + name
        lines = [pad + name + "("]
        for fname, fval in fields:
            if isinstance(fval, (str, int, float, bool)) or fval is None:
                lines.append(f"{pad}  {fname}={fval!r},")
            else:
                rendered = format_ast(fval, indent + 1)
                lines.append(f"{pad}  {fname}=")
                lines.append(rendered + ",")
        lines.append(pad + ")")
        return "\n".join(lines)
    if hasattr(node, "__dict__") and vars(node):
        lines = [pad + type(node).__name__ + "("]
        for key, val in sorted(vars(node).items()):
            if key.startswith("_") or key in ("line", "column", "col"):
                continue
            if isinstance(val, (str, int, float, bool)) or val is None:
                lines.append(f"{pad}  {key}={val!r},")
            else:
                lines.append(f"{pad}  {key}=")
                lines.append(format_ast(val, indent + 1) + ",")
        lines.append(pad + ")")
        return "\n".join(lines)
    return pad + repr(node)


def format_bytecode(chunk: Any) -> str:
    """Render a compiled chunk / instruction list as readable text."""
    if chunk is None:
        return "<no bytecode>"
    if isinstance(chunk, str):
        return chunk
    for attr in ("disassemble", "dis", "dump", "to_string"):
        fn = getattr(chunk, attr, None)
        if callable(fn):
            try:
                out = fn()
            except TypeError:
                continue
            if isinstance(out, str) and out.strip():
                return out
    instructions = None
    for attr in ("instructions", "code", "bytecode", "ops"):
        val = getattr(chunk, attr, None)
        if isinstance(val, (list, tuple)):
            instructions = val
            break
    if instructions is None and isinstance(chunk, (list, tuple)):
        instructions = chunk
    if instructions is not None:
        lines = []
        constants = getattr(chunk, "constants", None)
        if constants:
            lines.append("constants:")
            for i, const in enumerate(constants):
                lines.append(f"  {i:4d}  {format_value(const)!r}")
            lines.append("code:")
        for i, ins in enumerate(instructions):
            lines.append(f"  {i:4d}  {_format_instruction(ins)}")
        return "\n".join(lines) if lines else "<empty chunk>"
    return repr(chunk)


def _format_instruction(ins: Any) -> str:
    if isinstance(ins, (list, tuple)):
        return " ".join(format_value(part) for part in ins)
    op = getattr(ins, "op", None) or getattr(ins, "opcode", None) \
        or getattr(ins, "name", None)
    if op is not None:
        operand = getattr(ins, "operand", None)
        if operand is None:
            operand = getattr(ins, "arg", None)
        name = getattr(op, "name", op)
        return f"{name}" + (f" {format_value(operand)}" if operand is not None else "")
    return str(ins)


def format_error(exc: BaseException) -> str:
    """Render an exception, preferring Saqr's own rich diagnostic."""
    fmt = getattr(exc, "format", None)
    if callable(fmt):
        try:
            text = fmt()
            if isinstance(text, str) and text.strip():
                return text
        except Exception:
            pass
    kind = type(exc).__name__
    message = str(exc) or kind
    if message.startswith(kind):
        return message
    return f"{kind}: {message}"


# ---------------------------------------------------------------------------
# Backend adapter
# ---------------------------------------------------------------------------

def _import(name: str):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def _first_attr(module: Any, names: Sequence[str]) -> Any:
    if module is None:
        return None
    for name in names:
        val = getattr(module, name, None)
        if val is not None:
            return val
    return None


def _construct(cls: Any, output_fn: Callable[[str], None]) -> Any:
    """Instantiate Interpreter/VM trying the documented shapes in order."""
    attempts = [
        lambda: cls(output=output_fn),
        lambda: cls(output_fn),
        lambda: cls(stdout=output_fn),
        lambda: cls(),
    ]
    last: Optional[Exception] = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as exc:  # wrong signature -> try the next shape
            last = exc
    raise BackendUnavailable(f"could not construct {cls!r}: {last}")


def _call_first(obj: Any, names: Sequence[str], *args: Any) -> Any:
    for name in names:
        fn = getattr(obj, name, None)
        if callable(fn):
            return fn(*args)
    raise BackendUnavailable(
        f"{type(obj).__name__} has none of the expected methods {list(names)}"
    )


class Backend:
    """A session with one execution engine (interpreter or VM).

    A fresh ``Backend`` is a fresh program run; reusing one (as the
    REPL does) keeps the interpreter's global environment alive, which
    is what gives the REPL its persistent variables.
    """

    def __init__(self, mode: str = "interp", optimize: bool = False) -> None:
        if mode not in ("interp", "vm"):
            raise ValueError(f"unknown mode {mode!r} (expected 'interp' or 'vm')")
        self.mode = mode
        self.optimize = optimize
        self._buffer = io.StringIO()
        self._engine: Any = None        # Interpreter or VM instance
        self._compiler_mod: Any = None
        self._vm_mod: Any = None
        self._parser_mod: Any = None
        self._lexer_mod: Any = None
        self._optimizer_mod: Any = None
        self._probed = False
        #: names the user has defined (fallback for :vars)
        self.defined_names: dict[str, Any] = {}

    # -- discovery ------------------------------------------------------
    def _probe(self) -> None:
        if self._probed:
            return
        self._probed = True
        pkg = __package__ or "saqr"
        self._parser_mod = _import(f"{pkg}.parser")
        self._lexer_mod = _import(f"{pkg}.lexer")
        self._compiler_mod = _import(f"{pkg}.compiler")
        self._vm_mod = _import(f"{pkg}.vm")
        self._optimizer_mod = _import(f"{pkg}.optimizer")

    @property
    def has_parser(self) -> bool:
        self._probe()
        return self._parser_mod is not None

    @property
    def has_compiler(self) -> bool:
        self._probe()
        return self._compiler_mod is not None

    def _output(self, text: Any) -> None:
        s = text if isinstance(text, str) else format_value(text)
        self._buffer.write(s if s.endswith("\n") else s + "\n")

    def _get_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        self._probe()
        pkg = __package__ or "saqr"
        if self.mode == "vm":
            cls = _first_attr(self._vm_mod, ["VM", "VirtualMachine", "Machine"])
            if cls is None:
                raise BackendUnavailable(
                    "the Saqr VM (saqr.vm.VM) is not available in this "
                    "installation yet; try --interp"
                )
        else:
            mod = _import(f"{pkg}.interpreter")
            cls = _first_attr(mod, ["Interpreter", "Evaluator", "Runner"])
            if cls is None:
                raise BackendUnavailable(
                    "the Saqr interpreter (saqr.interpreter.Interpreter) "
                    "is not available in this installation yet"
                )
        self._engine = _construct(cls, self._output)
        return self._engine

    # -- front-end ------------------------------------------------------
    def parse(self, source: str) -> Any:
        """Parse *source* into an AST using whatever parser exists."""
        self._probe()
        mod = self._parser_mod
        if mod is None:
            raise BackendUnavailable(
                "the Saqr parser (saqr.parser) is not available in this "
                "installation yet"
            )
        parse_fn = _first_attr(mod, ["parse", "parse_source", "parse_program"])
        if callable(parse_fn):
            return parse_fn(source)
        parser_cls = _first_attr(mod, ["Parser", "RecursiveDescentParser"])
        if parser_cls is None:
            raise BackendUnavailable("saqr.parser exposes no parse()/Parser")
        # Parser(source).parse()
        try:
            return _call_first(parser_cls(source), ["parse", "parse_program"])
        except TypeError:
            pass
        # Parser(Lexer(source).tokenize()).parse()
        lexer_cls = _first_attr(self._lexer_mod, ["Lexer", "Scanner", "Tokenizer"])
        if lexer_cls is not None:
            tokens = _call_first(
                lexer_cls(source), ["tokenize", "scan_tokens", "tokens", "lex"]
            )
            return _call_first(parser_cls(tokens), ["parse", "parse_program"])
        raise BackendUnavailable("could not drive saqr.parser.Parser")

    def compile(self, source: str) -> Any:
        """Compile *source* to a bytecode chunk."""
        self._probe()
        mod = self._compiler_mod
        if mod is None:
            raise BackendUnavailable(
                "the Saqr compiler (saqr.compiler) is not available in "
                "this installation yet"
            )
        node = source
        if self.optimize:
            node = self._maybe_optimize_source(source)
        compile_fn = _first_attr(
            mod, ["compile_source", "compile_program", "compile"]
        )
        if callable(compile_fn):
            for args in ((node,), (node, self.optimize)):
                try:
                    return compile_fn(*args)
                except TypeError:
                    continue
            return compile_fn(node)
        compiler_cls = _first_attr(mod, ["Compiler", "BytecodeCompiler"])
        if compiler_cls is not None:
            ast = self.parse(source) if isinstance(node, str) else node
            return _call_first(compiler_cls(), ["compile", "compile_program"], ast)
        raise BackendUnavailable("saqr.compiler exposes no compile entry point")

    def _maybe_optimize_source(self, source: str) -> Any:
        """Return optimized AST if an optimizer exists, else the source."""
        fn = _first_attr(self._optimizer_mod, ["optimize", "optimise"])
        if callable(fn) and self.has_parser:
            try:
                return fn(self.parse(source))
            except Exception:
                return source
        return source

    def disassemble(self, source: str) -> str:
        """Compile *source* and return a human-readable listing."""
        chunk = self.compile(source)
        self._probe()
        for mod in (self._compiler_mod, self._vm_mod):
            fn = _first_attr(mod, ["disassemble", "dis", "dump_chunk"])
            if callable(fn):
                try:
                    out = fn(chunk)
                except TypeError:
                    continue
                if isinstance(out, str) and out.strip():
                    return out
        return format_bytecode(chunk)

    # -- execution ------------------------------------------------------
    def run_source(self, source: str) -> tuple[Any, str]:
        """Execute *source*; return ``(result_value, captured_output)``."""
        self._buffer = io.StringIO()
        engine = self._get_engine()
        result: Any = None
        # redirect_stdout so a backend that uses print() is captured
        # into the same buffer the output callback writes to.
        with contextlib.redirect_stdout(self._buffer):
            if self.mode == "vm":
                chunk = self.compile(source)
                result = _call_first(
                    engine, ["run", "interpret", "execute", "run_chunk"], chunk
                )
            else:
                node: Any = source
                if self.optimize:
                    node = self._maybe_optimize_source(source)
                if isinstance(node, str):
                    result = _call_first(
                        engine, ["run", "interpret", "execute", "eval"], node
                    )
                else:  # optimized AST
                    result = _call_first(
                        engine,
                        ["run_ast", "interpret_ast", "execute_ast", "run",
                         "interpret", "execute"],
                        node,
                    )
        self._track_definitions(source)
        return result, self._buffer.getvalue()

    def _track_definitions(self, source: str) -> None:
        import re

        for match in re.finditer(
            r"(?m)^\s*(?:let|fn|class)\s+([A-Za-z_][A-Za-z0-9_]*)", source
        ):
            self.defined_names.setdefault(match.group(1), None)

    def variables(self) -> dict[str, Any]:
        """Best-effort snapshot of user-visible global variables."""
        engine = self._engine
        if engine is not None:
            for attr in ("globals", "global_env", "environment", "env",
                         "scope", "variables", "namespace"):
                val = getattr(engine, attr, None)
                found = _env_to_dict(val)
                if found is not None:
                    merged = dict(self.defined_names)
                    merged.update(found)
                    return merged
        return dict(self.defined_names)

    def reset(self) -> None:
        """Drop the engine so the next run starts with a clean env."""
        self._engine = None
        self.defined_names.clear()


def _env_to_dict(val: Any) -> Optional[dict[str, Any]]:
    if val is None:
        return None
    if isinstance(val, dict):
        return {str(k): v for k, v in val.items() if not str(k).startswith("_")}
    for attr in ("values", "vars", "bindings", "table", "symbols"):
        inner = getattr(val, attr, None)
        if isinstance(inner, dict):
            return {str(k): v for k, v in inner.items()
                    if not str(k).startswith("_")}
    if hasattr(val, "keys") and hasattr(val, "__getitem__"):
        try:
            return {str(k): val[k] for k in val.keys()
                    if not str(k).startswith("_")}
        except Exception:
            return None
    return None


def load_backend(mode: str = "interp", optimize: bool = False) -> Backend:
    """Factory kept separate so tests can monkeypatch it."""
    return Backend(mode=mode, optimize=optimize)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _add_engine_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--vm", action="store_true",
                       help="run on the bytecode VM")
    group.add_argument("--interp", action="store_true",
                       help="run on the tree-walking interpreter (default)")
    parser.add_argument("--optimize", "-O", action="store_true",
                        help="run the optimizer before executing")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="saqr",
        description=BANNER,
        epilog=(
            "exit codes: 0 ok · 1 program error · 2 usage/file error · "
            "3 backend unavailable\n"
            "shorthand: `saqr file.saqr` is the same as `saqr run file.saqr`"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", "-V", action="version",
                        version=f"saqr {VERSION}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p_run = sub.add_parser("run", help="run a .saqr program")
    p_run.add_argument("file", help="path to the .saqr file")
    _add_engine_flags(p_run)
    p_run.add_argument("--time", action="store_true",
                       help="print wall-clock execution time to stderr")
    p_run.add_argument("program_args", nargs=argparse.REMAINDER,
                       help="arguments after `--` (reserved for the program)")

    p_repl = sub.add_parser("repl", help="start the interactive REPL")
    _add_engine_flags(p_repl)
    p_repl.add_argument("--history", metavar="PATH", default=None,
                        help="history file (default ~/.saqr_history)")

    p_check = sub.add_parser("check", help="parse a file and report errors")
    p_check.add_argument("file")
    p_check.add_argument("--ast", action="store_true",
                         help="also print the parsed AST")

    p_dis = sub.add_parser("dis", help="compile and disassemble a file")
    p_dis.add_argument("file")
    p_dis.add_argument("--optimize", "-O", action="store_true",
                       help="optimize before compiling")

    p_bench = sub.add_parser("bench", help="time repeated runs of a file")
    p_bench.add_argument("file")
    _add_engine_flags(p_bench)
    p_bench.add_argument("-n", "--iterations", type=int, default=5,
                         help="number of timed iterations (default 5)")
    p_bench.add_argument("--warmup", type=int, default=1,
                         help="untimed warmup runs (default 1)")

    p_eval = sub.add_parser("eval", help="run a snippet given on the command line")
    p_eval.add_argument("code", help="Saqr source code")
    _add_engine_flags(p_eval)
    p_eval.add_argument("--time", action="store_true",
                        help="print wall-clock execution time to stderr")

    p_serve = sub.add_parser(
        "serve", help="serve the web playground + /api/run backend")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    return parser


def _mode_of(args: argparse.Namespace) -> str:
    return "vm" if getattr(args, "vm", False) else "interp"


def _read_file(path: str, err: Callable[[str], None]) -> Optional[str]:
    p = Path(path)
    if not p.exists():
        err(f"saqr: file not found: {path}")
        return None
    if p.is_dir():
        err(f"saqr: not a file: {path}")
        return None
    try:
        return p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        err(f"saqr: cannot read {path}: {exc}")
        return None


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def _run_source(source: str, args: argparse.Namespace,
                out: Callable[[str], None],
                err: Callable[[str], None]) -> int:
    backend = load_backend(mode=_mode_of(args),
                           optimize=getattr(args, "optimize", False))
    start = time.perf_counter()
    try:
        _result, output = backend.run_source(source)
    except BackendUnavailable as exc:
        err(f"saqr: {exc}")
        return EXIT_BACKEND_MISSING
    except Exception as exc:  # lex/parse/runtime error from the program
        err(format_error(exc))
        return EXIT_PROGRAM_ERROR
    elapsed = time.perf_counter() - start
    if output:
        out(output.rstrip("\n"))
    if getattr(args, "time", False):
        err(f"[saqr] {_mode_of(args)} finished in {elapsed * 1000:.2f} ms")
    return EXIT_OK


def cmd_run(args, out, err) -> int:
    source = _read_file(args.file, err)
    if source is None:
        return EXIT_USAGE
    return _run_source(source, args, out, err)


def cmd_eval(args, out, err) -> int:
    return _run_source(args.code, args, out, err)


def cmd_check(args, out, err) -> int:
    source = _read_file(args.file, err)
    if source is None:
        return EXIT_USAGE
    backend = load_backend()
    try:
        ast = backend.parse(source)
    except BackendUnavailable as exc:
        err(f"saqr: {exc}")
        return EXIT_BACKEND_MISSING
    except Exception as exc:
        err(format_error(exc))
        return EXIT_PROGRAM_ERROR
    out(f"{args.file}: ok")
    if args.ast:
        out(format_ast(ast))
    return EXIT_OK


def cmd_dis(args, out, err) -> int:
    source = _read_file(args.file, err)
    if source is None:
        return EXIT_USAGE
    backend = load_backend(mode="vm", optimize=args.optimize)
    try:
        listing = backend.disassemble(source)
    except BackendUnavailable as exc:
        err(f"saqr: {exc}")
        return EXIT_BACKEND_MISSING
    except Exception as exc:
        err(format_error(exc))
        return EXIT_PROGRAM_ERROR
    out(listing)
    return EXIT_OK


def cmd_bench(args, out, err) -> int:
    source = _read_file(args.file, err)
    if source is None:
        return EXIT_USAGE
    if args.iterations < 1:
        err("saqr: --iterations must be at least 1")
        return EXIT_USAGE
    times: list[float] = []
    output_lines = 0
    total = args.warmup + args.iterations
    for i in range(total):
        backend = load_backend(mode=_mode_of(args), optimize=args.optimize)
        start = time.perf_counter()
        try:
            _result, output = backend.run_source(source)
        except BackendUnavailable as exc:
            err(f"saqr: {exc}")
            return EXIT_BACKEND_MISSING
        except Exception as exc:
            err(format_error(exc))
            return EXIT_PROGRAM_ERROR
        elapsed = time.perf_counter() - start
        if i >= args.warmup:
            times.append(elapsed)
            output_lines = len(output.splitlines())
    ms = [t * 1000 for t in times]
    out(f"bench {args.file}  mode={_mode_of(args)}"
        f"{' optimize' if args.optimize else ''}  "
        f"iterations={args.iterations} warmup={args.warmup}")
    out(f"  min    {min(ms):10.3f} ms")
    out(f"  median {statistics.median(ms):10.3f} ms")
    out(f"  mean   {statistics.fmean(ms):10.3f} ms")
    out(f"  max    {max(ms):10.3f} ms")
    if len(ms) > 1:
        out(f"  stdev  {statistics.pstdev(ms):10.3f} ms")
    out(f"  (program output suppressed: {output_lines} line(s) per run)")
    return EXIT_OK


def cmd_repl(args, out, err) -> int:
    from .repl import run_repl  # lazy: repl imports this module

    return run_repl(mode=_mode_of(args), optimize=args.optimize,
                    history_path=args.history)


def cmd_serve(args, out, err) -> int:
    try:
        serve_playground(host=args.host, port=args.port, out=out)
    except OSError as exc:
        err(f"saqr: cannot serve on {args.host}:{args.port}: {exc}")
        return EXIT_USAGE
    except KeyboardInterrupt:
        out("saqr: playground server stopped")
    return EXIT_OK


_COMMANDS = {
    "run": cmd_run,
    "repl": cmd_repl,
    "check": cmd_check,
    "dis": cmd_dis,
    "bench": cmd_bench,
    "eval": cmd_eval,
    "serve": cmd_serve,
}


def main(argv: Optional[Sequence[str]] = None,
         out: Optional[Callable[[str], None]] = None,
         err: Optional[Callable[[str], None]] = None) -> int:
    """CLI entry point.  Returns an exit code (never raises SystemExit
    except through argparse's --help/--version handling)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    out = out or (lambda s: print(s))
    err = err or (lambda s: print(s, file=sys.stderr))

    # Shorthand: `saqr program.saqr [--vm] [--time]`
    if argv and argv[0] not in _COMMANDS and not argv[0].startswith("-"):
        argv = ["run"] + argv
    # No arguments at all -> REPL, like python/node.
    if not argv:
        argv = ["repl"]

    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # --help / --version / bad usage
        return int(exc.code or 0)
    handler = _COMMANDS.get(args.command)
    if handler is None:  # pragma: no cover - argparse prevents this
        parser.print_help()
        return EXIT_USAGE
    return handler(args, out, err)


# ---------------------------------------------------------------------------
# Playground HTTP backend (`saqr serve`)
# ---------------------------------------------------------------------------

def handle_api_run(payload: dict) -> dict:
    """Pure function behind POST /api/run; unit-testable without HTTP."""
    code = payload.get("code", "")
    mode = payload.get("mode", "interp")
    if mode not in ("interp", "vm"):
        mode = "interp"
    if not isinstance(code, str) or not code.strip():
        return {"ok": False, "output": "", "error": "empty program",
                "ast": "", "bytecode": "", "time_ms": 0.0, "demo": False}
    backend = load_backend(mode=mode, optimize=bool(payload.get("optimize")))
    start = time.perf_counter()
    try:
        _result, output = backend.run_source(code)
    except BackendUnavailable as exc:
        return {"ok": False, "output": "", "error": str(exc), "ast": "",
                "bytecode": "", "time_ms": 0.0, "demo": False,
                "backend_missing": True}
    except Exception as exc:
        return {"ok": False, "output": "", "error": format_error(exc),
                "ast": _safe_ast(backend, code),
                "bytecode": "",
                "time_ms": (time.perf_counter() - start) * 1000,
                "demo": False}
    return {"ok": True, "output": output, "error": "",
            "ast": _safe_ast(backend, code),
            "bytecode": _safe_dis(backend, code),
            "time_ms": (time.perf_counter() - start) * 1000,
            "demo": False}


def _safe_ast(backend: Backend, code: str) -> str:
    try:
        return format_ast(backend.parse(code))
    except Exception:
        return ""


def _safe_dis(backend: Backend, code: str) -> str:
    try:
        return backend.disassemble(code)
    except Exception:
        return ""


def _web_dir() -> Path:
    # src/saqr/cli.py -> project root is three levels up.
    return Path(__file__).resolve().parents[2] / "web"


def serve_playground(host: str = "127.0.0.1", port: int = 8765,
                     out: Optional[Callable[[str], None]] = None) -> None:
    """Serve web/playground.* plus POST /api/run using only the stdlib."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    out = out or (lambda s: print(s))
    web = _web_dir()
    mime = {".html": "text/html; charset=utf-8",
            ".js": "text/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8"}
    allowed = {"playground.html", "playground.js", "playground.css"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            name = self.path.split("?")[0].lstrip("/") or "playground.html"
            if name not in allowed:
                self._send(404, b"not found", "text/plain")
                return
            path = web / name
            if not path.exists():
                self._send(404, b"playground file missing", "text/plain")
                return
            self._send(200, path.read_bytes(),
                       mime.get(path.suffix, "text/plain"))

        def do_POST(self):  # noqa: N802 - http.server API
            if self.path.split("?")[0] != "/api/run":
                self._send(404, b"not found", "text/plain")
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(length, 1_000_000)) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                payload = {}
            body = json.dumps(handle_api_run(payload)).encode("utf-8")
            self._send(200, body, "application/json; charset=utf-8")

    server = ThreadingHTTPServer((host, port), Handler)
    out(f"Saqr playground: http://{host}:{port}/playground.html  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
