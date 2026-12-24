"""Interactive REPL for the Saqr (صقر) educational compiler/interpreter lab.

Features
--------
* persistent environment -- one backend session for the whole REPL,
  so ``let x = 5;`` on one line is visible on the next;
* multiline continuation -- while braces / parens / brackets are
  unbalanced (ignoring strings and comments) the prompt switches to
  ``...`` and input keeps accumulating;
* meta-commands: ``:help`` ``:vars`` ``:ast`` ``:dis`` ``:time``
  ``:mode`` ``:load`` ``:reset`` ``:clear`` ``:quit``;
* history persisted to ``~/.saqr_history`` (override with the
  ``SAQR_HISTORY`` environment variable or ``--history``), loaded via
  :mod:`readline` when available;
* error recovery -- a lex/parse/runtime error is reported and the
  REPL keeps going with its environment intact; Ctrl+C cancels the
  current multiline block, Ctrl+D exits.

The class is injectable (``input_fn`` / ``output_fn`` / ``backend``)
so tests can drive it without a terminal.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from .cli import (
    VERSION,
    Backend,
    BackendUnavailable,
    format_ast,
    format_error,
    format_value,
    load_backend,
)

__all__ = ["Repl", "run_repl", "bracket_balance", "is_complete", "HELP_TEXT"]

PRIMARY_PROMPT = "saqr> "
CONTINUATION_PROMPT = "...    "

HELP_TEXT = """\
Saqr REPL commands:
  :help            show this help
  :vars            list variables defined in this session
  :ast  [code]     show the AST of code (or of the last input)
  :dis  [code]     show the bytecode disassembly of code (or last input)
  :time [code]     run code and report how long it took;
                   with no code, toggle timing for every input
  :mode vm|interp  switch execution engine (environment is kept by name)
  :load <file>     run a .saqr file in this session
  :reset           clear the environment and start fresh
  :clear           clear the screen
  :quit            exit the REPL (also :exit, :q, Ctrl+D)

Anything else is Saqr code.  Blocks may span lines: while braces are
unbalanced the prompt becomes `...`.  Ctrl+C cancels the current block.
Examples:
  let xs = [3, 1, 2];
  fn double(n) { return n * 2; }
  print(double(21));
"""


# ---------------------------------------------------------------------------
# Multiline completeness
# ---------------------------------------------------------------------------

_OPEN = {"{": "}", "(": ")", "[": "]"}
_CLOSE = {v: k for k, v in _OPEN.items()}


def bracket_balance(source: str) -> int:
    """Net open-bracket depth of *source*, ignoring strings/comments.

    Positive means more input is needed.  A negative value (a stray
    closing bracket) is reported as-is; callers treat ``<= 0`` as
    complete so the parser, not the REPL, reports the syntax error.
    """
    depth = 0
    i, n = 0, len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":            # line comment
            nl = source.find("\n", i)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and nxt == "*":            # block comment
            end = source.find("*/", i + 2)
            if end == -1:
                return depth + 1                # unterminated: keep reading
            i = end + 2
            continue
        if ch in ("'", '"'):                    # string literal
            quote = ch
            i += 1
            while i < n:
                if source[i] == "\\":
                    i += 2
                    continue
                if source[i] == quote:
                    i += 1
                    break
                i += 1
            else:
                return depth + 1                # unterminated string
            continue
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth -= 1
        i += 1
    return depth


def is_complete(source: str) -> bool:
    """True when *source* looks like a finished REPL submission."""
    if not source.strip():
        return True
    return bracket_balance(source) <= 0


# ---------------------------------------------------------------------------
# The REPL
# ---------------------------------------------------------------------------

class Repl:
    def __init__(
        self,
        mode: str = "interp",
        optimize: bool = False,
        history_path: Optional[str] = None,
        backend: Optional[Backend] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        output_fn: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.mode = mode
        self.optimize = optimize
        self.backend = backend or load_backend(mode=mode, optimize=optimize)
        self.input_fn = input_fn or input
        self.output_fn = output_fn or (lambda s: print(s))
        self.history_path = Path(
            history_path
            or os.environ.get("SAQR_HISTORY")
            or (Path.home() / ".saqr_history")
        )
        self.timing = False
        self.last_source = ""
        self.last_result: Any = None
        self.history: list[str] = []
        self._readline = None

    # -- plumbing -------------------------------------------------------
    def _print(self, text: str = "") -> None:
        self.output_fn(text)

    def _setup_history(self) -> None:
        try:
            import readline
        except ImportError:  # Windows / minimal builds
            return
        self._readline = readline
        try:
            readline.set_history_length(1000)
            if self.history_path.exists():
                readline.read_history_file(str(self.history_path))
        except OSError:
            pass

    def _save_history(self) -> None:
        # Always append our own record (works without readline too,
        # and is what tests assert on).
        try:
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8") as fh:
                for entry in self.history:
                    fh.write(entry.replace("\n", "\\n") + "\n")
        except OSError:
            pass
        if self._readline is not None:
            try:
                self._readline.write_history_file(str(self.history_path))
            except OSError:
                pass

    # -- main loop ------------------------------------------------------
    def run(self) -> int:
        self._setup_history()
        self._print(f"Saqr صقر {VERSION} REPL  (mode={self.mode})")
        self._print("Type :help for commands, :quit to exit.")
        buffer: list[str] = []
        try:
            while True:
                prompt = CONTINUATION_PROMPT if buffer else PRIMARY_PROMPT
                try:
                    line = self.input_fn(prompt)
                except EOFError:
                    self._print("")
                    break
                except KeyboardInterrupt:
                    self._print("\nKeyboardInterrupt (block cancelled)"
                                if buffer else "\nKeyboardInterrupt")
                    buffer = []
                    continue
                if not buffer and line.strip().startswith(":"):
                    if self.handle_command(line.strip()):
                        break
                    continue
                buffer.append(line)
                source = "\n".join(buffer)
                if not is_complete(source):
                    continue
                buffer = []
                if source.strip():
                    self.history.append(source)
                    self.evaluate(source)
        finally:
            self._save_history()
        self._print("bye / إلى اللقاء")
        return 0

    # -- evaluation -----------------------------------------------------
    def evaluate(self, source: str, timed: Optional[bool] = None) -> Any:
        """Run one submission; report errors, never raise."""
        self.last_source = source
        start = time.perf_counter()
        try:
            result, output = self.backend.run_source(source)
        except BackendUnavailable as exc:
            self._print(f"saqr: {exc}")
            return None
        except KeyboardInterrupt:
            self._print("KeyboardInterrupt")
            return None
        except Exception as exc:  # program error: recover and continue
            self._print(format_error(exc))
            return None
        elapsed = time.perf_counter() - start
        if output:
            self._print(output.rstrip("\n"))
        self.last_result = result
        if result is not None and _looks_like_expression(source):
            self._print(format_value(result))
        if timed or (timed is None and self.timing):
            self._print(f"[{elapsed * 1000:.2f} ms]")
        return result

    # -- meta-commands --------------------------------------------------
    def handle_command(self, line: str) -> bool:
        """Handle a ``:command``; return True when the REPL should exit."""
        parts = line[1:].split(None, 1)
        name = parts[0].lower() if parts else ""
        arg = parts[1].strip() if len(parts) > 1 else ""
        self.history.append(line)

        if name in ("quit", "exit", "q"):
            return True
        if name in ("help", "h", "?"):
            self._print(HELP_TEXT.rstrip("\n"))
        elif name == "vars":
            self._cmd_vars()
        elif name == "ast":
            self._cmd_ast(arg or self.last_source)
        elif name == "dis":
            self._cmd_dis(arg or self.last_source)
        elif name == "time":
            if arg:
                self.evaluate(arg, timed=True)
            else:
                self.timing = not self.timing
                self._print(f"timing {'on' if self.timing else 'off'}")
        elif name == "mode":
            self._cmd_mode(arg)
        elif name == "load":
            self._cmd_load(arg)
        elif name == "reset":
            self.backend.reset()
            self.last_source = ""
            self.last_result = None
            self._print("environment cleared")
        elif name == "clear":
            self._print("\033[2J\033[H")
        elif name == "":
            pass
        else:
            self._print(f"unknown command :{name} — type :help")
        return False

    def _cmd_vars(self) -> None:
        try:
            variables = self.backend.variables()
        except Exception:
            variables = {}
        # Hide stdlib builtins when we know user-defined names: if the
        # backend reports far more than the user defined, prefer the
        # defined set but keep values for those names.
        defined = getattr(self.backend, "defined_names", {})
        if defined and len(variables) > len(defined) + 5:
            variables = {k: variables.get(k) for k in defined}
        if not variables:
            self._print("(no variables defined yet)")
            return
        for key in sorted(variables):
            value = variables[key]
            shown = "" if value is None else f" = {format_value(value)}"
            self._print(f"  {key}{shown}")

    def _cmd_ast(self, source: str) -> None:
        if not source.strip():
            self._print("usage: :ast <code>")
            return
        try:
            self._print(format_ast(self.backend.parse(source)))
        except BackendUnavailable as exc:
            self._print(f"saqr: {exc}")
        except Exception as exc:
            self._print(format_error(exc))

    def _cmd_dis(self, source: str) -> None:
        if not source.strip():
            self._print("usage: :dis <code>")
            return
        try:
            self._print(self.backend.disassemble(source))
        except BackendUnavailable as exc:
            self._print(f"saqr: {exc}")
        except Exception as exc:
            self._print(format_error(exc))

    def _cmd_mode(self, arg: str) -> None:
        if arg not in ("vm", "interp"):
            self._print(f"mode is {self.mode} (usage: :mode vm|interp)")
            return
        if arg == self.mode:
            self._print(f"already in {arg} mode")
            return
        defined = dict(getattr(self.backend, "defined_names", {}))
        self.mode = arg
        self.backend = load_backend(mode=arg, optimize=self.optimize)
        self.backend.defined_names.update(defined)
        self._print(f"switched to {arg} mode (fresh environment)")

    def _cmd_load(self, arg: str) -> None:
        if not arg:
            self._print("usage: :load <file.saqr>")
            return
        path = Path(arg).expanduser()
        if not path.exists():
            self._print(f"file not found: {arg}")
            return
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            self._print(f"cannot read {arg}: {exc}")
            return
        self.evaluate(source)


def _looks_like_expression(source: str) -> bool:
    """Heuristic: echo results for bare expressions, not statements."""
    text = source.strip().rstrip(";").strip()
    if not text:
        return False
    if re.match(r"^(let|fn|class|if|while|for|return|import|print)\b", text):
        return False
    if "\n" in text:
        return False
    return True


def run_repl(mode: str = "interp", optimize: bool = False,
             history_path: Optional[str] = None) -> int:
    """Entry point used by ``saqr repl``."""
    return Repl(mode=mode, optimize=optimize,
                history_path=history_path).run()
