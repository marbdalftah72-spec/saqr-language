"""Error types for the Saqr language front-end.

Every diagnostic produced by the lexer and the parser is a subclass of
:class:`SaqrError`.  An error carries, whenever they are known:

* a human readable ``message``,
* a 1-based ``line`` / ``column`` position in the source,
* the full ``source`` text (so a snippet can be rendered), and
* an optional ``filename``.

Calling ``str(error)`` (or :meth:`SaqrError.format`) renders a rich
diagnostic in the style of modern compilers::

    ParseError: expected ';' after let statement
      --> program.saqr:2:13
       |
     2 | let x = 5 print(x);
       |             ^^^^^
       |
       = hint: statements must end with a semicolon

The snippet shows the offending source line, a caret (``^``) under the
exact column, and -- when a span length is known -- a run of carets
covering the offending token.  Tabs in the source line are expanded so
the caret stays aligned.
"""

from __future__ import annotations

__all__ = [
    "SaqrError",
    "LexError",
    "ParseError",
    "SyntaxErrorSaqr",
]


class SaqrError(Exception):
    """Base class for every Saqr diagnostic.

    Parameters
    ----------
    message:
        What went wrong, in plain language.
    line, column:
        1-based position of the problem, or ``None`` when unknown.
    source:
        The complete source text being processed.  Used only to render
        the snippet; never mutated.
    filename:
        Display name for the source (defaults to ``"<source>"``).
    span:
        Length, in characters, of the offending token.  The caret line
        repeats ``^`` this many times (at least once).
    hint:
        Optional one-line suggestion shown under the snippet.
    """

    #: Short label printed before the message, e.g. ``"ParseError"``.
    kind = "SaqrError"

    def __init__(
        self,
        message: str,
        line: int | None = None,
        column: int | None = None,
        source: str | None = None,
        filename: str | None = None,
        span: int = 1,
        hint: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.column = column
        self.source = source
        self.filename = filename or "<source>"
        self.span = max(1, span)
        self.hint = hint

    # -- position helpers -------------------------------------------------
    @property
    def position(self) -> tuple[int | None, int | None]:
        """Return ``(line, column)`` as a tuple."""
        return (self.line, self.column)

    def source_line(self) -> str | None:
        """Return the raw text of the offending line, if available."""
        if self.source is None or self.line is None:
            return None
        lines = self.source.splitlines()
        if 1 <= self.line <= len(lines):
            return lines[self.line - 1]
        return None

    # -- rendering --------------------------------------------------------
    def format(self) -> str:
        """Render the full diagnostic with snippet and caret."""
        header = f"{self.kind}: {self.message}"
        if self.line is None:
            return header + (f"\n  = hint: {self.hint}" if self.hint else "")

        column = self.column or 1
        gutter = len(str(self.line))
        pad = " " * gutter
        out = [header, f"{pad} --> {self.filename}:{self.line}:{column}"]

        text = self.source_line()
        if text is not None:
            # Expand tabs so the caret column lines up visually.  The
            # caret offset must be computed on the expanded text too.
            expanded = text.expandtabs(4)
            prefix = text[: max(0, column - 1)].expandtabs(4)
            caret_pad = " " * len(prefix)
            carets = "^" * self.span
            out.append(f"{pad} |")
            out.append(f"{self.line:>{gutter}} | {expanded}")
            out.append(f"{pad} | {caret_pad}{carets}")
            out.append(f"{pad} |")
        if self.hint:
            out.append(f"{pad} = hint: {self.hint}")
        return "\n".join(out)

    def __str__(self) -> str:  # noqa: D105 - documented on format()
        return self.format()

    def __repr__(self) -> str:
        return (
            f"{self.kind}({self.message!r}, line={self.line!r}, "
            f"column={self.column!r})"
        )


class LexError(SaqrError):
    """Raised by the lexer for an unrecognisable character or literal."""

    kind = "LexError"


class ParseError(SaqrError):
    """Raised by the parser when the token stream breaks the grammar."""

    kind = "ParseError"


#: Alias kept for callers that prefer the conventional name.  It is a
#: distinct name (not ``SyntaxError``) so it never shadows the builtin.
SyntaxErrorSaqr = ParseError
