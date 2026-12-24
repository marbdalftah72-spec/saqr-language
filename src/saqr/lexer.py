"""The Saqr lexer (tokeniser).

Turns source text into a flat list of :class:`~saqr.tokens.Token`
objects, always terminated by a single ``EOF`` token.

Lexical rules
-------------
* Whitespace (space, tab, carriage return, newline) separates tokens
  and is otherwise ignored.  Newlines only advance the line counter;
  Saqr statements are terminated by ``;``, not by line breaks.
* Comments: ``//`` to end of line and ``/* ... */`` block comments
  (which may span lines and nest one level deep is *not* supported --
  the first ``*/`` closes the comment, as in C).
* Identifiers: a Unicode letter or ``_`` followed by Unicode letters,
  digits or ``_``.  Arabic identifiers such as ``المجموع`` or ``عدد١``
  are therefore first-class.  Reserved words become keyword tokens.
* Numbers: decimal integers, floats (``1.5``, ``.5``, ``2.`` is an
  integer followed by ``.`` -- see below), scientific notation
  (``1e10``, ``1.5e-3``), hex ``0xFF``, binary ``0b101``, octal
  ``0o17`` and ``_`` digit separators (``1_000_000``).
  A ``.`` only joins a number when a digit follows it, so ``1.toString``
  style member access and ``a[1].field`` never get swallowed.
* Strings: double-quoted (single quotes are accepted too) with the
  escapes ``\\n \\t \\r \\\\ \\" \\' \\0 \\a \\b \\f \\v``, ``\\xHH`` and
  ``\\uHHHH`` / ``\\UHHHHHHHH``.  A raw newline inside a string and an
  unknown escape are lexical errors.
* Operators use maximal munch: ``**`` before ``*``, ``==`` before
  ``=``, ``->`` before ``-``, ``&&``/``||`` are single tokens, and a
  lone ``&`` or ``|`` is an error with a helpful hint.

Every token records its 1-based start line/column and end position.
Anything unrecognisable raises :class:`~saqr.errors.LexError` with a
source snippet and caret.
"""

from __future__ import annotations

from .errors import LexError
from .tokens import KEYWORDS, Token, TokenType

__all__ = ["Lexer", "tokenize"]

# Single-character punctuation mapped directly to a token type.
_SINGLE = {
    "(": TokenType.LPAREN,
    ")": TokenType.RPAREN,
    "{": TokenType.LBRACE,
    "}": TokenType.RBRACE,
    "[": TokenType.LBRACKET,
    "]": TokenType.RBRACKET,
    ";": TokenType.SEMICOLON,
    ",": TokenType.COMMA,
    ".": TokenType.DOT,
    ":": TokenType.COLON,
    "?": TokenType.QUESTION,
    "%": TokenType.PERCENT,
}

# Two-character operators; checked before their one-character prefixes.
_DOUBLE = {
    "==": TokenType.EQ,
    "!=": TokenType.NEQ,
    "<=": TokenType.LTE,
    ">=": TokenType.GTE,
    "&&": TokenType.AND_AND,
    "||": TokenType.OR_OR,
    "+=": TokenType.PLUS_ASSIGN,
    "-=": TokenType.MINUS_ASSIGN,
    "*=": TokenType.STAR_ASSIGN,
    "/=": TokenType.SLASH_ASSIGN,
    "%=": TokenType.PERCENT_ASSIGN,
    "**": TokenType.POWER,
    "->": TokenType.ARROW,
    "=>": TokenType.FAT_ARROW,
}

# One-character operators that also start a two-character operator.
_SINGLE_OPS = {
    "+": TokenType.PLUS,
    "-": TokenType.MINUS,
    "*": TokenType.STAR,
    "/": TokenType.SLASH,
    "=": TokenType.ASSIGN,
    "!": TokenType.BANG,
    "<": TokenType.LT,
    ">": TokenType.GT,
}

_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "0": "\0",
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "v": "\v",
}

_HEX = set("0123456789abcdefABCDEF")


def _is_ident_start(ch: str) -> bool:
    """Letters (incl. Arabic) and underscore may start an identifier."""
    return ch == "_" or ch.isalpha()


def _is_ident_part(ch: str) -> bool:
    """Letters, digits (incl. Arabic-Indic) and underscore continue one."""
    return ch == "_" or ch.isalnum()


class Lexer:
    """Stateful scanner over one source string.

    Usage::

        tokens = Lexer(source, filename="main.saqr").tokenize()

    The instance is single-use: call :meth:`tokenize` once.
    """

    def __init__(self, source: str, filename: str | None = None) -> None:
        self.source = source
        self.filename = filename or "<source>"
        self.pos = 0            # index into source
        self.line = 1           # 1-based current line
        self.column = 1         # 1-based current column
        self.tokens: list[Token] = []

    # ------------------------------------------------------------------
    # low-level cursor helpers
    # ------------------------------------------------------------------
    def _peek(self, offset: int = 0) -> str:
        idx = self.pos + offset
        return self.source[idx] if idx < len(self.source) else "\0"

    def _at_end(self) -> bool:
        return self.pos >= len(self.source)

    def _advance(self) -> str:
        ch = self.source[self.pos]
        self.pos += 1
        if ch == "\n":
            self.line += 1
            self.column = 1
        else:
            self.column += 1
        return ch

    def _error(self, message: str, line: int, column: int,
               span: int = 1, hint: str | None = None) -> LexError:
        return LexError(
            message, line=line, column=column, source=self.source,
            filename=self.filename, span=span, hint=hint,
        )

    def _emit(self, type_: TokenType, value: object, lexeme: str,
              line: int, column: int) -> None:
        self.tokens.append(
            Token(type_, value, lexeme, line, column, self.line, self.column)
        )

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def tokenize(self) -> list[Token]:
        """Scan the whole source and return tokens, ending with EOF."""
        while not self._at_end():
            self._skip_space_and_comments()
            if self._at_end():
                break
            self._scan_token()
        self.tokens.append(
            Token(TokenType.EOF, None, "", self.line, self.column,
                  self.line, self.column)
        )
        return self.tokens

    def _skip_space_and_comments(self) -> None:
        while not self._at_end():
            ch = self._peek()
            if ch in " \t\r\n":
                self._advance()
            elif ch == "/" and self._peek(1) == "/":
                while not self._at_end() and self._peek() != "\n":
                    self._advance()
            elif ch == "/" and self._peek(1) == "*":
                self._block_comment()
            else:
                return

    def _block_comment(self) -> None:
        start_line, start_col = self.line, self.column
        self._advance()  # '/'
        self._advance()  # '*'
        while not self._at_end():
            if self._peek() == "*" and self._peek(1) == "/":
                self._advance()
                self._advance()
                return
            self._advance()
        raise self._error(
            "unterminated block comment", start_line, start_col, span=2,
            hint="block comments must end with */",
        )

    # ------------------------------------------------------------------
    # token scanners
    # ------------------------------------------------------------------
    def _scan_token(self) -> None:
        ch = self._peek()
        line, col = self.line, self.column

        if _is_ident_start(ch):
            self._identifier(line, col)
        elif ch.isdigit() or (ch == "." and self._peek(1).isdigit()):
            self._number(line, col)
        elif ch in "\"'":
            self._string(line, col)
        elif self.source[self.pos:self.pos + 2] in _DOUBLE:
            lexeme = self._advance() + self._advance()
            self._emit(_DOUBLE[lexeme], lexeme, lexeme, line, col)
        elif ch in _SINGLE:
            self._advance()
            self._emit(_SINGLE[ch], ch, ch, line, col)
        elif ch in _SINGLE_OPS:
            self._advance()
            self._emit(_SINGLE_OPS[ch], ch, ch, line, col)
        elif ch in "&|":
            raise self._error(
                f"unexpected character '{ch}'", line, col,
                hint=f"did you mean '{ch}{ch}' (logical operator)?",
            )
        else:
            raise self._error(
                f"unexpected character {ch!r}", line, col,
                hint="this character is not part of the Saqr lab example syntax",
            )

    def _identifier(self, line: int, col: int) -> None:
        start = self.pos
        while not self._at_end() and _is_ident_part(self._peek()):
            self._advance()
        text = self.source[start:self.pos]
        type_ = KEYWORDS.get(text, TokenType.IDENT)
        # true/false/null carry their Python value; everything else
        # carries its own text.
        value: object = text
        if type_ is TokenType.TRUE:
            value = True
        elif type_ is TokenType.FALSE:
            value = False
        elif type_ is TokenType.NULL:
            value = None
        self._emit(type_, value, text, line, col)

    # -- numbers ---------------------------------------------------------
    def _number(self, line: int, col: int) -> None:
        start = self.pos

        # Radix-prefixed integers: 0x.., 0b.., 0o...
        if self._peek() == "0" and self._peek(1) in "xXbBoO":
            kind = self._peek(1).lower()
            valid = {"x": _HEX, "b": set("01"), "o": set("01234567")}[kind]
            base = {"x": 16, "b": 2, "o": 8}[kind]
            self._advance()
            self._advance()
            digits_start = self.pos
            while not self._at_end() and (
                self._peek() in valid or self._peek() == "_"
            ):
                self._advance()
            digits = self.source[digits_start:self.pos].replace("_", "")
            lexeme = self.source[start:self.pos]
            if not digits:
                raise self._error(
                    f"invalid number literal '{lexeme}'", line, col,
                    span=len(lexeme),
                    hint=f"'0{kind}' must be followed by digits",
                )
            if not self._at_end() and _is_ident_part(self._peek()):
                raise self._error(
                    f"invalid digit in number literal '{lexeme}...'",
                    self.line, self.column,
                    hint="letters cannot directly follow a number",
                )
            self._emit(TokenType.INT, int(digits, base), lexeme, line, col)
            return

        is_float = False
        while not self._at_end() and (self._peek().isdigit()
                                      or self._peek() == "_"):
            self._advance()

        # Fractional part: '.' joins only when a digit follows, so that
        # `1.field` lexes as INT DOT IDENT.
        if self._peek() == "." and self._peek(1).isdigit():
            is_float = True
            self._advance()  # '.'
            while not self._at_end() and (self._peek().isdigit()
                                          or self._peek() == "_"):
                self._advance()

        # Exponent part: e/E [+-] digits -- the digits are mandatory.
        if self._peek() in "eE":
            nxt, nxt2 = self._peek(1), self._peek(2)
            if nxt.isdigit() or (nxt in "+-" and nxt2.isdigit()):
                is_float = True
                self._advance()  # e
                if self._peek() in "+-":
                    self._advance()
                while not self._at_end() and self._peek().isdigit():
                    self._advance()
            elif nxt in "+-" or _is_ident_start(nxt):
                # `1e`, `1e+`, `1foo` -- almost certainly a typo.
                raise self._error(
                    "malformed number literal", line, col,
                    span=self.pos - start + 1,
                    hint="an exponent needs digits, e.g. 1e10 or 1.5e-3",
                )

        if not self._at_end() and _is_ident_start(self._peek()):
            raise self._error(
                "letters cannot directly follow a number",
                self.line, self.column,
                hint="add a space or an operator between them",
            )

        lexeme = self.source[start:self.pos]
        clean = lexeme.replace("_", "")
        if is_float:
            self._emit(TokenType.FLOAT, float(clean), lexeme, line, col)
        else:
            self._emit(TokenType.INT, int(clean), lexeme, line, col)

    # -- strings ---------------------------------------------------------
    def _string(self, line: int, col: int) -> None:
        quote = self._advance()
        start = self.pos - 1
        chars: list[str] = []
        while True:
            if self._at_end() or self._peek() == "\n":
                raise self._error(
                    "unterminated string literal", line, col,
                    span=max(1, self.pos - start),
                    hint="strings must close with a quote on the same line",
                )
            ch = self._peek()
            if ch == quote:
                self._advance()
                break
            if ch == "\\":
                chars.append(self._escape(line, col))
            else:
                chars.append(self._advance())
        lexeme = self.source[start:self.pos]
        self._emit(TokenType.STRING, "".join(chars), lexeme, line, col)

    def _escape(self, str_line: int, str_col: int) -> str:
        esc_line, esc_col = self.line, self.column
        self._advance()  # backslash
        if self._at_end():
            raise self._error("unterminated string literal",
                              str_line, str_col)
        ch = self._advance()
        if ch in _ESCAPES:
            return _ESCAPES[ch]
        if ch == "x":
            return self._hex_escape(2, esc_line, esc_col)
        if ch == "u":
            return self._hex_escape(4, esc_line, esc_col)
        if ch == "U":
            return self._hex_escape(8, esc_line, esc_col)
        raise self._error(
            f"unknown escape sequence '\\{ch}'", esc_line, esc_col, span=2,
            hint=r"valid escapes: \n \t \r \\ \" \' \0 \xHH \uHHHH",
        )

    def _hex_escape(self, count: int, line: int, col: int) -> str:
        digits = ""
        for _ in range(count):
            if self._peek() not in _HEX:
                raise self._error(
                    f"expected {count} hex digits in escape sequence",
                    line, col, span=2 + len(digits),
                )
            digits += self._advance()
        code = int(digits, 16)
        if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
            raise self._error(
                f"escape value U+{code:04X} is not a valid character",
                line, col, span=2 + count,
            )
        return chr(code)


def tokenize(source: str, filename: str | None = None) -> list[Token]:
    """Lex *source* and return its tokens (terminated by ``EOF``).

    Raises :class:`~saqr.errors.LexError` on the first bad character,
    unterminated string/comment, or malformed number.
    """
    return Lexer(source, filename=filename).tokenize()
