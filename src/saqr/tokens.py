"""Token definitions for the Saqr lexer.

A :class:`Token` is an immutable record of one lexical unit: its
:class:`TokenType`, the *decoded* Python ``value`` (``int``/``float``
for numbers, the unescaped ``str`` for strings, the name for
identifiers and keywords, the operator text for punctuation), the raw
``lexeme`` exactly as it appeared in the source, and its 1-based
``line`` / ``column`` start position plus end position.

Keeping both ``value`` and ``lexeme`` matters: ``0xFF`` and ``255``
share the value ``255`` but not the lexeme, and ``"a\\nb"`` has a
newline in its value but a backslash in its lexeme.  The parser and
the error reporter use the lexeme/span; later stages use the value.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

__all__ = ["TokenType", "Token", "KEYWORDS", "TYPE_NAMES"]


class TokenType(enum.Enum):
    """Every token kind the Saqr lexer can produce."""

    # -- literals ---------------------------------------------------------
    INT = "INT"
    FLOAT = "FLOAT"
    STRING = "STRING"
    IDENT = "IDENT"

    # -- keywords ---------------------------------------------------------
    LET = "let"
    CONST = "const"
    FN = "fn"
    CLASS = "class"
    EXTENDS = "extends"
    STATIC = "static"
    IF = "if"
    ELSE = "else"
    WHILE = "while"
    FOR = "for"
    IN = "in"
    RETURN = "return"
    BREAK = "break"
    CONTINUE = "continue"
    IMPORT = "import"
    AS = "as"
    TRUE = "true"
    FALSE = "false"
    NULL = "null"
    SELF = "self"
    SUPER = "super"
    AND = "and"      # word alias for &&
    OR = "or"        # word alias for ||
    NOT = "not"      # word alias for !

    # -- arithmetic / logic operators ------------------------------------
    PLUS = "+"
    MINUS = "-"
    STAR = "*"
    SLASH = "/"
    PERCENT = "%"
    POWER = "**"
    EQ = "=="
    NEQ = "!="
    LT = "<"
    LTE = "<="
    GT = ">"
    GTE = ">="
    AND_AND = "&&"
    OR_OR = "||"
    BANG = "!"

    # -- assignment -------------------------------------------------------
    ASSIGN = "="
    PLUS_ASSIGN = "+="
    MINUS_ASSIGN = "-="
    STAR_ASSIGN = "*="
    SLASH_ASSIGN = "/="
    PERCENT_ASSIGN = "%="

    # -- punctuation ------------------------------------------------------
    LPAREN = "("
    RPAREN = ")"
    LBRACE = "{"
    RBRACE = "}"
    LBRACKET = "["
    RBRACKET = "]"
    SEMICOLON = ";"
    COMMA = ","
    DOT = "."
    COLON = ":"
    QUESTION = "?"
    ARROW = "->"
    FAT_ARROW = "=>"

    # -- end of input -----------------------------------------------------
    EOF = "EOF"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


#: Reserved words mapped to their token type.  Identifiers that spell a
#: keyword can never be used as variable names.
KEYWORDS: dict[str, TokenType] = {
    "let": TokenType.LET,
    "const": TokenType.CONST,
    "fn": TokenType.FN,
    "class": TokenType.CLASS,
    "extends": TokenType.EXTENDS,
    "static": TokenType.STATIC,
    "if": TokenType.IF,
    "else": TokenType.ELSE,
    "while": TokenType.WHILE,
    "for": TokenType.FOR,
    "in": TokenType.IN,
    "return": TokenType.RETURN,
    "break": TokenType.BREAK,
    "continue": TokenType.CONTINUE,
    "import": TokenType.IMPORT,
    "as": TokenType.AS,
    "true": TokenType.TRUE,
    "false": TokenType.FALSE,
    "null": TokenType.NULL,
    "self": TokenType.SELF,
    "super": TokenType.SUPER,
    "and": TokenType.AND,
    "or": TokenType.OR,
    "not": TokenType.NOT,
}

#: Built-in type names usable in annotations.  These are *not* keywords:
#: ``let int = 5;`` is legal (if unwise) and a class named ``Point`` can
#: be used as a type exactly like ``int``.  The parser recognises type
#: names only in annotation position.
TYPE_NAMES = frozenset(
    {"int", "float", "string", "bool", "array", "map", "any", "void"}
)


@dataclass(frozen=True)
class Token:
    """One lexical token with its source position.

    ``line``/``column`` are the 1-based start position;
    ``end_line``/``end_column`` point just past the last character.
    """

    type: TokenType
    value: object
    lexeme: str
    line: int
    column: int
    end_line: int = 0
    end_column: int = 0

    def __post_init__(self) -> None:
        # frozen dataclass: fill in sensible end positions when the
        # caller (usually a test) did not supply them.
        if not self.end_line:
            object.__setattr__(self, "end_line", self.line)
        if not self.end_column:
            object.__setattr__(
                self, "end_column", self.column + max(1, len(self.lexeme))
            )

    @property
    def span(self) -> int:
        """Width of the token in characters (for error carets)."""
        if self.end_line == self.line:
            return max(1, self.end_column - self.column)
        return max(1, len(self.lexeme))

    def is_keyword(self) -> bool:
        """True when this token is a reserved word."""
        return self.type in KEYWORDS.values()

    def describe(self) -> str:
        """Short human description used inside parse error messages."""
        if self.type is TokenType.EOF:
            return "end of input"
        if self.type is TokenType.IDENT:
            return f"identifier '{self.lexeme}'"
        if self.type is TokenType.STRING:
            return f"string {self.lexeme}"
        if self.type in (TokenType.INT, TokenType.FLOAT):
            return f"number '{self.lexeme}'"
        return f"'{self.lexeme}'"

    def __repr__(self) -> str:
        return (
            f"Token({self.type.name}, {self.value!r}, "
            f"line={self.line}, col={self.column})"
        )
