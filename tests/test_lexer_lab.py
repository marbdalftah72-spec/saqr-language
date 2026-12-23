"""Lexer-stage tests for the compiler/interpreter lab.

These tests pin down the first pipeline stage (source text -> tokens)
independently of the interpreter, so a lexer change that alters the
token stream fails here with a small, readable diff.

Run from the repository root:

    PYTHONPATH=src python3 -m pytest tests/test_lexer_lab.py -q
"""

from saqr.lexer import tokenize
from saqr.tokens import TokenType


def types(source):
    return [t.type for t in tokenize(source)]


def values(source):
    return [t.value for t in tokenize(source)]


def test_let_declaration_tokens():
    assert types("let x = 1 + 2;") == [
        TokenType.LET,
        TokenType.IDENT,
        TokenType.ASSIGN,
        TokenType.INT,
        TokenType.PLUS,
        TokenType.INT,
        TokenType.SEMICOLON,
        TokenType.EOF,
    ]
    assert values("let x = 1 + 2;")[1] == "x"


def test_function_declaration_tokens():
    toks = types("fn add(a, b) { return a + b; }")
    assert toks[0] is TokenType.FN
    assert TokenType.RETURN in toks
    assert toks[-1] is TokenType.EOF


def test_every_example_lexes_cleanly():
    # Examples are lab inputs: whatever else changes, they must always
    # survive the lexer and end with exactly one EOF token.
    import pathlib

    examples = sorted(pathlib.Path("examples").glob("*.saqr"))
    assert examples, "no examples found; run from the repository root"
    for path in examples:
        toks = tokenize(path.read_text(encoding="utf-8"))
        assert toks[-1].type is TokenType.EOF, path
        assert sum(1 for t in toks if t.type is TokenType.EOF) == 1, path
