# Scope: an educational compiler / interpreter lab

This repository is a **study lab for how interpreters and compilers work
inside**, implemented in Python. It is a place to read, run, break, and
extend the classic pipeline stages — lexer, AST, tree-walking interpreter,
optimizer passes, and a small standard library — and to see how each stage
hands its output to the next.

It is **not** a production programming language, and it makes no claim to
be one: there is no stability guarantee, no package ecosystem, no
performance target, and no support commitment. The small surface syntax
(`let`, `fn`, `class`, closures) exists so the pipeline stages have
something concrete to process; the subject of the lab is the pipeline,
not the syntax.

## How to read the lab, stage by stage

| Stage | Where it lives | Question it answers |
|---|---|---|
| Tokens | `src/saqr/tokens.py` | What are the smallest meaningful pieces of source text? |
| Lexer | `src/saqr/lexer.py` | How does raw text become a token stream? |
| AST | `src/saqr/ast_nodes.py` | How is program structure represented as a tree? |
| Interpreter | `src/saqr/interpreter.py` | How does walking that tree execute a program? |
| Semantics | `src/saqr/semantics.py` | What do scopes, types, and names mean? |
| Optimizer | `src/saqr/optimizer.py` | Which rewrites preserve observable behaviour? |
| Standard library | `src/saqr/stdlib.py`, `stdlib/*.saqr` | What can programs call without reimplementing it? |
| CLI / REPL | `src/saqr/cli.py`, `src/saqr/repl.py` | How does a user drive the stages above? |

Suggested reading order for a first pass: tokens → lexer → AST →
interpreter → optimizer. Each module is self-contained enough to read on
its own, and the examples in `examples/` give each stage something small
to chew on.

## What "correct" means here

- The interpreter defines the reference behaviour; any other engine or
  optimizer pass must agree with it on observable output.
- An optimizer rewrite is only valid if it preserves output, errors, and
  termination.
- Tests state expected behaviour explicitly (see `tests/`), so a change
  that alters behaviour fails loudly instead of drifting silently.

## Known limits (stated plainly)

- Error messages and diagnostics are teaching-grade, not production-grade.
- There is no debugger, profiler, or incremental compilation.
- Performance is whatever Python gives a tree-walking interpreter; the
  lab optimizes for readability of the pipeline, not speed.

## Suggested exercises

1. Add a token and a lexer rule for a new operator, then thread it
   through the AST and interpreter.
2. Write an optimizer pass (for example, folding `x * 1` to `x`) and a
   test that proves behaviour is unchanged.
3. Add a standard-library function in `stdlib/` written in the lab's own
   syntax, using only existing builtins.
4. Break an example on purpose and improve the error message a reader
   gets — diagnostics are part of compiler engineering too.
