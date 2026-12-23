# Saqr — Scope

<p align="center">
  <img src="../assets/logo.svg" alt="Saqr compiler and interpreter lab logo" width="180" />
</p>

Saqr (صقر) is an **educational compiler/interpreter lab** written in Python.
It exists to make the inside of a language implementation visible and
testable, stage by stage. It is a learning project, not a production
programming language, and it is not presented as one.

For the stage-by-stage reading guide, see
[lab-scope-and-pipeline.md](en/lab-scope-and-pipeline.md).

## What the lab contains

| Stage | What it does |
|---|---|
| Lexer | Turns source text into tokens |
| Parser | Turns tokens into a syntax tree |
| Tree-walking interpreter | Executes the syntax tree directly |
| Bytecode compiler | Compiles the program to bytecode instructions |
| Virtual machine | Executes the bytecode |
| Optimizer | Constant folding, dead-code elimination, algebraic simplification, jump threading |
| Standard library | `math`, `string`, `array`, `map`, `io`, `os`-style helpers |
| Arabic documentation | Explains the stages in Arabic (`docs/ar/`) |

The two execution paths are the teaching core of the lab:

```text
Tree-walking path:  source -> lexer -> parser -> syntax tree -> interpreter
Bytecode path:      source -> lexer -> parser -> bytecode compiler -> VM
```

Running the same program through both paths is how the lab shows what a
bytecode layer buys, and what it costs. The interpreter defines the
reference semantics; the VM must agree with it, and the optimizer must
preserve observable behaviour exactly (output, errors, termination).

## Deliberate non-goals

These are out of scope by design, not missing by accident:

- Production use of any kind: no stability, compatibility, or support promise
- Native code generation
- A general-purpose standard library
- A package/module ecosystem
- Performance competition with production interpreters or compilers

## Known limitations

Stated plainly, in the open:

- Error messages and diagnostics are teaching-grade, not production-grade.
- There is no debugger, profiler, or incremental compilation.
- Performance is whatever Python gives a tree-walking interpreter; the lab
  optimizes for readability of the pipeline, not speed.
- Optional type annotations are documentation an optional checker may
  verify; they never change runtime values.
- Behaviour outside the documented subset is undefined; if it runs, that is
  luck, not a guarantee.

## How to verify

Requirements: Python 3.10 or newer, no third-party runtime dependencies.

```bash
PYTHONPATH=src python3 -m saqr examples/fib_recursive.saqr
PYTHONPATH=src python3 -m saqr --vm examples/fib_recursive.saqr
python3 -m pytest tests/test_examples.py -q
```

The example tests run every program in `examples/` and assert the
`// expect:` substrings in each file, so an example and its expected output
cannot silently drift apart.

## Why Arabic documentation

Compiler material is usually documented in English first. Saqr documents
each stage in Arabic as well (`docs/ar/`), so the pipeline — tokens, tree,
bytecode, machine — can be learned in the reader's own language, with the
English terms kept where they are the standard names.
