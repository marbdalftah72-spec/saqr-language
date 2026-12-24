# Saqr — Educational Compiler/Interpreter Lab

> **Scope:** Saqr is a compiler and interpreter learning lab built in Python
> to study how lexers, parsers, interpreters, bytecode compilers, virtual
> machines and optimizers work. It is presented as an educational
> implementation exercise. Saqr is not presented as a programming
> language created by the author, and it is not a profile programming-language skill.

**Saqr** (Arabic: صقر, "falcon") is an educational
compiler/interpreter lab built around a small example syntax used only
inside the lab as an implementation exercise with optional type annotations, first-class functions and closures,
classes, arrays, maps, and modules. It ships with two execution engines —
a tree-walking **interpreter** and a bytecode **compiler + virtual machine** —
plus an **optimizer** that rewrites example programs before either engine
runs them, and standard-library exercises for the lab.

Saqr is a teaching lab: every stage of the pipeline (lexer, parser,
interpreter, compiler, VM, optimizer) is small enough to read in an
afternoon, yet the example syntax used in the lab is expressive enough to write quicksort, a
linked list, a bank-account model, and a word counter in it. All of those
programs live in [`examples/`](examples/) and are exercised by
[`tests/test_examples.py`](tests/test_examples.py).

## A taste of the lab's example syntax

```saqr
// Fibonacci, three ways of thinking in the lab example syntax:
// plain functions, closures, and classes.

fn fib(n: int) -> int {
    if (n < 2) {
        return n;
    }
    return fib(n - 1) + fib(n - 2);
}

fn make_counter(start: int) {
    let count = start;
    return fn() {
        count = count + 1;
        return count;
    };
}

class Account {
    fn init(self, owner, balance) {
        self.owner = owner;
        self.balance = balance;
    }
    fn deposit(self, amount) {
        self.balance = self.balance + amount;
        return self.balance;
    }
}

let next = make_counter(10);
print(next());                 // 11
print(next());                 // 12
print(fib(15));                // 610

let acc = Account("Layla", 100);
acc.deposit(50);
print(acc.owner + ": " + str(acc.balance));   // Layla: 150
```

## Features

| Area | What Saqr provides |
|---|---|
| Bindings | `let` declarations, assignment, block scope, shadowing |
| Functions | `fn` declarations, anonymous `fn` expressions, recursion, closures over mutable variables |
| Classes | `class` declarations, `init` constructor, methods with explicit `self`, fields created by assignment, single inheritance with `extends` |
| Collections | Growable arrays `[1, 2, 3]`, string-keyed maps `{"a": 1}`, indexing, `len`, `push`/`pop`, `keys`/`values` |
| Control flow | `if` / `else if` / `else`, `while`, `for x in iterable`, `break`, `continue`, `return` |
| Types | Optional annotations: `let x: int = 1;`, `fn f(a: string) -> bool`, nullable `int?`. Annotations are documentation the checker may verify; they never change runtime values |
| Modules | `import "math";` then `math.sqrt(2.0)`; user modules are `.saqr` files |
| Engines | Tree-walking interpreter (reference semantics) and a stack-based bytecode VM |
| Optimizer | Constant folding, dead-code elimination, algebraic simplification, jump threading (see [docs/en/optimizer.md](docs/en/optimizer.md)) |
| Standard library | `math`, `string`, `array`, `map`, `io`, `os`-style helpers — see [docs/en/stdlib-reference.md](docs/en/stdlib-reference.md) |

## Repository layout

```
04_language_compiler/
├── README.md                  ← you are here
├── src/saqr/                  lexer, parser, AST, interpreter,
│                              compiler, VM, optimizer, stdlib glue
├── stdlib/                    standard library modules written in Saqr
├── examples/                  14 runnable .saqr programs
├── benchmarks/bench.py        interpreter vs VM vs optimized VM
├── tests/                     pytest suite (incl. test_examples.py)
└── docs/
    ├── en/                    tutorial, lab syntax reference, stdlib
    │                          reference, internals, optimizer, embedding
    └── ar/                    Arabic tutorial and reference (دليل عربي)
```

## Quick start

Requirements: Python 3.10 or newer. No third-party runtime dependencies.

Run a program with the interpreter:

```bash
PYTHONPATH=src python3 -m saqr examples/fib_recursive.saqr
```

Run the same program on the bytecode VM:

```bash
PYTHONPATH=src python3 -m saqr --vm examples/fib_recursive.saqr
```

Run it optimized (optimizer pass first, then the VM):

```bash
PYTHONPATH=src python3 -m saqr --vm --optimize examples/fib_recursive.saqr
```

> The exact flag spelling belongs to the CLI module; if your checkout
> differs, `python3 -m saqr --help` is the source of truth. The benchmark
> harness and the example tests do not depend on the CLI at all — they
> discover the Python API at runtime (see below).

Start the REPL (if your build provides one) with no file argument:

```bash
PYTHONPATH=src python3 -m saqr
```

## Documentation

English:

1. [Tutorial](docs/en/tutorial.md) — learn the lab from zero, in order.
2. [Lab syntax reference](docs/en/language-reference.md) — grammar, semantics,
   scoping, classes, modules, errors.
3. [Standard library reference](docs/en/stdlib-reference.md) — every builtin
   and module function.
4. [Compiler & VM internals](docs/en/internals.md) — how source becomes
   bytecode and how the VM executes it.
5. [Optimizer](docs/en/optimizer.md) — the passes, what they may and may
   not change, and how to verify them.
6. [Embedding guide](docs/en/embedding.md) — run Saqr from Python, expose
   host functions, sandbox untrusted code.

Arabic (العربية):

1. [الدليل التعليمي](docs/ar/tutorial.md) — تعلّم مختبر صقر التعليمي خطوة بخطوة.
2. [مرجع صيغة المختبر](docs/ar/reference.md) — القواعد والدلالات والمكتبة القياسية.

## Examples

| File | Shows |
|---|---|
| `examples/fib_iterative.saqr` | loops, multiple assignment by hand |
| `examples/fib_recursive.saqr` | recursion, optional types |
| `examples/quicksort.saqr` | in-place sort, array indexing |
| `examples/mergesort.saqr` | divide and conquer, building new arrays |
| `examples/binary_search.saqr` | searching a sorted array, `nil` for "not found" |
| `examples/bank_account.saqr` | classes, methods, state |
| `examples/closures.saqr` | counter and adder factories, captured variables |
| `examples/linked_list.saqr` | a data structure built from classes |
| `examples/word_count.saqr` | file I/O, maps as counters |
| `examples/map_filter_reduce.saqr` | higher-order functions |
| `examples/ackermann.saqr` | deep recursion (small inputs only!) |
| `examples/string_algorithms.saqr` | reverse, palindrome, Caesar cipher |
| `examples/module_import.saqr` | `import "math"` and using a module |
| `examples/fizzbuzz.saqr` | the classic, with modulo and branches |

Every example carries `// expect:` comment lines stating substrings its
output must contain. The test suite uses them as the oracle, so an example
and its expected output can never silently drift apart.

## Benchmarks

```bash
python3 benchmarks/bench.py            # full run, median of 5
python3 benchmarks/bench.py --quick    # smaller inputs, median of 3
python3 benchmarks/bench.py --json     # machine-readable results
```

The harness times three engines — interpreter, VM, optimized VM — on
`fib(22)`, sorting 2,000 numbers, and a long summation loop. It discovers
each engine's Python API by probing the `saqr` package, so it keeps working
as internal names settle. If an engine is not present in your checkout, the
table says so explicitly (`MISSING`) instead of fabricating a number.

## Tests

```bash
python3 -m pytest tests/test_examples.py -q
```

The example tests run every program in `examples/` through the interpreter
when one is importable and assert the `// expect:` substrings. When no
engine is available yet, they fall back to parsing each file (or, failing
that, to structural checks) so syntax regressions are still caught. Tests
that need a missing capability are skipped with a stated reason, never
silently passed.

## Design notes

- **One semantics, two engines.** The interpreter defines what Saqr means.
  The VM must agree with it on every program; the optimizer must preserve
  observable behaviour exactly (output, errors, termination).
- **Optional types are optional.** `let x: int = 1;` and `let x = 1;` run
  identically. Annotations exist for readers, editors, and an optional
  checker — never as a runtime tax.
- **Closures capture variables, not values.** A counter closure mutates the
  variable it captured; two counters from the same factory are independent.
- **Maps are string-keyed.** That keeps the implementation honest and the
  mental model small; arrays cover the integer-keyed case.
- **Errors are values of last resort.** Runtime errors carry a message and,
  where the engine knows it, a source line. Saqr has no exception syntax;
  programs that can fail return `nil` or a status map instead.

## License

Educational project. Use it, read it, break it, fix it.


---

## 🖼️ Project Snapshot

![Saqr Lab cover](https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:203a43,100:2c5364&height=160&section=header&text=Saqr%20Lab&fontSize=38&fontColor=ffffff&animation=fadeIn)

![Saqr Lab repository card](https://github-readme-stats.vercel.app/api/pin/?username=marbdalftah72-spec&repo=saqr-language&theme=tokyonight&hide_border=true)

[🌐 Portfolio](https://marbdalftah72-spec.github.io/portfolio/) · [💼 LinkedIn](https://www.linkedin.com/in/ammar-abdelfattah-ai/) · [🐙 GitHub Profile](https://github.com/marbdalftah72-spec)

---

## Logo and scope

<p align="center">
  <img src="assets/logo.svg" alt="Saqr compiler and interpreter lab logo" width="180" />
</p>

Saqr is an educational compiler/interpreter lab in Python: lexer, parser,
tree-walking interpreter, bytecode compiler and VM, and an optimizer,
documented in Arabic and English. Full scope, deliberate non-goals, known
limitations, and how to verify: [docs/SCOPE.md](docs/SCOPE.md).
