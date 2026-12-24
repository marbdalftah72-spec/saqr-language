# Saqr Lab Tutorial

This tutorial teaches the Saqr educational compiler/interpreter lab from zero. It assumes you have programmed before
(in any language) but assumes nothing about Saqr. Work through it in order;
each section builds on the previous one, and every code block is a complete
program you can save to a `.saqr` file and run.

To run a program:

```bash
PYTHONPATH=src python3 -m saqr program.saqr          # interpreter
PYTHONPATH=src python3 -m saqr --vm program.saqr     # bytecode VM
```

Both engines must print the same output. If they ever disagree, that is a
bug in Saqr, not in your program — the interpreter defines the semantics.

---

## 1. Hello, Saqr

```saqr
// A comment runs to the end of the line.
print("Hello, Saqr!");
```

`print` writes its argument followed by a newline. Strings use double
quotes. Statements end with semicolons — Saqr does not guess where a
statement ends, which keeps error messages honest.

Block comments exist too:

```saqr
/* Everything between the markers
   is ignored, even print("no"); */
print("yes");
```

## 2. Values and variables

Saqr has seven kinds of value:

| Kind | Examples |
|---|---|
| integer | `0`, `42`, `-7` |
| float | `3.14`, `2.0`, `1e6` |
| boolean | `true`, `false` |
| string | `"falcon"`, `""` |
| nil | `nil` (the absence of a value) |
| array | `[1, 2, 3]`, `[]` |
| map | `{"name": "Layla", "age": 30}` |
| function / class instance | created by `fn` and `class` (below) |

Declare a variable with `let`, then assign with `=`:

```saqr
let name = "Layla";
let age = 30;
age = age + 1;
print(name + " is " + str(age));   // Layla is 31
```

`+` adds numbers and concatenates strings; it does not silently convert
between them, so `"age: " + 31` is an error — write `"age: " + str(31)`.
`str(x)` converts any value to its display string. Its cousins are
`int(x)`, `float(x)`, and `type(x)`, which returns a string such as
`"int"` or `"array"`.

Arithmetic is the usual set: `+  -  *  /  %`, with unary `-` for negation.
Integer division truncates toward zero; `%` is the matching remainder.
Comparisons (`==  !=  <  <=  >  >=`) return booleans. Logic uses
`&&`, `||`, and `!`, and `&&`/`||` short-circuit:

```saqr
let x = 0;
let safe = x != 0 && 10 / x > 1;   // false, no division happens
print(safe);
```

Only `false` and `nil` are falsy. In particular `0`, `""`, and `[]` are
**true** in a condition. This is a deliberate choice: it makes
`if (count)` mean "count exists", never "count is non-zero" by accident.

## 3. Optional type annotations

You may annotate bindings, parameters, and return values:

```saqr
let score: int = 95;
let nickname: string? = nil;      // string or nil

fn area(width: float, height: float) -> float {
    return width * height;
}
```

Annotations are optional everywhere and never change what a program does.
Their job is documentation and tooling: an editor can complete member
names, and a checker can flag `let score: int = "high";` before you run.
The type names are `int`, `float`, `bool`, `string`, `array`, `map`,
`fn`, `any`, and `void` (return position only). A trailing `?` means
"this type or `nil`".

Rule of thumb: annotate function signatures (they are contracts), skip
annotations on short-lived locals (the initializer already says it).

## 4. Control flow

### if / else

```saqr
fn grade(score) {
    if (score >= 90) {
        return "A";
    } else if (score >= 80) {
        return "B";
    } else if (score >= 70) {
        return "C";
    } else {
        return "F";
    }
}
print(grade(85));   // B
```

Parentheses around the condition are required; braces around the body are
required. There is no dangling-else ambiguity because there is no
brace-less form.

### while

```saqr
let n = 5;
let result = 1;
while (n > 1) {
    result = result * n;
    n = n - 1;
}
print(result);      // 120
```

### for-in

`for` iterates over arrays, strings (character by character), and maps
(key by key):

```saqr
let total = 0;
for (x in [10, 20, 30]) {
    total = total + x;
}
print(total);       // 60

for (ch in "saqr") {
    print(ch);
}
```

`break` leaves the innermost loop; `continue` skips to its next iteration:

```saqr
for (x in [1, 2, 3, 4, 5, 6]) {
    if (x % 2 == 1) {
        continue;           // skip odd numbers
    }
    if (x > 4) {
        break;              // stop at 6
    }
    print(x);               // prints 2, then 4
}
```

To loop over a numeric range, build one with the standard library or use
`while`. Saqr intentionally has one loop form for collections and one for
conditions, rather than a C-style three-part `for`.

## 5. Functions

```saqr
fn greet(name, greeting) {
    return greeting + ", " + name + "!";
}
print(greet("Omar", "Salam"));      // Salam, Omar!
```

- `return` with no expression, or falling off the end, returns `nil`.
- Arguments are passed by value — but arrays, maps, and instances are
  references, so a function can mutate a caller's array. (This is the same
  rule as Python and JavaScript.)
- Functions are values. Assign them, pass them, return them:

```saqr
fn apply(f, x) {
    return f(x);
}
fn double(n) { return n * 2; }
print(apply(double, 21));           // 42
```

Anonymous functions use the same `fn` keyword without a name:

```saqr
let square = fn(x) { return x * x; };
print(square(9));                   // 81
```

### Recursion

A named function can call itself. The classic example is in
`examples/fib_recursive.saqr`:

```saqr
fn fib(n: int) -> int {
    if (n < 2) {
        return n;
    }
    return fib(n - 1) + fib(n - 2);
}
print(fib(20));     // 6765
```

Every recursive function needs a base case that is actually reachable —
`fib` without the `if` recurses until the engine reports a stack overflow.
Deep-but-finite recursion such as Ackermann's function
(`examples/ackermann.saqr`) works for small inputs and is a good stress
test for both engines.

## 6. Closures

A function defined inside another function captures the variables around
it — the variables themselves, not copies of their values:

```saqr
fn make_counter(start) {
    let count = start;
    return fn() {
        count = count + 1;      // mutates the captured variable
        return count;
    };
}

let a = make_counter(0);
let b = make_counter(100);
print(a());     // 1
print(a());     // 2
print(b());     // 101  (independent state)
```

Each call to `make_counter` creates a fresh `count`, so `a` and `b` never
interfere. Closures are how Saqr builds objects without classes, iterators
without iterator protocol, and callbacks with memory. See
`examples/closures.saqr` for counters, adders, and a memoizing wrapper.

A subtle point: a closure captures the variable, so if the outer code
reassigns it after the closure is created, the closure sees the new value.
That is usually what you want for counters and accumulators.

## 7. Arrays

```saqr
let xs = [5, 3, 8, 1];
print(len(xs));         // 4
print(xs[0]);           // 5   (zero-based)
xs[1] = 30;
push(xs, 9);            // append -> [5, 30, 8, 1, 9]
print(pop(xs));         // 9, and xs shrinks back
print(xs);              // [5, 30, 8, 1]
```

- Indexing outside `0 .. len(xs)-1` is a runtime error, not `nil`.
  Silent `nil` from a typo'd index is how bugs hide; Saqr refuses.
- Negative indices are errors too. Write `xs[len(xs) - 1]` for the last
  element, or `pop` if you also want to remove it.
- Arrays compare by identity with `==`, not element-by-element. Write a
  loop (or use the stdlib) for structural equality.

Sorting is not built in — it is three examples in this repository
(`quicksort.saqr`, `mergesort.saqr`) precisely because writing it teaches
the lab pipeline. The stdlib does provide `array.sort` for real work.

## 8. Maps

Maps associate string keys with values of any type:

```saqr
let person = {"name": "Layla", "age": 30, "city": "Cairo"};
print(person["name"]);          // Layla
person["age"] = 31;
person["job"] = "engineer";     // new keys are added by assignment
print(len(person));             // 4
print(keys(person));            // ["name", "age", "city", "job"] (some order)
```

Reading a missing key returns `nil` (unlike arrays, where a bad index is
an error — a missing key is a normal outcome when maps model records or
counters). Test presence with `has(person, "job")` when `nil` is also a
value you might have stored.

Maps shine as counters and grouping structures:

```saqr
let counts = {};
for (word in ["a", "b", "a", "c", "a"]) {
    if (has(counts, word)) {
        counts[word] = counts[word] + 1;
    } else {
        counts[word] = 1;
    }
}
print(counts["a"]);     // 3
```

That pattern, scaled up to a whole file, is `examples/word_count.saqr`.

## 9. Classes

```saqr
class BankAccount {
    fn init(self, owner, balance) {
        self.owner = owner;
        self.balance = balance;
    }
    fn deposit(self, amount) {
        if (amount <= 0) {
            return false;
        }
        self.balance = self.balance + amount;
        return true;
    }
    fn describe(self) {
        return self.owner + " has " + str(self.balance);
    }
}

let acc = BankAccount("Layla", 100);
acc.deposit(50);
print(acc.describe());      // Layla has 150
print(acc.balance);         // 150 (fields are public)
```

The rules:

- `class Name { ... }` declares a class; calling it like a function
  constructs an instance and runs `init` if one is defined.
- Methods are `fn`s inside the class body. The first parameter, by
  convention named `self`, receives the instance. It is explicit — there
  is no hidden `this`.
- Fields are created by assigning to `self.field`. There is no separate
  field declaration, and fields are public.
- Reading a field that was never set is an error (again: no silent `nil`
  for typos). Use a map when you want open-ended records.

### Inheritance

`extends` gives single inheritance. A subclass inherits methods and may
override them; `super` calls the parent implementation:

```saqr
class SavingsAccount extends BankAccount {
    fn init(self, owner, balance, rate) {
        super.init(owner, balance);
        self.rate = rate;
    }
    fn add_interest(self) {
        self.balance = self.balance + self.balance * self.rate;
    }
}
```

Prefer composition when the relationship is "has-a" rather than "is-a":
a linked list (`examples/linked_list.saqr`) is nodes that *have* a next
node, not a subclass of anything.

## 10. Modules and imports

```saqr
import "math";

print(math.sqrt(144.0));        // 12.0
print(math.floor(3.7));         // 3
print(math.pi);                 // 3.141592653589793
```

`import "name";` loads a module and binds its name in the current scope;
members are reached with dot notation. Standard modules include `math`,
`string`, `array`, `map`, and `io` — see the
[stdlib reference](stdlib-reference.md).

Your own modules are `.saqr` files: `import "helpers";` loads
`helpers.saqr` from the importing file's directory (then the standard
library path). Top-level code in a module runs once, on first import;
later imports reuse the same module object, so module-level `let`s act as
shared state. A module exposes every top-level name it declares — there is
no export list to maintain, so prefix private helpers with `_` by
convention.

Circular imports are an error: if `a.saqr` imports `b.saqr` which imports
`a.saqr`, the loader reports the cycle instead of handing you a
half-initialized module.

## 11. Strings in depth

```saqr
let s = "Saqr";
print(len(s));              // 4
print(s[0]);                // "S"  (a one-character string)
print(s + " flies");        // Saqr flies
print("ha" * 3);            // hahaha  (repetition)
```

Strings are immutable: `s[0] = "s"` is an error. Build new strings by
concatenation, or collect characters in an array and `string.join` them.
The `string` module provides `upper`, `lower`, `split`, `join`, `trim`,
`contains`, `replace`, and friends. `examples/string_algorithms.saqr`
implements reverse, palindrome testing, and a Caesar cipher from first
principles so you can see what those helpers do for you.

Escapes inside string literals: `\"`, `\\`, `\n`, `\t`, `\r`. Any other
backslash sequence is an error at lex time, not a surprise at runtime.

## 12. Errors

Saqr distinguishes three moments of failure:

1. **Lex/parse errors** — the program never starts. The message names the
   line and what was expected: `line 4: expected ';' after expression`.
2. **Runtime errors** — division by zero, index out of range, calling a
   non-function, reading an unset field. The message names the line of
   the failing operation.
3. **Type-annotation mismatches** — reported by the optional checker when
   enabled; never raised by the engines themselves.

There is no `try`/`catch`. Functions that can fail in expected ways return
`nil` (binary search finding nothing) or a status value (a bank deposit
refusing a negative amount). Reserve runtime errors for programmer
mistakes; model domain failures as data.

## 13. Putting it together

Read the examples in this order; each is commented and self-contained:

1. `fizzbuzz.saqr` — branches and modulo.
2. `fib_iterative.saqr`, `fib_recursive.saqr` — loops vs recursion.
3. `closures.saqr` — captured state.
4. `bank_account.saqr`, `linked_list.saqr` — classes.
5. `quicksort.saqr`, `mergesort.saqr`, `binary_search.saqr` — arrays.
6. `map_filter_reduce.saqr` — higher-order functions.
7. `string_algorithms.saqr` — strings.
8. `word_count.saqr` — file I/O and maps.
9. `module_import.saqr` — the standard library.
10. `ackermann.saqr` — recursion depth, for the brave.

Then read the [lab syntax reference](language-reference.md) for the precise
rules, and [internals](internals.md) to see how your program becomes
bytecode.
