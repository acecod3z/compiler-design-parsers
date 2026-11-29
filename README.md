# Compiler Design Parsers (`Compdes`)

Clean, standalone Python implementations of classic **Top-Down** and **Bottom-Up** parsing algorithms from Compiler Design, complete with `FIRST`/`FOLLOW` computation, parse trees, LR item sets, `ACTION`/`GOTO` tables, step-by-step execution traces, and unit tests.

## Implemented Parsers

### Top-Down Parsers
1. **Recursive Descent Parser** ([parsers/recursive_descent.py](parsers/recursive_descent.py))
   - Hand-written LL(1) recursive descent parser for arithmetic expressions (`+`, `-`, `*`, `/`, parentheses, identifiers, numbers) producing a parse tree and call trace.
2. **Predictive LL(1) Parser** ([parsers/predictive_ll1.py](parsers/predictive_ll1.py))
   - General table-driven LL(1) parser generator: computes `FIRST` and `FOLLOW`, builds the `M[A, a]` parsing table, reports conflicts, and traces stack-based parsing.
3. **Top-Down Backtracking Parser** ([parsers/backtracking.py](parsers/backtracking.py))
   - Recursive top-down parser with full backtracking across production alternatives for non-LL(1) grammars with common prefixes (e.g., `S -> c A d`, `A -> a b | a`).

### Bottom-Up Parsers
4. **Shift-Reduce Parser** ([parsers/shift_reduce.py](parsers/shift_reduce.py))
   - General bottom-up shift-reduce parser with handle matching and dead-end backtracking, printing the `(Stack, Input Buffer, Action)` trace.
5. **Operator Precedence Parser** ([parsers/operator_precedence.py](parsers/operator_precedence.py))
   - Validates operator grammar rules, computes `LEADING` and `TRAILING` sets, constructs the `<·`, `=·`, `·>` precedence table, and parses expressions.
6. **SLR(1) Parser** ([parsers/slr.py](parsers/slr.py))
   - Builds the canonical LR(0) automaton (`CLOSURE`, `GOTO`), computes `FOLLOW` sets, builds SLR(1) `ACTION`/`GOTO` tables, and runs the LR driver.
7. **CLR(1) Parser** ([parsers/clr.py](parsers/clr.py))
   - Canonical LR(1) parser generator using `[A -> α · β, a]` items with exact lookahead sets.
8. **LALR(1) Parser** ([parsers/lalr.py](parsers/lalr.py))
   - Look-Ahead LR(1) parser formed by merging LR(1) states sharing identical LR(0) cores, demonstrating state-count reduction while preserving lookahead precision.

## Project Structure

```text
Compdes/
├── main.py
├── parsers/
│   ├── __init__.py
│   ├── grammar.py
│   ├── recursive_descent.py
│   ├── predictive_ll1.py
│   ├── backtracking.py
│   ├── shift_reduce.py
│   ├── operator_precedence.py
│   ├── lr_base.py
│   ├── slr.py
│   ├── clr.py
│   └── lalr.py
└── tests/
    └── test_parsers.py
```

## Usage

Requires Python 3.10+.

Run all parser demos:
```bash
python main.py
```

Run a specific parser demo:
```bash
python main.py recursive-descent
python main.py ll1
python main.py backtracking
python main.py shift-reduce
python main.py operator-precedence
python main.py slr
python main.py clr
python main.py lalr
```

Or run any module directly:
```bash
python -m parsers.slr
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```
