"""Bottom-Up Shift-Reduce Parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

from parsers.grammar import (
    END_MARKER,
    Grammar,
    Production,
    ensure_end_marker,
    format_trace_table,
    tokenize_expression,
)


@dataclass
class ShiftReduceResult:
    accepted: bool
    trace: List[Tuple[str, str, str]] = field(default_factory=list)
    error: Optional[str] = None

    def format_report(self, grammar: Optional[Grammar] = None) -> str:
        lines = ["=== Shift-Reduce Parser ==="]
        if grammar is not None:
            lines.append("Grammar:\n" + grammar.format_grammar())
        lines.append("\nParse Trace:")
        lines.append(format_trace_table(["Stack", "Input Buffer", "Action"], self.trace))
        if self.accepted:
            lines.append("\nResult: ACCEPTED")
        else:
            lines.append(f"\nResult: REJECTED ({self.error})")
        return "\n".join(lines)


class ShiftReduceParser:
    """General Shift-Reduce parser with handle matching and dead-end backtracking.

    At each configuration (stack, pos), the parser tries valid handle reductions
    at the top of the stack and shifts, backtracking only if a greedy decision
    hits a dead end (avoiding premature reductions such as reducing E + T before '*').
    """

    def __init__(self, grammar: Grammar, max_steps: int = 2000) -> None:
        self.grammar = grammar
        self.max_steps = max_steps
        for prod in self.grammar.productions:
            if prod.is_epsilon():
                raise ValueError("ShiftReduceParser does not support epsilon productions.")

    def parse(self, tokens: Sequence[str]) -> ShiftReduceResult:
        input_tokens = ensure_end_marker(tokens)
        visited: Set[Tuple[Tuple[str, ...], int]] = set()
        steps_used = 0
        best_trace: List[Tuple[str, str, str]] = []

        def dfs(
            stack: List[str], pos: int, trace: List[Tuple[str, str, str]]
        ) -> Optional[List[Tuple[str, str, str]]]:
            nonlocal steps_used, best_trace
            if len(trace) > len(best_trace):
                best_trace = list(trace)

            steps_used += 1
            if steps_used > self.max_steps:
                return None

            state = (tuple(stack), pos)
            if state in visited:
                return None
            visited.add(state)

            stack_str = " ".join(stack)
            input_str = " ".join(input_tokens[pos:])

            if stack == [END_MARKER, self.grammar.start_symbol] and input_tokens[pos] == END_MARKER:
                return [*trace, (stack_str, input_str, "Accept")]

            # 1. Try handle reductions (longest RHS match first)
            candidates: List[Production] = []
            for prod in self.grammar.productions:
                n = len(prod.rhs)
                if len(stack) - 1 >= n and tuple(stack[-n:]) == prod.rhs:
                    candidates.append(prod)
            candidates.sort(key=lambda p: len(p.rhs), reverse=True)

            for prod in candidates:
                n = len(prod.rhs)
                next_stack = stack[:-n] + [prod.lhs]
                res = dfs(
                    next_stack,
                    pos,
                    [*trace, (stack_str, input_str, f"Reduce by {prod}")],
                )
                if res is not None:
                    return res

            # 2. Try shift if input remains
            if input_tokens[pos] != END_MARKER:
                sym = input_tokens[pos]
                res = dfs(
                    [*stack, sym],
                    pos + 1,
                    [*trace, (stack_str, input_str, f"Shift '{sym}'")],
                )
                if res is not None:
                    return res

            return None

        winning_trace = dfs([END_MARKER], 0, [])
        if winning_trace is not None:
            return ShiftReduceResult(accepted=True, trace=winning_trace)

        best_trace.append(("", "", "Error: Could not reduce input to start symbol"))
        return ShiftReduceResult(
            accepted=False,
            trace=best_trace,
            error="Input cannot be reduced to the start symbol.",
        )


DEFAULT_GRAMMAR_TEXT = """
E -> E + T | T
T -> T * F | F
F -> ( E ) | id
"""

DEFAULT_INPUT = "id + id * id"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, expr: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = ShiftReduceParser(grammar)
    tokens = tokenize_expression(expr)
    print(f"Input: {expr}\n")
    print(parser.parse(tokens).format_report(grammar))


if __name__ == "__main__":
    demo()
