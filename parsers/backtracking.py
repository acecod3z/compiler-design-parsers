"""Top-Down Parser with Backtracking.

Supports non-left-recursive CFGs with common prefixes or local ambiguities
where predictive LL(1) parsing fails (e.g., S -> c A d, A -> a b | a).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from parsers.grammar import EPSILON, Grammar, ParseTreeNode, Production, format_trace_table


@dataclass
class BacktrackingResult:
    accepted: bool
    tree: Optional[ParseTreeNode] = None
    trace: List[Tuple[str, str, str]] = field(default_factory=list)
    backtracks: int = 0
    error: Optional[str] = None

    def format_report(self, grammar: Optional[Grammar] = None) -> str:
        lines = ["=== Top-Down Backtracking Parser ==="]
        if grammar is not None:
            lines.append("Grammar:\n" + grammar.format_grammar())
        lines.append("\nTrace:")
        lines.append(format_trace_table(["Position / Lookahead", "Symbol", "Action"], self.trace))
        lines.append(f"\nTotal Backtracks: {self.backtracks}")
        if self.accepted and self.tree is not None:
            lines.append("Result: ACCEPTED")
            lines.append("Parse Tree:\n" + self.tree.format_tree())
        else:
            lines.append(f"Result: REJECTED ({self.error})")
        return "\n".join(lines)


class BacktrackingParser:
    """Recursive top-down parser with full backtracking across production alternatives."""

    def __init__(self, grammar: Grammar, max_depth: int = 100) -> None:
        self.grammar = grammar
        self.max_depth = max_depth

    def parse(self, tokens: Sequence[str]) -> BacktrackingResult:
        token_list = list(tokens)
        trace: List[Tuple[str, str, str]] = []
        state = {"backtracks": 0}

        def lookahead(pos: int) -> str:
            return token_list[pos] if pos < len(token_list) else "$"

        def expand_sequence(
            rhs: Tuple[str, ...], pos: int, depth: int
        ) -> Optional[Tuple[List[ParseTreeNode], int]]:
            if not rhs:
                return [], pos

            first_sym, rest = rhs[0], rhs[1:]
            if first_sym in self.grammar.non_terminal_set:
                for prod in self.grammar.by_lhs[first_sym]:
                    trace.append((f"{pos} ({lookahead(pos)})", first_sym, f"Try {prod}"))
                    if depth >= self.max_depth:
                        continue
                    sub = expand_non_terminal(first_sym, prod, pos, depth + 1)
                    if sub is None:
                        state["backtracks"] += 1
                        trace.append((f"{pos} ({lookahead(pos)})", first_sym, f"Backtrack from {prod}"))
                        continue
                    first_node, next_pos = sub
                    tail = expand_sequence(rest, next_pos, depth)
                    if tail is not None:
                        rest_nodes, end_pos = tail
                        return [first_node, *rest_nodes], end_pos
                    state["backtracks"] += 1
                    trace.append(
                        (f"{next_pos} ({lookahead(next_pos)})", first_sym, f"Backtrack tail after {prod}")
                    )
                return None

            # Terminal match
            if pos < len(token_list) and token_list[pos] == first_sym:
                trace.append((f"{pos} ({first_sym})", first_sym, f"Match '{first_sym}'"))
                tail = expand_sequence(rest, pos + 1, depth)
                if tail is not None:
                    rest_nodes, end_pos = tail
                    return [ParseTreeNode(first_sym), *rest_nodes], end_pos
                return None

            trace.append((f"{pos} ({lookahead(pos)})", first_sym, f"Mismatch expected '{first_sym}'"))
            return None

        def expand_non_terminal(
            nt: str, prod: Production, pos: int, depth: int
        ) -> Optional[Tuple[ParseTreeNode, int]]:
            if prod.is_epsilon():
                return ParseTreeNode(nt, [ParseTreeNode(EPSILON)]), pos
            res = expand_sequence(prod.rhs, pos, depth)
            if res is None:
                return None
            children, end_pos = res
            return ParseTreeNode(nt, children), end_pos

        for prod in self.grammar.by_lhs[self.grammar.start_symbol]:
            trace.append((f"0 ({lookahead(0)})", self.grammar.start_symbol, f"Try {prod}"))
            res = expand_non_terminal(self.grammar.start_symbol, prod, 0, 1)
            if res is not None:
                root, end_pos = res
                if end_pos == len(token_list):
                    trace.append((f"{end_pos} ($)", self.grammar.start_symbol, "Accept"))
                    return BacktrackingResult(
                        accepted=True,
                        tree=root,
                        trace=trace,
                        backtracks=state["backtracks"],
                    )
                state["backtracks"] += 1
                trace.append(
                    (f"{end_pos} ({lookahead(end_pos)})", self.grammar.start_symbol, "Backtrack (unconsumed input)")
                )
            else:
                state["backtracks"] += 1
                trace.append((f"0 ({lookahead(0)})", self.grammar.start_symbol, f"Backtrack from {prod}"))

        return BacktrackingResult(
            accepted=False,
            tree=None,
            trace=trace,
            backtracks=state["backtracks"],
            error="No derivation matched the entire input.",
        )


DEFAULT_GRAMMAR_TEXT = """
S -> c A d
A -> a b | a
"""

DEFAULT_INPUT = "c a d"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, input_str: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = BacktrackingParser(grammar)
    tokens = input_str.split()
    print(f"Input: {input_str}\n")
    print(parser.parse(tokens).format_report(grammar))


if __name__ == "__main__":
    demo()
