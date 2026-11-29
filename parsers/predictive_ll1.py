"""Predictive LL(1) Table-Driven Parser."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from parsers.grammar import (
    END_MARKER,
    EPSILON,
    Grammar,
    ParseTreeNode,
    Production,
    ensure_end_marker,
    format_trace_table,
    tokenize_expression,
)


@dataclass
class LL1ParseResult:
    accepted: bool
    trace: List[Tuple[str, str, str]] = field(default_factory=list)
    tree: Optional[ParseTreeNode] = None
    error: Optional[str] = None
    conflicts: List[str] = field(default_factory=list)

    def format_report(self, parser: Optional["PredictiveLL1Parser"] = None) -> str:
        lines = ["=== Predictive LL(1) Parser ==="]
        if parser is not None:
            lines.append("Grammar:\n" + parser.grammar.format_grammar())
            lines.append("\nFIRST & FOLLOW:")
            for nt in parser.grammar.non_terminals:
                f_set = ", ".join(sorted(parser.first[nt]))
                fl_set = ", ".join(sorted(parser.follow[nt]))
                lines.append(f"  {nt}: FIRST = {{ {f_set} }}, FOLLOW = {{ {fl_set} }}")
            lines.append("\nLL(1) Parsing Table:")
            lines.append(parser.format_table())
        if self.conflicts:
            lines.append("\nConflicts detected:")
            lines.extend(f"  - {c}" for c in self.conflicts)
        if self.trace:
            lines.append("\nParse Trace:")
            lines.append(format_trace_table(["Stack", "Input", "Action"], self.trace))
        if self.accepted:
            lines.append("\nResult: ACCEPTED")
            if self.tree is not None:
                lines.append("Parse Tree:\n" + self.tree.format_tree())
        else:
            lines.append(f"\nResult: REJECTED ({self.error})")
        return "\n".join(lines)


class PredictiveLL1Parser:
    """Builds FIRST, FOLLOW, and the LL(1) parsing table for any LL(1) CFG."""

    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar
        self.first: Dict[str, Set[str]] = grammar.compute_first()
        self.follow: Dict[str, Set[str]] = grammar.compute_follow(self.first)
        self.table: Dict[Tuple[str, str], Production] = {}
        self.conflicts: List[str] = []
        self._build_table()

    def _insert_entry(self, nt: str, terminal: str, prod: Production) -> None:
        key = (nt, terminal)
        existing = self.table.get(key)
        if existing is not None and existing != prod:
            self.conflicts.append(
                f"M[{nt}, {terminal}] conflict: '{existing}' vs '{prod}'"
            )
            return
        self.table[key] = prod

    def _build_table(self) -> None:
        for prod in self.grammar.productions:
            first_alpha = self.grammar.first_of_sequence(prod.rhs, self.first)
            for term in first_alpha - {EPSILON}:
                self._insert_entry(prod.lhs, term, prod)
            if EPSILON in first_alpha:
                for term in self.follow[prod.lhs]:
                    self._insert_entry(prod.lhs, term, prod)

    @property
    def is_ll1(self) -> bool:
        return len(self.conflicts) == 0

    def format_table(self) -> str:
        cols = [*self.grammar.terminals, END_MARKER]
        headers = ["NT", *cols]
        rows: List[List[str]] = []
        for nt in self.grammar.non_terminals:
            row = [nt]
            for term in cols:
                prod = self.table.get((nt, term))
                row.append(str(prod) if prod else "")
            rows.append(row)
        return format_trace_table(headers, rows)

    def parse(self, tokens: Sequence[str]) -> LL1ParseResult:
        if not self.is_ll1:
            return LL1ParseResult(
                accepted=False,
                conflicts=list(self.conflicts),
                error="Grammar is not LL(1); parsing table has conflicts.",
            )

        input_tokens = ensure_end_marker(tokens)
        root = ParseTreeNode(self.grammar.start_symbol)
        stack: List[Tuple[str, Optional[ParseTreeNode]]] = [
            (END_MARKER, None),
            (self.grammar.start_symbol, root),
        ]
        trace: List[Tuple[str, str, str]] = []
        pos = 0

        while stack:
            top_sym, top_node = stack[-1]
            lookahead = input_tokens[pos]
            stack_str = " ".join(sym for sym, _ in stack)
            input_str = " ".join(input_tokens[pos:])

            if top_sym == END_MARKER and lookahead == END_MARKER:
                trace.append((stack_str, input_str, "Accept"))
                return LL1ParseResult(accepted=True, trace=trace, tree=root)

            if top_sym not in self.grammar.non_terminal_set:
                if top_sym == lookahead:
                    stack.pop()
                    pos += 1
                    trace.append((stack_str, input_str, f"Match '{lookahead}'"))
                else:
                    err = f"Expected '{top_sym}' but found '{lookahead}' at token index {pos}"
                    trace.append((stack_str, input_str, f"Error: {err}"))
                    return LL1ParseResult(accepted=False, trace=trace, error=err)
            else:
                prod = self.table.get((top_sym, lookahead))
                if prod is None:
                    err = f"No table entry M[{top_sym}, {lookahead}] at token index {pos}"
                    trace.append((stack_str, input_str, f"Error: {err}"))
                    return LL1ParseResult(accepted=False, trace=trace, error=err)

                stack.pop()
                trace.append((stack_str, input_str, f"Output {prod}"))
                if prod.is_epsilon():
                    if top_node is not None:
                        top_node.children.append(ParseTreeNode(EPSILON))
                else:
                    child_nodes = [ParseTreeNode(sym) for sym in prod.rhs]
                    if top_node is not None:
                        top_node.children.extend(child_nodes)
                    for sym, child in reversed(list(zip(prod.rhs, child_nodes))):
                        stack.append((sym, child))

        return LL1ParseResult(accepted=False, trace=trace, error="Unexpected end of stack")


DEFAULT_GRAMMAR_TEXT = """
E  -> T E'
E' -> + T E' | ε
T  -> F T'
T' -> * F T' | ε
F  -> ( E ) | id
"""

DEFAULT_INPUT = "id + id * id"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, expr: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = PredictiveLL1Parser(grammar)
    tokens = tokenize_expression(expr)
    print(f"Input: {expr}\n")
    print(parser.parse(tokens).format_report(parser))


if __name__ == "__main__":
    demo()
