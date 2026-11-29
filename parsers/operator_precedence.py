"""Operator Precedence Parser (Bottom-Up).

Validates operator grammar constraints, computes LEADING and TRAILING sets,
builds the operator precedence relation matrix (<·, =·, ·>), and parses input.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from parsers.grammar import (
    END_MARKER,
    Grammar,
    Production,
    ensure_end_marker,
    format_trace_table,
    tokenize_expression,
)

DEFAULT_PRECEDENCE: Dict[str, Tuple[int, str]] = {
    "+": (1, "left"),
    "-": (1, "left"),
    "*": (2, "left"),
    "/": (2, "left"),
    "^": (3, "right"),
    "id": (4, "left"),
}


@dataclass
class OperatorPrecedenceResult:
    accepted: bool
    trace: List[Tuple[str, str, str, str]] = field(default_factory=list)
    error: Optional[str] = None

    def format_report(self, parser: Optional["OperatorPrecedenceParser"] = None) -> str:
        lines = ["=== Operator Precedence Parser ==="]
        if parser is not None:
            lines.append("Grammar:\n" + parser.grammar.format_grammar())
            lines.append("\nLEADING & TRAILING:")
            for nt in parser.grammar.non_terminals:
                lead = ", ".join(sorted(parser.leading[nt]))
                trail = ", ".join(sorted(parser.trailing[nt]))
                lines.append(f"  {nt}: LEADING = {{ {lead} }}, TRAILING = {{ {trail} }}")
            lines.append("\nOperator Precedence Table:")
            lines.append(parser.format_table())
        lines.append("\nParse Trace:")
        lines.append(format_trace_table(["Stack", "Relation", "Input", "Action"], self.trace))
        if self.accepted:
            lines.append("\nResult: ACCEPTED")
        else:
            lines.append(f"\nResult: REJECTED ({self.error})")
        return "\n".join(lines)


class OperatorPrecedenceParser:
    """Operator-precedence bottom-up parser for operator grammars."""

    def __init__(
        self,
        grammar: Grammar,
        precedence: Optional[Dict[str, Tuple[int, str]]] = None,
    ) -> None:
        self.grammar = grammar
        self._validate_operator_grammar()
        self.precedence = dict(DEFAULT_PRECEDENCE if precedence is None else precedence)
        self.leading, self.trailing = self._compute_leading_trailing()
        self.relations: Dict[Tuple[str, str], str] = {}
        self._build_relation_table()

    def _validate_operator_grammar(self) -> None:
        for prod in self.grammar.productions:
            if prod.is_epsilon():
                raise ValueError(f"Operator grammar cannot contain epsilon production: {prod}")
            for a, b in zip(prod.rhs, prod.rhs[1:]):
                if a in self.grammar.non_terminal_set and b in self.grammar.non_terminal_set:
                    raise ValueError(
                        f"Operator grammar cannot have adjacent non-terminals ({a} {b}) in: {prod}"
                    )

    def _compute_leading_trailing(self) -> Tuple[Dict[str, Set[str]], Dict[str, Set[str]]]:
        leading: Dict[str, Set[str]] = {nt: set() for nt in self.grammar.non_terminals}
        trailing: Dict[str, Set[str]] = {nt: set() for nt in self.grammar.non_terminals}
        nts = self.grammar.non_terminal_set

        # Base terminal cases
        for prod in self.grammar.productions:
            rhs = prod.rhs
            if rhs[0] not in nts:
                leading[prod.lhs].add(rhs[0])
            elif len(rhs) >= 2 and rhs[1] not in nts:
                leading[prod.lhs].add(rhs[1])

            if rhs[-1] not in nts:
                trailing[prod.lhs].add(rhs[-1])
            elif len(rhs) >= 2 and rhs[-2] not in nts:
                trailing[prod.lhs].add(rhs[-2])

        # Closure
        changed = True
        while changed:
            changed = False
            for prod in self.grammar.productions:
                if prod.rhs[0] in nts:
                    before = len(leading[prod.lhs])
                    leading[prod.lhs].update(leading[prod.rhs[0]])
                    if len(leading[prod.lhs]) != before:
                        changed = True
                if prod.rhs[-1] in nts:
                    before = len(trailing[prod.lhs])
                    trailing[prod.lhs].update(trailing[prod.rhs[-1]])
                    if len(trailing[prod.lhs]) != before:
                        changed = True

        return leading, trailing

    def _build_relation_table(self) -> None:
        terms = [*self.grammar.terminals, END_MARKER]
        start = self.grammar.start_symbol

        for t in self.leading[start]:
            self.relations[(END_MARKER, t)] = "<·"
        for t in self.trailing[start]:
            self.relations[(t, END_MARKER)] = "·>"

        # Structural equal-precedence relations from grammar (e.g., '(' and ')')
        nts = self.grammar.non_terminal_set
        for prod in self.grammar.productions:
            rhs = prod.rhs
            for idx, sym in enumerate(rhs):
                if sym in nts:
                    continue
                if idx + 1 < len(rhs) and rhs[idx + 1] not in nts:
                    self.relations[(sym, rhs[idx + 1])] = "=·"
                if idx + 2 < len(rhs) and rhs[idx + 1] in nts and rhs[idx + 2] not in nts:
                    self.relations[(sym, rhs[idx + 2])] = "=·"

        for a in terms:
            for b in terms:
                if (a, b) in self.relations or a == END_MARKER or b == END_MARKER:
                    continue
                if a == "(" and b != ")":
                    if b in self.precedence or b == "(":
                        self.relations[(a, b)] = "<·"
                    continue
                if b == "(" and a not in {")", "id"}:
                    if a in self.precedence or a == "(":
                        self.relations[(a, b)] = "<·"
                    continue
                if a == ")" and b != "(":
                    if (b in self.precedence and b != "id") or b == ")":
                        self.relations[(a, b)] = "·>"
                    continue
                if b == ")" and a != "(":
                    if a in self.precedence or a == ")":
                        self.relations[(a, b)] = "·>"
                    continue
                if a in self.precedence and b in self.precedence:
                    if a == "id" and b == "id":
                        continue
                    pa, assoc_a = self.precedence[a]
                    pb, _ = self.precedence[b]
                    if pa > pb:
                        self.relations[(a, b)] = "·>"
                    elif pa < pb:
                        self.relations[(a, b)] = "<·"
                    else:
                        self.relations[(a, b)] = "·>" if assoc_a == "left" else "<·"

    def format_table(self) -> str:
        terms = [*self.grammar.terminals, END_MARKER]
        headers = ["Op", *terms]
        rows: List[List[str]] = []
        for a in terms:
            row = [a]
            for b in terms:
                row.append(self.relations.get((a, b), ""))
            rows.append(row)
        return format_trace_table(headers, rows)

    def _top_terminal_index(self, stack: Sequence[str]) -> int:
        for i in range(len(stack) - 1, -1, -1):
            if stack[i] not in self.grammar.non_terminal_set:
                return i
        return 0

    def _match_handle(self, handle: Sequence[str]) -> Optional[Production]:
        nts = self.grammar.non_terminal_set
        for prod in self.grammar.productions:
            if len(prod.rhs) != len(handle):
                continue
            if all(
                (p_sym in nts and h_sym in nts) or (p_sym == h_sym)
                for p_sym, h_sym in zip(prod.rhs, handle)
            ):
                return prod
        return None

    def parse(self, tokens: Sequence[str]) -> OperatorPrecedenceResult:
        input_tokens = ensure_end_marker(tokens)
        stack: List[str] = [END_MARKER]
        trace: List[Tuple[str, str, str, str]] = []
        pos = 0

        while True:
            top_term_idx = self._top_terminal_index(stack)
            a = stack[top_term_idx]
            b = input_tokens[pos]
            stack_str = " ".join(stack)
            input_str = " ".join(input_tokens[pos:])

            if a == END_MARKER and b == END_MARKER:
                if stack == [END_MARKER, self.grammar.start_symbol]:
                    trace.append((stack_str, "acc", input_str, "Accept"))
                    return OperatorPrecedenceResult(accepted=True, trace=trace)
                err = f"Invalid final stack: {stack_str}"
                trace.append((stack_str, "err", input_str, err))
                return OperatorPrecedenceResult(accepted=False, trace=trace, error=err)

            rel = self.relations.get((a, b))
            if rel is None:
                err = f"No precedence relation between '{a}' and '{b}'"
                trace.append((stack_str, "none", input_str, f"Error: {err}"))
                return OperatorPrecedenceResult(accepted=False, trace=trace, error=err)

            if rel in {"<·", "=·"}:
                stack.append(b)
                pos += 1
                trace.append((stack_str, f"{a} {rel} {b}", input_str, f"Shift '{b}'"))
            elif rel == "·>":
                # Find the leftmost terminal in the handle using <·
                handle_start = top_term_idx
                last_popped_term = a
                while handle_start > 0:
                    prev_idx = handle_start - 1
                    while prev_idx >= 0 and stack[prev_idx] in self.grammar.non_terminal_set:
                        prev_idx -= 1
                    prev_term = stack[prev_idx]
                    if self.relations.get((prev_term, last_popped_term)) == "<·":
                        handle_start = prev_idx + 1
                        break
                    last_popped_term = prev_term
                    handle_start = prev_idx

                handle = stack[handle_start:]
                prod = self._match_handle(handle)
                if prod is None:
                    err = f"No production matches handle '{' '.join(handle)}'"
                    trace.append((stack_str, f"{a} {rel} {b}", input_str, f"Error: {err}"))
                    return OperatorPrecedenceResult(accepted=False, trace=trace, error=err)

                del stack[handle_start:]
                stack.append(prod.lhs)
                trace.append(
                    (stack_str, f"{a} {rel} {b}", input_str, f"Reduce {' '.join(handle)} -> {prod.lhs}")
                )


DEFAULT_GRAMMAR_TEXT = """
E -> E + E | E * E | ( E ) | id
"""

DEFAULT_INPUT = "id + id * id"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, expr: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = OperatorPrecedenceParser(grammar)
    tokens = tokenize_expression(expr)
    print(f"Input: {expr}\n")
    print(parser.parse(tokens).format_report(parser))


if __name__ == "__main__":
    demo()
