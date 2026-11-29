"""CLR(1) Parser (Canonical LR(1))."""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

from parsers.grammar import END_MARKER, Grammar
from parsers.lr_base import LR1Item, LRParserBase


def build_lr1_automaton(
    aug_grammar: Grammar,
) -> Tuple[List[FrozenSet[LR1Item]], Dict[Tuple[int, str], int]]:
    """Construct canonical collection of LR(1) item sets and transition map."""
    productions = aug_grammar.productions
    first = aug_grammar.compute_first()
    prod_indices_by_lhs: Dict[str, List[int]] = {nt: [] for nt in aug_grammar.non_terminals}
    for idx, prod in enumerate(productions):
        prod_indices_by_lhs[prod.lhs].append(idx)

    all_symbols = [*aug_grammar.non_terminals, *aug_grammar.terminals]

    def closure(items: Iterable[LR1Item]) -> FrozenSet[LR1Item]:
        closure_set: Set[LR1Item] = set(items)
        worklist = list(closure_set)
        while worklist:
            item = worklist.pop()
            prod = productions[item.prod_index]
            if item.dot < len(prod.rhs):
                next_sym = prod.rhs[item.dot]
                if next_sym in aug_grammar.non_terminal_set:
                    beta_a = (*prod.rhs[item.dot + 1 :], item.lookahead)
                    lookaheads = aug_grammar.first_of_sequence(beta_a, first)
                    for p_idx in prod_indices_by_lhs[next_sym]:
                        for la in lookaheads:
                            new_item = LR1Item(p_idx, 0, la)
                            if new_item not in closure_set:
                                closure_set.add(new_item)
                                worklist.append(new_item)
        return frozenset(closure_set)

    def goto(state: FrozenSet[LR1Item], symbol: str) -> FrozenSet[LR1Item]:
        moved = [
            LR1Item(item.prod_index, item.dot + 1, item.lookahead)
            for item in state
            if item.dot < len(productions[item.prod_index].rhs)
            and productions[item.prod_index].rhs[item.dot] == symbol
        ]
        return closure(moved) if moved else frozenset()

    start_state = closure([LR1Item(0, 0, END_MARKER)])
    states: List[FrozenSet[LR1Item]] = [start_state]
    state_index: Dict[FrozenSet[LR1Item], int] = {start_state: 0}
    transitions: Dict[Tuple[int, str], int] = {}

    idx = 0
    while idx < len(states):
        curr = states[idx]
        for sym in all_symbols:
            nxt = goto(curr, sym)
            if not nxt:
                continue
            if nxt not in state_index:
                state_index[nxt] = len(states)
                states.append(nxt)
            transitions[(idx, sym)] = state_index[nxt]
        idx += 1

    return states, transitions


class CLRParser(LRParserBase):
    """Canonical LR(1) parser generator and driver."""

    parser_name = "CLR(1) Parser"

    def __init__(self, grammar: Grammar) -> None:
        super().__init__(grammar)
        self.states, self.transitions = build_lr1_automaton(self.aug_grammar)
        self.state_count = len(self.states)
        self._populate_lr1_tables(self.states, self.transitions)

    def format_states(self) -> str:
        lines: List[str] = []
        for idx, state in enumerate(self.states):
            sorted_items = sorted(state, key=lambda it: (it.prod_index, it.dot, it.lookahead))
            lines.append(f"  I{idx}:")
            for item in sorted_items:
                lines.append(f"    {item.format(self.productions)}")
        return "\n".join(lines)


DEFAULT_GRAMMAR_TEXT = """
S -> C C
C -> c C | d
"""

DEFAULT_INPUT = "c d c d"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, input_str: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = CLRParser(grammar)
    tokens = input_str.split()
    print(f"Input: {input_str}\n")
    print(parser.parse(tokens).format_report(parser))


if __name__ == "__main__":
    demo()
