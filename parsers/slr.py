"""SLR(1) Parser (Simple LR)."""

from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

from parsers.grammar import END_MARKER, Grammar, tokenize_expression
from parsers.lr_base import LR0Item, LRParserBase


def build_lr0_automaton(
    aug_grammar: Grammar,
) -> Tuple[List[FrozenSet[LR0Item]], Dict[Tuple[int, str], int]]:
    """Construct canonical collection of LR(0) item sets and transition map."""
    productions = aug_grammar.productions
    prod_indices_by_lhs: Dict[str, List[int]] = {nt: [] for nt in aug_grammar.non_terminals}
    for idx, prod in enumerate(productions):
        prod_indices_by_lhs[prod.lhs].append(idx)

    all_symbols = [*aug_grammar.non_terminals, *aug_grammar.terminals]

    def closure(items: Iterable[LR0Item]) -> FrozenSet[LR0Item]:
        closure_set: Set[LR0Item] = set(items)
        worklist = list(closure_set)
        while worklist:
            item = worklist.pop()
            prod = productions[item.prod_index]
            if item.dot < len(prod.rhs):
                next_sym = prod.rhs[item.dot]
                if next_sym in aug_grammar.non_terminal_set:
                    for p_idx in prod_indices_by_lhs[next_sym]:
                        new_item = LR0Item(p_idx, 0)
                        if new_item not in closure_set:
                            closure_set.add(new_item)
                            worklist.append(new_item)
        return frozenset(closure_set)

    def goto(state: FrozenSet[LR0Item], symbol: str) -> FrozenSet[LR0Item]:
        moved = [
            LR0Item(item.prod_index, item.dot + 1)
            for item in state
            if item.dot < len(productions[item.prod_index].rhs)
            and productions[item.prod_index].rhs[item.dot] == symbol
        ]
        return closure(moved) if moved else frozenset()

    start_state = closure([LR0Item(0, 0)])
    states: List[FrozenSet[LR0Item]] = [start_state]
    state_index: Dict[FrozenSet[LR0Item], int] = {start_state: 0}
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


class SLRParser(LRParserBase):
    """Simple LR(1) parser generator and driver."""

    parser_name = "SLR(1) Parser"

    def __init__(self, grammar: Grammar) -> None:
        super().__init__(grammar)
        self.states, self.transitions = build_lr0_automaton(self.aug_grammar)
        self.state_count = len(self.states)
        self.first = self.aug_grammar.compute_first()
        self.follow = self.aug_grammar.compute_follow(self.first)
        self._build_table()

    def _build_table(self) -> None:
        for state_id, items in enumerate(self.states):
            for item in items:
                prod = self.productions[item.prod_index]
                if item.dot < len(prod.rhs):
                    sym = prod.rhs[item.dot]
                    target = self.transitions.get((state_id, sym))
                    if target is None:
                        continue
                    if sym in self.grammar.non_terminal_set:
                        self.goto[(state_id, sym)] = target
                    else:
                        self._set_action(state_id, sym, f"s{target}")
                else:
                    if item.prod_index == 0:
                        self._set_action(state_id, END_MARKER, "acc")
                    else:
                        for lookahead in self.follow[prod.lhs]:
                            self._set_action(state_id, lookahead, f"r{item.prod_index}")

    def format_states(self) -> str:
        lines: List[str] = []
        for idx, state in enumerate(self.states):
            sorted_items = sorted(state, key=lambda it: (it.prod_index, it.dot))
            lines.append(f"  I{idx}:")
            for item in sorted_items:
                lines.append(f"    {item.format(self.productions)}")
        return "\n".join(lines)


DEFAULT_GRAMMAR_TEXT = """
E -> E + T | T
T -> T * F | F
F -> ( E ) | id
"""

DEFAULT_INPUT = "id + id * id"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, expr: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = SLRParser(grammar)
    tokens = tokenize_expression(expr)
    print(f"Input: {expr}\n")
    print(parser.parse(tokens).format_report(parser))


if __name__ == "__main__":
    demo()
