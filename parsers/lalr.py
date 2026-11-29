"""LALR(1) Parser (Look-Ahead LR)."""

from __future__ import annotations

from typing import Dict, FrozenSet, List, Set, Tuple

from parsers.clr import build_lr1_automaton
from parsers.grammar import END_MARKER, Grammar
from parsers.lr_base import LR0Item, LR1Item, LRParserBase


class LALRParser(LRParserBase):
    """LALR(1) parser constructed by merging LR(1) states sharing LR(0) cores."""

    parser_name = "LALR(1) Parser"

    def __init__(self, grammar: Grammar) -> None:
        super().__init__(grammar)
        lr1_states, lr1_transitions = build_lr1_automaton(self.aug_grammar)
        self.clr_state_count = len(lr1_states)

        core_to_id: Dict[FrozenSet[LR0Item], int] = {}
        clr_to_lalr: Dict[int, int] = {}
        merged_items: List[Set[LR1Item]] = []

        for clr_id, items in enumerate(lr1_states):
            core = frozenset(item.core() for item in items)
            if core not in core_to_id:
                core_to_id[core] = len(merged_items)
                merged_items.append(set())
            lalr_id = core_to_id[core]
            clr_to_lalr[clr_id] = lalr_id
            merged_items[lalr_id].update(items)

        self.states: List[FrozenSet[LR1Item]] = [frozenset(s) for s in merged_items]
        self.state_count = len(self.states)
        self.transitions: Dict[Tuple[int, str], int] = {
            (clr_to_lalr[src], sym): clr_to_lalr[dst]
            for (src, sym), dst in lr1_transitions.items()
        }
        self._populate_lr1_tables(self.states, self.transitions)

    def format_states(self) -> str:
        lines: List[str] = [
            f"  (Merged {self.clr_state_count} CLR(1) states into {self.state_count} LALR(1) states)"
        ]
        for idx, state in enumerate(self.states):
            grouped: Dict[LR0Item, List[str]] = {}
            for item in sorted(state, key=lambda it: (it.prod_index, it.dot, it.lookahead)):
                grouped.setdefault(item.core(), []).append(item.lookahead)
            lines.append(f"  I{idx}:")
            for core_item, lookaheads in grouped.items():
                lines.append(f"    [{core_item.format(self.productions)}, {' / '.join(lookaheads)}]")
        return "\n".join(lines)


DEFAULT_GRAMMAR_TEXT = """
S -> C C
C -> c C | d
"""

DEFAULT_INPUT = "c d c d"


def demo(grammar_text: str = DEFAULT_GRAMMAR_TEXT, input_str: str = DEFAULT_INPUT) -> None:
    grammar = Grammar.from_text(grammar_text)
    parser = LALRParser(grammar)
    tokens = input_str.split()
    print(f"Input: {input_str}\n")
    print(parser.parse(tokens).format_report(parser))


if __name__ == "__main__":
    demo()
