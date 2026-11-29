"""Shared LR parsing table representation and shift-reduce driver for SLR, CLR, and LALR."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple

from parsers.grammar import (
    END_MARKER,
    Grammar,
    Production,
    ensure_end_marker,
    format_trace_table,
)


@dataclass(frozen=True)
class LR0Item:
    prod_index: int
    dot: int

    def format(self, productions: Sequence[Production]) -> str:
        prod = productions[self.prod_index]
        rhs = list(prod.rhs)
        rhs.insert(self.dot, "·")
        return f"{prod.lhs} -> {' '.join(rhs)}"


@dataclass(frozen=True)
class LR1Item:
    prod_index: int
    dot: int
    lookahead: str

    def core(self) -> LR0Item:
        return LR0Item(self.prod_index, self.dot)

    def format(self, productions: Sequence[Production]) -> str:
        prod = productions[self.prod_index]
        rhs = list(prod.rhs)
        rhs.insert(self.dot, "·")
        return f"[{prod.lhs} -> {' '.join(rhs)}, {self.lookahead}]"


@dataclass
class LRParseResult:
    accepted: bool
    trace: List[Tuple[str, str, str, str]] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def format_report(self, parser: Optional["LRParserBase"] = None) -> str:
        title = parser.parser_name if parser is not None else "LR Parser"
        lines = [f"=== {title} ==="]
        if parser is not None:
            lines.append("Augmented Grammar:\n" + parser.aug_grammar.format_grammar())
            lines.append("\nItem Sets:")
            lines.append(parser.format_states())
            lines.append("\nParsing Table (ACTION / GOTO):")
            lines.append(parser.format_table())
        if self.conflicts:
            lines.append("\nConflicts detected:")
            lines.extend(f"  - {c}" for c in self.conflicts)
        if self.trace:
            lines.append("\nParse Trace:")
            lines.append(format_trace_table(["State Stack", "Symbol Stack", "Input", "Action"], self.trace))
        if self.accepted:
            lines.append("\nResult: ACCEPTED")
        else:
            lines.append(f"\nResult: REJECTED ({self.error})")
        return "\n".join(lines)


class LRParserBase:
    """Common LR table builder helpers and deterministic table-driven LR parser."""

    parser_name = "LR Parser"

    def __init__(self, grammar: Grammar) -> None:
        self.grammar = grammar
        self.aug_grammar = grammar.augmented()
        self.productions = self.aug_grammar.productions
        self.action: Dict[Tuple[int, str], str] = {}
        self.goto: Dict[Tuple[int, str], int] = {}
        self.conflicts: List[str] = []
        self.state_count: int = 0

    @property
    def has_conflicts(self) -> bool:
        return len(self.conflicts) > 0

    def _set_action(self, state: int, terminal: str, value: str) -> None:
        key = (state, terminal)
        existing = self.action.get(key)
        if existing is not None and existing != value:
            kind = "Shift/Reduce" if (existing.startswith("s") or value.startswith("s")) else "Reduce/Reduce"
            self.conflicts.append(
                f"{kind} conflict at ACTION[{state}, {terminal}]: '{existing}' vs '{value}'"
            )
            return
        self.action[key] = value

    def _populate_lr1_tables(
        self,
        states: Sequence[FrozenSet[LR1Item]],
        transitions: Dict[Tuple[int, str], int],
    ) -> None:
        """Fill ACTION and GOTO tables from LR(1) or merged LALR(1) item sets."""
        for state_id, items in enumerate(states):
            for item in items:
                prod = self.productions[item.prod_index]
                if item.dot < len(prod.rhs):
                    sym = prod.rhs[item.dot]
                    target = transitions.get((state_id, sym))
                    if target is None:
                        continue
                    if sym in self.grammar.non_terminal_set:
                        self.goto[(state_id, sym)] = target
                    else:
                        self._set_action(state_id, sym, f"s{target}")
                else:
                    if item.prod_index == 0 and item.lookahead == END_MARKER:
                        self._set_action(state_id, END_MARKER, "acc")
                    else:
                        self._set_action(state_id, item.lookahead, f"r{item.prod_index}")

    def format_states(self) -> str:
        raise NotImplementedError

    def format_table(self) -> str:
        action_cols = [*self.grammar.terminals, END_MARKER]
        goto_cols = list(self.grammar.non_terminals)
        headers = ["State", *action_cols, *goto_cols]
        rows: List[List[str]] = []
        for state in range(self.state_count):
            row = [f"I{state}"]
            for term in action_cols:
                row.append(self.action.get((state, term), ""))
            for nt in goto_cols:
                target = self.goto.get((state, nt))
                row.append(str(target) if target is not None else "")
            rows.append(row)
        return format_trace_table(headers, rows)

    def parse(self, tokens: Sequence[str]) -> LRParseResult:
        if self.has_conflicts:
            return LRParseResult(
                accepted=False,
                conflicts=list(self.conflicts),
                error=f"Grammar has {len(self.conflicts)} conflict(s) under {self.parser_name}.",
            )

        input_tokens = ensure_end_marker(tokens)
        state_stack: List[int] = [0]
        symbol_stack: List[str] = [END_MARKER]
        trace: List[Tuple[str, str, str, str]] = []
        pos = 0

        while True:
            state = state_stack[-1]
            lookahead = input_tokens[pos]
            state_str = " ".join(str(s) for s in state_stack)
            sym_str = " ".join(symbol_stack)
            input_str = " ".join(input_tokens[pos:])

            act = self.action.get((state, lookahead))
            if act is None:
                err = f"Syntax error at token '{lookahead}' (index {pos}) in state I{state}"
                trace.append((state_str, sym_str, input_str, f"Error: {err}"))
                return LRParseResult(accepted=False, trace=trace, error=err)

            if act == "acc":
                trace.append((state_str, sym_str, input_str, "Accept"))
                return LRParseResult(accepted=True, trace=trace)

            if act.startswith("s"):
                next_state = int(act[1:])
                trace.append((state_str, sym_str, input_str, f"Shift '{lookahead}', goto I{next_state}"))
                state_stack.append(next_state)
                symbol_stack.append(lookahead)
                pos += 1
            elif act.startswith("r"):
                prod_idx = int(act[1:])
                prod = self.productions[prod_idx]
                rhs_len = len(prod.rhs)
                if rhs_len > 0:
                    del state_stack[-rhs_len:]
                    del symbol_stack[-rhs_len:]
                top_state = state_stack[-1]
                goto_state = self.goto.get((top_state, prod.lhs))
                if goto_state is None:
                    err = f"Missing GOTO[{top_state}, {prod.lhs}]"
                    trace.append((state_str, sym_str, input_str, f"Error: {err}"))
                    return LRParseResult(accepted=False, trace=trace, error=err)
                trace.append(
                    (state_str, sym_str, input_str, f"Reduce by {prod} (goto I{goto_state})")
                )
                symbol_stack.append(prod.lhs)
                state_stack.append(goto_state)
            else:
                err = f"Invalid action '{act}'"
                trace.append((state_str, sym_str, input_str, err))
                return LRParseResult(accepted=False, trace=trace, error=err)
