"""Shared context-free grammar representation, FIRST/FOLLOW, and token utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

EPSILON = "ε"
END_MARKER = "$"

_EPSILON_ALIASES = {"ε", "eps", "epsilon", "lambda", "λ", ""}


@dataclass(frozen=True)
class Production:
    """A single context-free grammar production A -> rhs."""

    lhs: str
    rhs: Tuple[str, ...]

    def is_epsilon(self) -> bool:
        return len(self.rhs) == 0

    def __str__(self) -> str:
        rhs_str = EPSILON if self.is_epsilon() else " ".join(self.rhs)
        return f"{self.lhs} -> {rhs_str}"


@dataclass
class ParseTreeNode:
    """Node in a concrete parse tree."""

    symbol: str
    children: List["ParseTreeNode"] = field(default_factory=list)

    def format_tree(self, indent: str = "", is_last: bool = True, _is_root: bool = True) -> str:
        if _is_root:
            lines = [self.symbol]
            child_indent = ""
        else:
            connector = "└── " if is_last else "├── "
            lines = [f"{indent}{connector}{self.symbol}"]
            child_indent = indent + ("    " if is_last else "│   ")
        for idx, child in enumerate(self.children):
            lines.append(
                child.format_tree(child_indent, idx == len(self.children) - 1, _is_root=False)
            )
        return "\n".join(lines)


class Grammar:
    """Context-Free Grammar with FIRST and FOLLOW computation."""

    def __init__(
        self,
        productions: Sequence[Production],
        start_symbol: Optional[str] = None,
    ) -> None:
        if not productions:
            raise ValueError("Grammar must contain at least one production.")
        self.productions: List[Production] = list(productions)
        self.start_symbol: str = start_symbol or self.productions[0].lhs

        self.non_terminals: List[str] = []
        seen_nt: Set[str] = set()
        for prod in self.productions:
            if prod.lhs not in seen_nt:
                seen_nt.add(prod.lhs)
                self.non_terminals.append(prod.lhs)

        self.non_terminal_set: Set[str] = set(self.non_terminals)
        self.terminals: List[str] = []
        seen_t: Set[str] = set()
        for prod in self.productions:
            for sym in prod.rhs:
                if sym not in self.non_terminal_set and sym not in seen_t:
                    seen_t.add(sym)
                    self.terminals.append(sym)
        self.terminal_set: Set[str] = set(self.terminals)

        self.by_lhs: Dict[str, List[Production]] = {nt: [] for nt in self.non_terminals}
        for prod in self.productions:
            self.by_lhs[prod.lhs].append(prod)

    @classmethod
    def from_text(cls, text: str, start_symbol: Optional[str] = None) -> "Grammar":
        """Parse a grammar from multi-line text like 'E -> E + T | T'."""
        productions: List[Production] = []
        for raw_line in text.strip().splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if "->" not in line:
                raise ValueError(f"Invalid production line (missing '->'): {raw_line}")
            lhs, rhs_all = line.split("->", 1)
            lhs = lhs.strip()
            if not lhs:
                raise ValueError(f"Empty LHS in production: {raw_line}")
            for alt in rhs_all.split("|"):
                tokens = alt.strip().split()
                if not tokens or (len(tokens) == 1 and tokens[0].lower() in _EPSILON_ALIASES):
                    productions.append(Production(lhs, ()))
                else:
                    productions.append(Production(lhs, tuple(tokens)))
        return cls(productions, start_symbol=start_symbol)

    def augmented(self, augmented_start: Optional[str] = None) -> "Grammar":
        """Return an augmented grammar S' -> S."""
        aug = augmented_start or f"{self.start_symbol}'"
        while aug in self.non_terminal_set or aug in self.terminal_set:
            aug += "'"
        return Grammar([Production(aug, (self.start_symbol,)), *self.productions], start_symbol=aug)

    def compute_first(self) -> Dict[str, Set[str]]:
        """Compute FIRST sets for all symbols (terminals and non-terminals)."""
        first: Dict[str, Set[str]] = {t: {t} for t in self.terminals}
        for nt in self.non_terminals:
            first[nt] = set()

        changed = True
        while changed:
            changed = False
            for prod in self.productions:
                target = first[prod.lhs]
                if prod.is_epsilon():
                    if EPSILON not in target:
                        target.add(EPSILON)
                        changed = True
                    continue

                all_nullable = True
                for sym in prod.rhs:
                    sym_first = first.setdefault(sym, {sym})
                    before = len(target)
                    target.update(sym_first - {EPSILON})
                    if len(target) != before:
                        changed = True
                    if EPSILON not in sym_first:
                        all_nullable = False
                        break
                if all_nullable and EPSILON not in target:
                    target.add(EPSILON)
                    changed = True
        return first

    def first_of_sequence(
        self, seq: Sequence[str], first: Optional[Dict[str, Set[str]]] = None
    ) -> Set[str]:
        """Compute FIRST(alpha) for a sequence of grammar symbols."""
        if first is None:
            first = self.compute_first()
        result: Set[str] = set()
        if not seq:
            result.add(EPSILON)
            return result

        for sym in seq:
            sym_first = first.get(sym, {sym})
            result.update(sym_first - {EPSILON})
            if EPSILON not in sym_first:
                return result
        result.add(EPSILON)
        return result

    def compute_follow(
        self, first: Optional[Dict[str, Set[str]]] = None
    ) -> Dict[str, Set[str]]:
        """Compute FOLLOW sets for all non-terminals."""
        if first is None:
            first = self.compute_first()
        follow: Dict[str, Set[str]] = {nt: set() for nt in self.non_terminals}
        follow[self.start_symbol].add(END_MARKER)

        changed = True
        while changed:
            changed = False
            for prod in self.productions:
                rhs = prod.rhs
                for idx, sym in enumerate(rhs):
                    if sym not in self.non_terminal_set:
                        continue
                    beta = rhs[idx + 1 :]
                    first_beta = self.first_of_sequence(beta, first)
                    before = len(follow[sym])
                    follow[sym].update(first_beta - {EPSILON})
                    if EPSILON in first_beta:
                        follow[sym].update(follow[prod.lhs])
                    if len(follow[sym]) != before:
                        changed = True
        return follow

    def format_grammar(self) -> str:
        return "\n".join(f"  ({i}) {prod}" for i, prod in enumerate(self.productions))


_EXPR_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|([+\-*/^()=])|(\S))")


def tokenize_expression(text: str, map_identifiers_to_id: bool = True) -> List[str]:
    """Tokenize an arithmetic/assignment input into terminal symbols."""
    tokens: List[str] = []
    pos = 0
    while pos < len(text):
        match = _EXPR_TOKEN_RE.match(text, pos)
        if not match:
            break
        num, ident, op, other = match.groups()
        pos = match.end()
        if num is not None:
            tokens.append("id" if map_identifiers_to_id else num)
        elif ident is not None:
            tokens.append("id" if (map_identifiers_to_id or ident == "id") else ident)
        elif op is not None:
            tokens.append(op)
        elif other is not None:
            tokens.append(other)
    return tokens


def format_trace_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Format an aligned ASCII table for parser trace output."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(str(cell)))

    def fmt_row(values: Sequence[str]) -> str:
        return " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(values))

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    for row in rows:
        lines.append(fmt_row(row))
    return "\n".join(lines)


def ensure_end_marker(tokens: Iterable[str]) -> List[str]:
    """Return token list ending with exactly one '$' end marker."""
    result = list(tokens)
    if not result or result[-1] != END_MARKER:
        result.append(END_MARKER)
    return result
