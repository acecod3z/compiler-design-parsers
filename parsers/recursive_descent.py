"""Recursive Descent Parser (Top-Down without backtracking).

Grammar (left-recursion eliminated):
    E  -> T E'
    E' -> + T E' | - T E' | ε
    T  -> F T'
    T' -> * F T' | / F T' | ε
    F  -> ( E ) | id | num
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional, Tuple

from parsers.grammar import END_MARKER, EPSILON, ParseTreeNode, format_trace_table

_TOKEN_SPEC = re.compile(
    r"\s*(?:(?P<num>\d+(?:\.\d+)?)|(?P<id>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>[+\-*/()])|(?P<err>\S))"
)


@dataclass(frozen=True)
class Token:
    kind: str
    lexeme: str
    position: int


@dataclass
class RecursiveDescentResult:
    accepted: bool
    tree: Optional[ParseTreeNode]
    trace: List[Tuple[str, str, str]] = field(default_factory=list)
    error: Optional[str] = None

    def format_report(self) -> str:
        lines = ["=== Recursive Descent Parser ==="]
        lines.append(format_trace_table(["Function", "Lookahead", "Action"], self.trace))
        if self.accepted and self.tree is not None:
            lines.append("\nResult: ACCEPTED")
            lines.append("Parse Tree:\n" + self.tree.format_tree())
        else:
            lines.append(f"\nResult: REJECTED ({self.error})")
        return "\n".join(lines)


def lex_arithmetic(expr: str) -> List[Token]:
    """Tokenize an arithmetic expression into Token objects terminated by $."""
    tokens: List[Token] = []
    pos = 0
    while pos < len(expr):
        match = _TOKEN_SPEC.match(expr, pos)
        if not match:
            break
        if match.group("err") is not None:
            raise SyntaxError(f"Unexpected character '{match.group('err')}' at index {match.start('err')}")
        if match.group("num") is not None:
            tokens.append(Token("num", match.group("num"), match.start("num")))
        elif match.group("id") is not None:
            tokens.append(Token("id", match.group("id"), match.start("id")))
        elif match.group("op") is not None:
            op = match.group("op")
            tokens.append(Token(op, op, match.start("op")))
        pos = match.end()
    tokens.append(Token(END_MARKER, END_MARKER, len(expr)))
    return tokens


class RecursiveDescentParser:
    """Hand-crafted LL(1) recursive descent parser for arithmetic expressions."""

    def __init__(self, tokens: List[Token]) -> None:
        self.tokens = tokens
        self.index = 0
        self.trace: List[Tuple[str, str, str]] = []

    @property
    def lookahead(self) -> Token:
        return self.tokens[self.index]

    def _log(self, func_name: str, action: str) -> None:
        self.trace.append((func_name, f"{self.lookahead.kind} ({self.lookahead.lexeme})", action))

    def _match(self, expected: str, caller: str) -> ParseTreeNode:
        tok = self.lookahead
        if tok.kind != expected:
            raise SyntaxError(
                f"Expected '{expected}' but found '{tok.lexeme}' ({tok.kind}) at index {tok.position}"
            )
        self._log(caller, f"Match '{tok.lexeme}'")
        self.index += 1
        label = tok.kind if tok.kind == tok.lexeme else f"{tok.kind}:{tok.lexeme}"
        return ParseTreeNode(label)

    def parse(self) -> RecursiveDescentResult:
        try:
            root = self._parse_E()
            if self.lookahead.kind != END_MARKER:
                tok = self.lookahead
                raise SyntaxError(
                    f"Unexpected trailing token '{tok.lexeme}' at index {tok.position}"
                )
            self._log("parse", "Accept ($)")
            return RecursiveDescentResult(accepted=True, tree=root, trace=self.trace)
        except SyntaxError as exc:
            self._log("error", str(exc))
            return RecursiveDescentResult(accepted=False, tree=None, trace=self.trace, error=str(exc))

    def _parse_E(self) -> ParseTreeNode:
        self._log("E", "Apply E -> T E'")
        return ParseTreeNode("E", [self._parse_T(), self._parse_E_prime()])

    def _parse_E_prime(self) -> ParseTreeNode:
        if self.lookahead.kind in {"+", "-"}:
            op = self.lookahead.kind
            self._log("E'", f"Apply E' -> {op} T E'")
            return ParseTreeNode("E'", [self._match(op, "E'"), self._parse_T(), self._parse_E_prime()])
        self._log("E'", f"Apply E' -> {EPSILON}")
        return ParseTreeNode("E'", [ParseTreeNode(EPSILON)])

    def _parse_T(self) -> ParseTreeNode:
        self._log("T", "Apply T -> F T'")
        return ParseTreeNode("T", [self._parse_F(), self._parse_T_prime()])

    def _parse_T_prime(self) -> ParseTreeNode:
        if self.lookahead.kind in {"*", "/"}:
            op = self.lookahead.kind
            self._log("T'", f"Apply T' -> {op} F T'")
            return ParseTreeNode("T'", [self._match(op, "T'"), self._parse_F(), self._parse_T_prime()])
        self._log("T'", f"Apply T' -> {EPSILON}")
        return ParseTreeNode("T'", [ParseTreeNode(EPSILON)])

    def _parse_F(self) -> ParseTreeNode:
        if self.lookahead.kind == "(":
            self._log("F", "Apply F -> ( E )")
            return ParseTreeNode("F", [self._match("(", "F"), self._parse_E(), self._match(")", "F")])
        if self.lookahead.kind in {"id", "num"}:
            kind = self.lookahead.kind
            self._log("F", f"Apply F -> {kind}")
            return ParseTreeNode("F", [self._match(kind, "F")])
        tok = self.lookahead
        raise SyntaxError(
            f"Expected '(', identifier, or number in F, got '{tok.lexeme}' at index {tok.position}"
        )


def parse_expression(expr: str) -> RecursiveDescentResult:
    """Convenience helper to lex and parse an arithmetic expression."""
    try:
        tokens = lex_arithmetic(expr)
    except SyntaxError as exc:
        return RecursiveDescentResult(accepted=False, tree=None, trace=[], error=str(exc))
    return RecursiveDescentParser(tokens).parse()


DEFAULT_INPUT = "a + b * (c - 42)"


def demo(expr: str = DEFAULT_INPUT) -> None:
    print(f"Input: {expr}\n")
    print(parse_expression(expr).format_report())


if __name__ == "__main__":
    demo()
