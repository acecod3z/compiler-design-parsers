"""Comprehensive test suite for all 8 Compiler Design parsers."""

import unittest

from parsers.backtracking import BacktrackingParser
from parsers.clr import CLRParser
from parsers.grammar import EPSILON, Grammar, tokenize_expression
from parsers.lalr import LALRParser
from parsers.operator_precedence import OperatorPrecedenceParser
from parsers.predictive_ll1 import PredictiveLL1Parser
from parsers.recursive_descent import parse_expression
from parsers.shift_reduce import ShiftReduceParser
from parsers.slr import SLRParser

EXPR_LL1_GRAMMAR = Grammar.from_text(
    """
    E  -> T E'
    E' -> + T E' | ε
    T  -> F T'
    T' -> * F T' | ε
    F  -> ( E ) | id
    """
)

EXPR_LR_GRAMMAR = Grammar.from_text(
    """
    E -> E + T | T
    T -> T * F | F
    F -> ( E ) | id
    """
)

OP_PREC_GRAMMAR = Grammar.from_text(
    """
    E -> E + E | E * E | ( E ) | id
    """
)

CLR_ONLY_AND_LALR_GRAMMAR = Grammar.from_text(
    """
    S -> C C
    C -> c C | d
    """
)

# Classic grammar that is CLR(1) & LALR(1), but NOT SLR(1)
NON_SLR_LALR_GRAMMAR = Grammar.from_text(
    """
    S -> L = R | R
    L -> * R | id
    R -> L
    """
)

# Classic grammar that is CLR(1), but has a Reduce/Reduce conflict in LALR(1)
CLR_NOT_LALR_GRAMMAR = Grammar.from_text(
    """
    S -> a A d | b B d | a B e | b A e
    A -> c
    B -> c
    """
)


class TestGrammarUtilities(unittest.TestCase):
    def test_first_and_follow(self) -> None:
        first = EXPR_LL1_GRAMMAR.compute_first()
        follow = EXPR_LL1_GRAMMAR.compute_follow(first)
        self.assertEqual(first["E"], {"(", "id"})
        self.assertEqual(first["E'"], {"+", EPSILON})
        self.assertEqual(follow["E"], {")", "$"})
        self.assertEqual(follow["T"], {"+", ")", "$"})


class TestTopDownParsers(unittest.TestCase):
    def test_recursive_descent_valid_and_invalid(self) -> None:
        ok = parse_expression("a + b * (c - 42) / x")
        self.assertTrue(ok.accepted)
        self.assertIsNotNone(ok.tree)

        bad_empty = parse_expression("")
        self.assertFalse(bad_empty.accepted)

        bad_syntax = parse_expression("a + * b")
        self.assertFalse(bad_syntax.accepted)

        bad_unclosed = parse_expression("(a + b")
        self.assertFalse(bad_unclosed.accepted)

    def test_predictive_ll1(self) -> None:
        parser = PredictiveLL1Parser(EXPR_LL1_GRAMMAR)
        self.assertTrue(parser.is_ll1)
        self.assertTrue(parser.parse(tokenize_expression("id + id * (id + id)")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("id + * id")).accepted)

        # Left-recursive grammar is not LL(1)
        bad_ll1 = PredictiveLL1Parser(EXPR_LR_GRAMMAR)
        self.assertFalse(bad_ll1.is_ll1)
        self.assertFalse(bad_ll1.parse(tokenize_expression("id")).accepted)

    def test_backtracking_parser(self) -> None:
        grammar = Grammar.from_text(
            """
            S -> c A d
            A -> a b | a
            """
        )
        parser = BacktrackingParser(grammar)
        res_short = parser.parse(["c", "a", "d"])
        self.assertTrue(res_short.accepted)
        self.assertGreater(res_short.backtracks, 0)

        res_long = parser.parse(["c", "a", "b", "d"])
        self.assertTrue(res_long.accepted)

        self.assertFalse(parser.parse(["c", "a", "c"]).accepted)


class TestBottomUpParsers(unittest.TestCase):
    def test_shift_reduce(self) -> None:
        parser = ShiftReduceParser(EXPR_LR_GRAMMAR)
        self.assertTrue(parser.parse(tokenize_expression("id + id * id")).accepted)
        self.assertTrue(parser.parse(tokenize_expression("(id + id) * id")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("id + * id")).accepted)

    def test_operator_precedence(self) -> None:
        parser = OperatorPrecedenceParser(OP_PREC_GRAMMAR)
        self.assertEqual(parser.leading["E"], {"+", "*", "(", "id"})
        self.assertEqual(parser.trailing["E"], {"+", "*", ")", "id"})
        self.assertTrue(parser.parse(tokenize_expression("id + id * (id + id)")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("id id")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("id ( id )")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("( + )")).accepted)

        with self.assertRaises(ValueError):
            OperatorPrecedenceParser(Grammar.from_text("S -> A B\nA -> a\nB -> b"))

    def test_slr_parser(self) -> None:
        parser = SLRParser(EXPR_LR_GRAMMAR)
        self.assertFalse(parser.has_conflicts)
        self.assertTrue(parser.parse(tokenize_expression("(id + id) * id")).accepted)
        self.assertFalse(parser.parse(tokenize_expression("id +")).accepted)

        # Verify SLR fails on classic non-SLR grammar
        slr_conflict = SLRParser(NON_SLR_LALR_GRAMMAR)
        self.assertTrue(slr_conflict.has_conflicts)

    def test_clr_and_lalr_parsers(self) -> None:
        clr_parser = CLRParser(CLR_ONLY_AND_LALR_GRAMMAR)
        lalr_parser = LALRParser(CLR_ONLY_AND_LALR_GRAMMAR)
        self.assertFalse(clr_parser.has_conflicts)
        self.assertFalse(lalr_parser.has_conflicts)
        self.assertLess(lalr_parser.state_count, clr_parser.state_count)

        for tokens in (["d", "d"], ["c", "d", "c", "d"], ["c", "c", "d", "d"]):
            self.assertTrue(clr_parser.parse(tokens).accepted)
            self.assertTrue(lalr_parser.parse(tokens).accepted)

        for bad in (["c", "d"], ["d", "d", "d"], ["c"]):
            self.assertFalse(clr_parser.parse(bad).accepted)
            self.assertFalse(lalr_parser.parse(bad).accepted)

    def test_non_slr_is_valid_in_clr_and_lalr(self) -> None:
        clr_p = CLRParser(NON_SLR_LALR_GRAMMAR)
        lalr_p = LALRParser(NON_SLR_LALR_GRAMMAR)
        self.assertFalse(clr_p.has_conflicts)
        self.assertFalse(lalr_p.has_conflicts)
        self.assertTrue(clr_p.parse(["*", "id", "=", "id"]).accepted)
        self.assertTrue(lalr_p.parse(["*", "id", "=", "id"]).accepted)

    def test_clr_handles_grammar_where_lalr_has_rr_conflict(self) -> None:
        clr_p = CLRParser(CLR_NOT_LALR_GRAMMAR)
        lalr_p = LALRParser(CLR_NOT_LALR_GRAMMAR)
        self.assertFalse(clr_p.has_conflicts)
        self.assertTrue(lalr_p.has_conflicts)
        self.assertTrue(clr_p.parse(["a", "c", "d"]).accepted)
        self.assertTrue(clr_p.parse(["b", "c", "e"]).accepted)


if __name__ == "__main__":
    unittest.main()
