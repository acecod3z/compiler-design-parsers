"""Unified CLI runner for all 8 Compiler Design parsers."""

from __future__ import annotations

import argparse
from typing import Callable, Dict

from parsers import (
    backtracking,
    clr,
    lalr,
    operator_precedence,
    predictive_ll1,
    recursive_descent,
    shift_reduce,
    slr,
)

PARSERS: Dict[str, Callable[[], None]] = {
    "recursive-descent": recursive_descent.demo,
    "ll1": predictive_ll1.demo,
    "backtracking": backtracking.demo,
    "shift-reduce": shift_reduce.demo,
    "operator-precedence": operator_precedence.demo,
    "slr": slr.demo,
    "clr": clr.demo,
    "lalr": lalr.demo,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Compiler Design parser demonstrations."
    )
    parser.add_argument(
        "algorithm",
        nargs="?",
        default="all",
        choices=["all", *PARSERS.keys()],
        help="Parser algorithm to demonstrate (default: all).",
    )
    args = parser.parse_args()

    selected = list(PARSERS.keys()) if args.algorithm == "all" else [args.algorithm]
    for idx, name in enumerate(selected):
        if idx > 0:
            print("\n" + "=" * 72 + "\n")
        PARSERS[name]()


if __name__ == "__main__":
    main()
