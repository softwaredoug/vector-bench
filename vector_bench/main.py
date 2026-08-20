"""Command-line entry point for benchmarking vector search applications."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .runner import launch_student
from .search import search
from .storage import read_index, read_queries


def main(argv: Sequence[str] | None = None) -> None:
    """Replay prepared queries against a student search application."""
    parser = argparse.ArgumentParser(prog="vector-bench")
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--query-tick", type=int, default=200)
    parser.add_argument("--query-count", type=int, default=1)
    parser.add_argument("--update-tick", type=int)
    parser.add_argument("--update-count", type=int, default=1)
    parser.add_argument("--update-procedure", choices=("none", "random", "tweak"))
    parser.add_argument("--skip-on-backpressure", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument(
        "--enforce-query-version",
        action="store_true",
        help="exclude recall for queries completed after an index version change",
    )
    parser.add_argument(
        "--verbose",
        nargs="?",
        const="all",
        choices=("query", "updates", "all"),
    )
    parser.add_argument("student_command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.student_command and args.student_command[0] == "--":
        args.student_command = args.student_command[1:]
    if not args.student_command:
        parser.error("a student command is required after --")
    if args.query_tick < 0:
        parser.error("--query-tick must be zero or greater")
    if args.query_count <= 0:
        parser.error("--query-count must be greater than zero")
    if args.update_tick is not None and args.update_tick < 0:
        parser.error("--update-tick must be zero or greater")
    if args.update_count <= 0:
        parser.error("--update-count must be greater than zero")
    if args.update_procedure and args.update_tick is None:
        parser.error("--update-procedure requires --update-tick")
    if args.skip_on_backpressure < 0:
        parser.error("--skip-on-backpressure must be zero or greater")
    if args.update_tick is not None and args.update_procedure is None:
        parser.error("--update-tick requires --update-procedure")
    if args.rounds <= 0:
        parser.error("--rounds must be greater than zero")
    if args.warmup_rounds < 0 or args.warmup_rounds >= args.rounds:
        parser.error("--warmup-rounds must be between zero and rounds - 1")

    query_ids, query_vectors, ground_truth = load_queries(args.queries)
    doc_ids, doc_vectors = (read_index(args.index) if args.update_tick is not None else (None, None))
    with launch_student(args.student_command, args.index) as student:
        search(
            student,
            query_ids,
            query_vectors,
            ground_truth,
            top_k=args.top_k,
            query_tick=args.query_tick,
            query_count=args.query_count,
            doc_ids=doc_ids,
            doc_vectors=doc_vectors,
            update_tick=args.update_tick,
            update_count=args.update_count,
            update_procedure=args.update_procedure,
            skip_on_backpressure=args.skip_on_backpressure,
            rounds=args.rounds,
            warmup_rounds=args.warmup_rounds,
            verbose=args.verbose,
            enforce_query_version=args.enforce_query_version,
        )


def load_queries(
    queries_path: Path,
) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
    """Load query vectors and ranked document IDs from prepared HDF5."""
    query_ids, query_vectors, ground_truth = read_queries(queries_path)
    if not query_ids:
        raise ValueError("Queries file must contain at least one query")
    return query_ids, np.asarray(query_vectors, dtype=np.float32), ground_truth


if __name__ == "__main__":
    main()
