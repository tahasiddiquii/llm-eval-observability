"""Command-line entry point: ``llm-eval eval|compare|ask``."""

from __future__ import annotations

import argparse
import json
import sys


def _cmd_eval(_: argparse.Namespace) -> int:
    from llm_eval.harness import main as eval_main

    return eval_main()


def _cmd_compare(_: argparse.Namespace) -> int:
    from llm_eval.experiments import main as compare_main

    return compare_main()


def _cmd_ask(args: argparse.Namespace) -> int:
    from llm_eval.config import get_settings
    from llm_eval.rag import RagConfig, RagSystem

    settings = get_settings()
    rag = RagSystem(settings, config=RagConfig(name="cli", k=args.k or settings.retrieval_k))
    result = rag.answer(args.question)
    print(
        json.dumps(
            {
                "answer": result.answer,
                "retrieved": result.context_ids,
                "scores": [round(s, 3) for s in result.scores],
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-eval", description="LLM/RAG evaluation + observability."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="Run the golden dataset through the harness + quality gate.")
    ev.set_defaults(func=_cmd_eval)

    cmp = sub.add_parser("compare", help="A/B compare retrieval-depth configurations.")
    cmp.set_defaults(func=_cmd_compare)

    ask = sub.add_parser("ask", help="Ask the RAG system under test a single question.")
    ask.add_argument("question")
    ask.add_argument("--k", type=int, default=0)
    ask.set_defaults(func=_cmd_ask)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
