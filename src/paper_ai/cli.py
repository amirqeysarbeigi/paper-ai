from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from .service import evidence_markdown, ingest, retrieve
from .storage import Store, data_home


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paper-ai", description="Local research-PDF evidence retrieval"
    )
    p.add_argument(
        "--data-dir", help="Local storage directory (default: ~/.local/share/paper-ai)"
    )
    p.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    subs = p.add_subparsers(dest="command", required=True)
    add = subs.add_parser("add", help="Parse and index a PDF")
    add.add_argument("pdf", type=Path)
    add.add_argument(
        "--force",
        action="store_true",
        help="Rebuild while retaining previous local generations",
    )
    add.add_argument(
        "--no-compile",
        action="store_true",
        help="Disable Docling Torch compilation if first-page startup stalls",
    )
    query = subs.add_parser("query", help="Retrieve LLM-ready evidence")
    query.add_argument("paper")
    query.add_argument("question")
    query.add_argument("--top-k", type=int, default=6)
    query.add_argument("--format", choices=["markdown", "json"], default="markdown")
    chat = subs.add_parser("chat", help="Alias for query with Markdown evidence")
    chat.add_argument("paper")
    chat.add_argument("question")
    chat.add_argument("--top-k", type=int, default=6)
    subs.add_parser("list", help="List ingested papers")
    remove = subs.add_parser("remove", help="Remove one paper and its local artifacts")
    remove.add_argument("paper")
    remove.add_argument("--yes", action="store_true", help="Confirm removal")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    store = Store(data_home(args.data_dir))
    store.initialize()
    try:
        if args.command == "add":
            paper_id, duplicate = ingest(
                store,
                args.pdf,
                force=args.force,
                model=args.model,
                device=args.device,
                compile_models=not args.no_compile,
            )
            print(
                f"Already indexed (unchanged): {paper_id}"
                if duplicate
                else f"Indexed: {paper_id}"
            )
        elif args.command == "list":
            for row in store.list_papers():
                print(f"{row['id']}\t{row['title']}")
        elif args.command == "remove":
            row = store.find_paper(args.paper)
            if not args.yes or row["id"] != args.paper:
                raise ValueError(
                    f"Refusing to remove {row['id']} without full ID and --yes."
                )
            store.remove(row["id"])
            print(f"Removed: {row['id']}")
        else:
            row, hits = retrieve(
                store,
                args.paper,
                args.question,
                limit=args.top_k,
                model=args.model,
                device=args.device,
            )
            if args.command == "query" and args.format == "json":
                print(
                    json.dumps(
                        {
                            "paper_id": row["id"],
                            "question": args.question,
                            "evidence": hits,
                        },
                        indent=2,
                    )
                )
            else:
                print(evidence_markdown(row, args.question, hits))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"paper-ai: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
