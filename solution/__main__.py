"""CLI: python -m solution {index, predict, evaluate, view} (see docs/BUILD.md)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from .access import ROLES, view
from .evaluate import compute_metrics, mismatches, p95
from .kb import INDEX_PATH, build_index, load_index, save_index
from .llm import make_writer
from .pipeline import analyse, fallback


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader (KEY=VALUE lines); real environment variables win."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and key and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def run_one(ticket, index: dict, llm, line_no: int) -> dict:
    started = time.perf_counter()
    ticket_id = ticket.get("ticket_id") if isinstance(ticket, dict) else None
    try:
        if not isinstance(ticket, dict) or not ticket.get("ticket_id"):
            raise ValueError("ticket is not an object with a ticket_id")
        return analyse(ticket, index, llm)
    except Exception as exc:  # never skip a ticket: write a manual-routing record instead
        print(f"warning: ticket {ticket_id or line_no} failed: {exc}", file=sys.stderr)
        return fallback(ticket_id or f"line-{line_no}", str(exc), (time.perf_counter() - started) * 1000)


def cmd_index(args) -> None:
    index = build_index(Path(args.tickets))
    save_index(index, Path(args.out))
    print(f"indexed {len(index['docs'])} documents ({len(index['source_ids'])} source ids) -> {args.out}")


def cmd_predict(args) -> None:
    index, llm = load_index(), make_writer()
    count = 0
    with open(args.input, encoding="utf-8") as src, open(args.output, "w", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            try:
                ticket = json.loads(line)
            except json.JSONDecodeError as exc:
                ticket = {"_error": str(exc)}
            dst.write(json.dumps(run_one(ticket, index, llm, line_no), ensure_ascii=False) + "\n")
            count += 1
    print(f"wrote {count} predictions -> {args.output}")


def cmd_evaluate(args) -> None:
    gold_items = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    index, llm = load_index(), make_writer()
    preds = [run_one(item["input"], index, llm, i) for i, item in enumerate(gold_items, 1)]
    metrics = compute_metrics(preds, [item["gold"] for item in gold_items])
    out = {"schema_version": "1.0", "candidate_name": os.environ.get("CANDIDATE_NAME", "candidate"),
           "dataset": Path(args.gold).name, "n_tickets": len(gold_items), "metrics": metrics}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    latencies = [p["telemetry"]["latency_ms"] for p in preds]
    print(f"p95 latency: {p95(latencies):.2f} ms over {len(latencies)} tickets", file=sys.stderr)
    for line in mismatches(preds, gold_items):
        print(line, file=sys.stderr)
    if args.predictions_out:
        with open(args.predictions_out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in preds)


def cmd_view(args) -> None:
    with open(args.predictions, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                pred = json.loads(line)
                if pred.get("ticket_id") == args.ticket_id:
                    print(json.dumps(view(pred, args.role, args.user, args.assigned_to), indent=2, ensure_ascii=False))
                    return
    sys.exit(f"ticket {args.ticket_id} not found in {args.predictions}")


def main(argv=None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m solution", description="AI support ticket assistant")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("index", help="build the knowledge-base search index")
    p.add_argument("--tickets", default="data/tickets/past_tickets.json")
    p.add_argument("--out", default=str(INDEX_PATH))
    p.set_defaults(func=cmd_index)
    p = sub.add_parser("predict", help="analyse a JSONL file of tickets")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(func=cmd_predict)
    p = sub.add_parser("evaluate", help="compute the 5 metrics against a gold file")
    p.add_argument("--gold", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--predictions-out", help="optional: also save the predictions as JSONL")
    p.set_defaults(func=cmd_evaluate)
    p = sub.add_parser("view", help="show one ticket as a given viewer may see it")
    p.add_argument("--predictions", required=True)
    p.add_argument("--ticket-id", required=True)
    p.add_argument("--role", required=True, choices=ROLES)
    p.add_argument("--user")
    p.add_argument("--assigned-to")
    p.set_defaults(func=cmd_view)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
