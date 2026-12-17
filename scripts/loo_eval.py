"""Leave-one-out check on the 60 past tickets (a second, held-out view next to practice_tickets.json).

For each past ticket, the index is rebuilt without it, the ticket is analysed as new, and the result is
compared with labels derived from its own record:
  solvable  = its solution did not route it to the project team / account manager / client IT
  technical = resolved_by_role == "developer"
  is_clear  = its solution does not start with "after asking" (support had to ask for more information)
Run: python scripts/loo_eval.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from solution.evaluate import f1  # noqa: E402
from solution.kb import DEFAULT_TICKETS, OUT_OF_SCOPE_RE, build_index  # noqa: E402
from solution.pipeline import analyse  # noqa: E402

INPUT_FIELDS = ("ticket_id", "created_at", "client_id", "priority", "module", "subject", "description",
                "attachments_text")


def main() -> None:
    tickets = json.loads(DEFAULT_TICKETS.read_text(encoding="utf-8"))
    rows = []
    for i, t in enumerate(tickets):
        index = build_index(tickets=tickets[:i] + tickets[i + 1:])
        pred = analyse({k: t.get(k) for k in INPUT_FIELDS}, index)
        gold = {"solvable": not OUT_OF_SCOPE_RE.search(t["solution"]),
                "technical": t["resolved_by_role"] == "developer",
                "unclear": t["solution"].lower().startswith("after asking")}
        rows.append((t["ticket_id"], pred, gold))

    n = len(rows)
    solv = sum(p["solvable_by_ai"]["value"] == g["solvable"] for _, p, g in rows) / n
    clar = f1([not p["clarity"]["is_clear"] for _, p, _ in rows], [g["unclear"] for _, _, g in rows])
    tech = f1([p["requires_technical_team"] for _, p, _ in rows], [g["technical"] for _, _, g in rows])
    print(json.dumps({"n_tickets": n, "solvability_accuracy": round(solv, 4), "clarity_f1": round(clar, 4),
                      "technical_routing_f1": round(tech, 4)}, indent=2))
    for tid, p, g in rows:
        diffs = []
        if p["solvable_by_ai"]["value"] != g["solvable"]:
            diffs.append(f"solvable={p['solvable_by_ai']['value']} (label {g['solvable']})")
        if p["clarity"]["is_clear"] == g["unclear"]:
            diffs.append(f"is_clear={p['clarity']['is_clear']} (label {not g['unclear']})")
        if p["requires_technical_team"] != g["technical"]:
            diffs.append(f"technical={p['requires_technical_team']} (label {g['technical']})")
        if diffs:
            print(f"{tid}: " + "; ".join(diffs))


if __name__ == "__main__":
    main()
