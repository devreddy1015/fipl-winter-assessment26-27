"""The five metrics, exactly as defined in validation/VALIDATION.md."""
import math


def f1(pred_pos: list[bool], gold_pos: list[bool]) -> float:
    tp = sum(p and g for p, g in zip(pred_pos, gold_pos))
    fp = sum(p and not g for p, g in zip(pred_pos, gold_pos))
    fn = sum(g and not p for p, g in zip(pred_pos, gold_pos))
    if tp + fp + fn == 0:
        return 1.0  # no predicted and no gold positives
    return 2 * tp / (2 * tp + fp + fn)


def compute_metrics(preds: list[dict], golds: list[dict]) -> dict:
    n = len(golds)
    solv = sum(p["solvable_by_ai"]["value"] == g["solvable_by_ai"] for p, g in zip(preds, golds)) / n
    clarity = f1([not p["clarity"]["is_clear"] for p in preds], [not g["is_clear"] for g in golds])
    routing = f1([p["requires_technical_team"] for p in preds], [g["requires_technical_team"] for g in golds])
    with_sources = [(p, g) for p, g in zip(preds, golds) if g.get("relevant_source_ids")]
    hits = sum(any(c["id"] in g["relevant_source_ids"] for c in p["citations"]) for p, g in with_sources)
    citation = hits / len(with_sources) if with_sources else 0.0
    cost = sum(p["telemetry"]["cost_usd"] for p in preds) / n
    return {k: round(v, 4) for k, v in {
        "solvability_accuracy": solv, "clarity_f1": clarity, "technical_routing_f1": routing,
        "citation_hit_rate": citation, "avg_cost_usd_per_ticket": cost}.items()}


def p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0.0


def mismatches(preds: list[dict], gold_items: list[dict]) -> list[str]:
    """Human-readable list of every disagreement with gold (printed to stderr by `evaluate`)."""
    lines = []
    for p, item in zip(preds, gold_items):
        g, tid = item["gold"], item["input"]["ticket_id"]
        checks = [("solvable", p["solvable_by_ai"]["value"], g["solvable_by_ai"]),
                  ("is_clear", p["clarity"]["is_clear"], g["is_clear"]),
                  ("technical", p["requires_technical_team"], g["requires_technical_team"]),
                  ("module", p["classification"]["module"], g["module"])]
        for name, got, want in checks:
            if got != want:
                lines.append(f"{tid}: {name} predicted={got} gold={want}")
        cited = [c["id"] for c in p["citations"]]
        if g.get("relevant_source_ids") and not set(cited) & set(g["relevant_source_ids"]):
            lines.append(f"{tid}: citations {cited} miss gold {g['relevant_source_ids']}")
    return lines
