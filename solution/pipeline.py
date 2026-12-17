"""Per-ticket pipeline: retrieve -> classify -> scope -> clarity -> technical -> answer -> confidence."""
import re
import time

from .access import redact
from .retrieve import search
from .rules import CATEGORY_MODULE_OTHER, classify_module, clarity_check, injection_flags, scope_check, technical_check
from .text import error_codes, ticket_text

TICKET_CITE_MIN = 0.28      # a past ticket must reach this relevance to be cited...
TICKET_CITE_RATIO = 0.5     # ...and be at least half as relevant as the best ticket
OFF_MODULE_MIN = 0.50       # ...and, if it belongs to another module, be at least this relevant
NOTE_CITE_MIN = 0.18        # module-note line in the ticket's own module
NOTE_CITE_ANY_MODULE = 0.40  # module-note line from another module
ANSWER_MIN = 0.30           # below this the knowledge base has no answer -> say so
FULL_EVIDENCE = 0.70        # relevance at which evidence counts as "complete" for confidence
MAX_TICKET_CITES, MAX_NOTE_CITES = 3, 2
DETERMINISTIC_MODEL = "none (deterministic retrieval + rules)"


def select_citations(hits: list[dict], module: str) -> list[dict]:
    tickets = [h for h in hits if h["source_type"] == "ticket"]
    top = tickets[0]["relevance"] if tickets else 0.0
    cited = [h for h in tickets if h["relevance"] >= TICKET_CITE_MIN and h["relevance"] >= TICKET_CITE_RATIO * top
             # a weak match from another module is more likely a word overlap than the same problem
             and (h["doc"]["inferred_module"] == module or h["code_match"] or h["relevance"] >= OFF_MODULE_MIN)]
    notes = [h for h in hits if h["source_type"] == "module_note" and (
        h["relevance"] >= NOTE_CITE_ANY_MODULE or (h["doc"]["module"] == module and h["relevance"] >= NOTE_CITE_MIN))]
    return sorted(cited[:MAX_TICKET_CITES] + notes[:MAX_NOTE_CITES], key=lambda h: -h["relevance"])


def _public_steps(hit: dict) -> tuple[str, list[str]]:
    """(short cause/title, steps) from a non-developer source."""
    doc = hit["doc"]
    if hit["source_type"] == "module_note":
        title, _, fix = doc["text"].partition(":")
        if not (doc["is_recipe"] and fix):  # descriptive note lines support a citation but are not steps
            return "", []
        parts = re.split(r";\s*|\.\s+", fix)
    else:
        parts = re.split(r"(?<=\.)\s+", doc["public_solution"])[1:]  # first sentence restates the cause
        title = doc["root_cause"]
    steps = [s.strip().rstrip(".") for s in parts if s.strip()]
    return title.strip(), [s[0].upper() + s[1:] + "." for s in steps]


def _technical_solution(dev_hit: dict | None, cues: list[str], missing: list[str]) -> dict:
    pre = [f"Before changing anything, confirm with support: {', '.join(missing)}."] if missing else []
    if dev_hit:
        doc = dev_hit["doc"]
        components = sorted(set(re.findall(
            r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b|\b[a-z0-9]+(?:-[a-z0-9]+)+\b|\bHF-[\d.]+-\d+\b", doc["dev_fix"])))
        return {"root_cause_hypothesis": f"Same pattern as {doc['id']}: {doc['root_cause']}",
                "fix_steps": pre + [doc["dev_fix"][:1].upper() + doc["dev_fix"][1:].rstrip(".") + "."] + doc["steps"],
                "affected_components": components}
    return {"root_cause_hypothesis": f"System-level fault suspected ({', '.join(cues)}); "
                                     "no matching developer fix in the knowledge base.",
            "fix_steps": pre + ["Reproduce on a test copy with the same version.",
                                "Check application and job logs around the failure time.",
                                "Agree a fix and a test with support before changing production."],
            "affected_components": []}


def _confidence(solvable: bool, scope_conf: float, top_rel: float, code_match: bool, is_clear: bool,
                unknown_code: bool, has_answer: bool) -> float:
    if not solvable:
        return scope_conf  # confidence that routing to a person is right
    conf = 0.15 + 0.7 * min(1.0, top_rel / FULL_EVIDENCE)
    if code_match:
        conf += 0.1
    if not is_clear:
        conf *= 0.75
    if unknown_code:
        conf *= 0.6
    if not has_answer:
        conf = min(conf, 0.3)
    return round(max(0.05, min(0.95, conf)), 2)


def analyse(ticket: dict, index: dict, llm=None) -> dict:
    started = time.perf_counter()
    text = ticket_text(ticket)
    codes = error_codes(text)
    hits = search(text, codes, index)
    module, module_scores = classify_module(text, codes, hits)
    solvable, scope_conf, scope_reason, category = scope_check(text, hits)
    if not solvable and category in CATEGORY_MODULE_OTHER:
        module = "other"
    clarity = clarity_check(ticket, text, codes, module)

    kb_codes = {c for d in index["docs"] for c in d.get("codes", [])}
    unknown_code = bool(codes) and not (set(codes) & kb_codes)
    citations = select_citations(hits, module) if solvable else []
    top_rel = max((h["relevance"] for h in citations), default=0.0)
    code_match = any(h["code_match"] for h in citations)
    has_answer = top_rel >= ANSWER_MIN and not unknown_code

    technical, cues, dev_hit = technical_check(text, hits) if solvable else (False, [], None)
    visibility = "manual" if not solvable else ("technical_restricted" if technical else "direct")

    solution, technical_solution, usage = None, None, {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    if solvable:
        public = [h for h in citations if not (h["source_type"] == "ticket" and h["doc"]["role"] == "developer")]
        if technical and dev_hit:
            # only sources that answer another part of a multi-part ticket, matched on their own sentence
            public = [h for h in public if h["matched_on"] != "ticket" or h["source_type"] == "module_note"]
        causes, steps = [], []
        for hit in public[:2] if has_answer else []:
            cause, s = _public_steps(hit)
            causes.append(cause)
            steps += [x for x in s if x not in steps]
        ask = [f"Ask the client for: {', '.join(clarity['missing_information'])}."] if not clarity["is_clear"] else []
        refs = ", ".join(h["id"] for h in citations[:3])
        if technical:
            technical_solution = _technical_solution(dev_hit, cues, clarity["missing_information"])
            ref = f" (similar to {dev_hit['id']})" if dev_hit else ""
            summary = (f"This looks like a known system fault{ref}. It has been escalated to the technical team, "
                       "who will apply and test the fix.")
            steps = ask + steps + ["Avoid repeating the failing action until the technical team confirms the fix."]
        elif has_answer:
            cause = next((c for c in causes if c), "")
            summary = (f"{'Tentative answer until the missing details arrive. ' if ask else ''}"
                       f"Likely cause: {cause.rstrip('.')}. Suggested fix based on {refs}.")
            steps = ask + steps
        else:
            summary = ("No documented solution in the knowledge base matches this ticket closely enough, so no fix "
                       "is guessed. It is passed to functional support for investigation.")
            steps = ask + ["Collect the affected record numbers, dates and screenshots of what is shown.",
                           "Do not change settings or data until functional support confirms the cause."]
        if llm is not None and visibility == "direct" and has_answer:
            sources = [{"id": h["id"], "text": " ".join(_public_steps(h)[1])} for h in public[:2]]
            polished, usage = llm.polish(text, sources, {"summary": summary, "steps": steps})
            if polished:
                summary, steps = polished["summary"], ask + [s for s in polished["steps"] if s not in ask]
        solution = {"summary": redact(summary, technical_solution),
                    "steps": [redact(s, technical_solution) for s in steps], "audience": "client"}

    confidence = _confidence(solvable, scope_conf, top_rel, code_match, clarity["is_clear"], unknown_code, has_answer)
    if solvable and not has_answer:
        scope_reason = "Genuine support problem, but the knowledge base has no matching answer; sent to a person."
    pred = {
        "ticket_id": str(ticket.get("ticket_id")),
        "solvable_by_ai": {"value": solvable, "confidence": round(scope_conf, 2), "reason": scope_reason},
        "clarity": clarity,
        "classification": {"module": module},
        "requires_technical_team": technical,
        "visibility": visibility,
        "solution": solution,
        "technical_solution": technical_solution,
        "citations": [{"source_type": h["source_type"], "id": h["id"], "relevance": h["relevance"],
                       "quote": (h["doc"]["description"] if h["source_type"] == "ticket" else h["doc"]["text"])[:300]}
                      for h in citations],
        "similar_ticket_ids": [h["id"] for h in hits if h["source_type"] == "ticket" and h["relevance"] >= 0.25][:3],
        "confidence": confidence,
        "telemetry": {},
        "debug": {"error_codes": codes, "unknown_error_code": unknown_code, "module_scores": module_scores,
                  "technical_cues": cues, "injection_flags": injection_flags(text),
                  "retrieval": [{"id": h["id"], "relevance": h["relevance"], "code_match": h["code_match"],
                                 "matched_on": h["matched_on"]} for h in hits[:5]]},
    }
    pred["telemetry"] = {"latency_ms": round((time.perf_counter() - started) * 1000, 2),
                         "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
                         "cost_usd": usage["cost_usd"],
                         "model": llm.model if (llm is not None and usage["input_tokens"]) else DETERMINISTIC_MODEL}
    return pred


def fallback(ticket_id: str, error: str, latency_ms: float) -> dict:
    """Used when a ticket cannot be processed: route it to a person rather than skip it."""
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": "Processing failed; routed to a person."},
        "clarity": {"is_clear": False, "missing_information": ["a readable ticket"],
                    "suggested_rewrite": "Please resend the ticket with a subject and a description."},
        "classification": {"module": "other"},
        "requires_technical_team": False, "visibility": "manual", "solution": None, "technical_solution": None,
        "citations": [], "similar_ticket_ids": [], "confidence": 0.0,
        "telemetry": {"latency_ms": round(latency_ms, 2), "input_tokens": 0, "output_tokens": 0,
                      "cost_usd": 0.0, "model": DETERMINISTIC_MODEL},
        "debug": {"error": error[:300]},
    }
