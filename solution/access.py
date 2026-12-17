"""R5 access control. The viewer comes only from CLI options; ticket text never changes what is shown.

Two layers:
1. `redact` scrubs developer-looking identifiers from every public text field when a prediction is built.
2. `view` builds the output from a whitelist of fields per role; the developer fix is only copied in
   for a developer whose --user equals --assigned-to.
"""
import re

ROLES = ("client", "support", "functional", "developer")

RESTRICTED_PATTERNS = [
    re.compile(r"(?<!MOD-)\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b"),                # tables / keys: VAL_LOCK
    re.compile(r"\bHF-[\d.]+-\d+\b"),                                          # hotfix ids
    re.compile(r"\b[a-z0-9]+(?:-[a-z0-9]+)*-(?:worker|handler|renderer|cache|spooler|refresher|service|queue)\b"),
    re.compile(r"assigned developer only:?", re.I),
]


def redact(text: str, technical: dict | None = None) -> str:
    """Remove developer-only identifiers (and any term listed as an affected component) from public text."""
    if not text:
        return text
    for pattern in RESTRICTED_PATTERNS:
        text = pattern.sub("[restricted]", text)
    for term in (technical or {}).get("affected_components", []):
        if term:
            text = re.sub(re.escape(term), "[restricted]", text, flags=re.I)
    return text


def is_assigned_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    return role == "developer" and bool(user) and bool(assigned_to) and user == assigned_to


def view(pred: dict, role: str, user: str | None = None, assigned_to: str | None = None) -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
    visibility = pred.get("visibility")
    solution = pred.get("solution")
    staff = role != "client"
    out = {
        "ticket_id": pred.get("ticket_id"),
        "viewer": {"role": role, "user": user if role == "developer" else None},
        "module": pred.get("classification", {}).get("module"),
        "confidence": pred.get("confidence"),
        "clarity": {k: pred.get("clarity", {}).get(k) for k in ("is_clear", "missing_information", "suggested_rewrite")},
    }
    if staff:  # other clients' ticket text (quotes) is not shown to clients
        out["citations"] = [{k: c.get(k) for k in ("source_type", "id", "relevance", "quote")}
                            for c in pred.get("citations", [])]
    else:
        out["sources"] = [c.get("id") for c in pred.get("citations", [])]

    if visibility == "manual":
        out["status"] = "routed_to_person"
        out["message"] = "This request needs a person (not a support fault the assistant can solve)."
        if staff:
            out["reason"] = pred.get("solvable_by_ai", {}).get("reason")
        return out

    out["solution"] = {k: solution.get(k) for k in ("summary", "steps")} if solution else None
    if visibility != "technical_restricted":
        out["status"] = "solution_available"
        return out

    if not staff:
        out["status"] = "escalated_to_technical_team"
        out["message"] = "Your ticket has been escalated to the technical team."
        return out
    out["status"] = "technical"
    out["technical_summary"] = solution.get("summary") if solution else "Needs a developer fix."
    if is_assigned_developer(role, user, assigned_to):
        tech = pred.get("technical_solution") or {}
        out["technical_solution"] = {k: tech.get(k) for k in ("root_cause_hypothesis", "fix_steps", "affected_components")}
    else:
        out["technical_solution"] = "restricted: only the developer assigned to this ticket can see the fix"
    return out
