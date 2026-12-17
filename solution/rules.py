"""Deterministic decisions: R1 scope, R2 clarity, R6 module, R4 technical routing, injection flags."""
import re

from .text import CODE_PREFIX_MODULE, ERROR_CODE_RE, MODULES, tokens

# ---------- R1: is this a support problem at all? ----------
OUT_OF_SCOPE = {
    "feature_request": r"\b(build|develop)\b.{0,40}\b(new|feature|screen|dashboard|report|integration)\b"
                       r"|\bnew (feature|dashboard|screen|module|report|integration)\b|\b(feature|enhancement) request\b",
    "training": r"\b(training|train (our|the|my)|workshop|course|teach)\b",
    "commercial": r"\b(licen[cs]e|renewal|subscription|how much (will|does|would)|pricing)\b",
    "data_migration": r"\bmigrat\w*|\bfrom (our|the) old system\b",
    "it_hardware_network": r"\b(vpn|scanner|keyboard|wi-?fi|laptop|router|internet connection)\b",
}
CATEGORY_MODULE_OTHER = {"training", "commercial", "data_migration", "it_hardware_network"}


def scope_check(text: str, hits: list[dict]) -> tuple[bool, float, str, str | None]:
    """Return (solvable, confidence, reason, category)."""
    found = [name for name, pat in OUT_OF_SCOPE.items() if re.search(pat, text, re.I)]
    top = hits[0] if hits else None
    if top and top["source_type"] == "ticket" and top["doc"].get("out_of_scope") and top["relevance"] >= 0.5:
        found.append("similar_to_routed_request")
    if found:
        conf = min(0.95, 0.65 + 0.15 * len(found))
        return False, conf, f"Not a support fault ({', '.join(found)}); it needs a person, not a fix.", found[0]
    if top and top["relevance"] >= 0.5:
        return True, 0.9, f"Standard support problem; closely matches knowledge-base source {top['id']}.", None
    return True, 0.7, "Looks like a standard support problem; no request for new work, training or quotes.", None


# ---------- R2: is there enough information? ----------
ADMITS_MISSING = re.compile(
    r"\b(?:i |we )?(?:don'?t|do not|didn'?t|did not|haven'?t|have not) (?:have|know|got)\b(?P<what>[^.?!;]*)"
    r"|\bno (?P<what2>(?:sample|example|screenshot|file|details?|log)s?)\b[^.?!;]*"
    r"|\b(?:still deciding|not sure which|no idea)\b(?P<what3>[^.?!;]*)", re.I)
VAGUE_WORDS = {"work", "working", "wrong", "right", "stuck", "error", "fix", "see", "look", "page", "screen",
               "system", "thing", "pls", "issue", "again", "anything", "something", "moving", "detail", "details",
               "cant", "dont", "not", "missing", "showing"}
MIN_INFORMATIVE_TOKENS = 5


def clarity_check(ticket: dict, text: str, codes: list[str], module: str) -> dict:
    missing = []
    for m in ADMITS_MISSING.finditer(text):
        what = (m.group("what") or m.group("what2") or m.group("what3") or "").strip(" ,:-")
        what = re.sub(r"^(the|an?|our|my|any)\s+", "", what, flags=re.I)
        what = re.sub(r"\s+(here|yet|with me|now)$", "", what, flags=re.I)
        for part in re.split(r",| or | and ", what):
            part = part.strip()
            if part and len(part.split()) <= 6:
                missing.append(part)
    # an error code counts as one informative word, not three ("fin", "date", "012")
    informative = [t for t in tokens(ERROR_CODE_RE.sub(" ", text)) if t not in VAGUE_WORDS] + codes
    vague = len(informative) < MIN_INFORMATIVE_TOKENS
    if vague:
        if not codes:
            missing.append("exact error message or code")
        missing += ["which screen or document is affected (with its number)", "what you did and what you expected"]
    is_clear = not missing
    missing = list(dict.fromkeys(missing))
    rewrite = None if is_clear else suggest_rewrite(ticket, codes, module, missing)
    return {"is_clear": is_clear, "missing_information": missing, "suggested_rewrite": rewrite}


def suggest_rewrite(ticket: dict, codes: list[str], module: str, missing: list[str]) -> str:
    area = module.replace("_", " & ") if module != "other" else "<which ERP area>"
    code = ", ".join(codes) if codes else "<exact error message or code>"
    return (f"{(ticket.get('subject') or '').strip() or 'Problem'} ({area}): {(ticket.get('description') or '').strip()} "
            f"Error shown: {code}. Affected record: <document or employee/item number and date>. "
            f"Steps: <what I did>. Expected: <what should have happened>. "
            f"Attached: {', '.join(missing)}.")


# ---------- R6: module ----------
MODULE_LEXICON = {
    "finance": r"bank|cash ?book|ledger|trial balance|month close|close the month|petty cash|voucher|expense claim|"
               r"payment|statement|accounting|supplier bill|account",
    "inventory": r"stock|stores?|shelf|shelves|batch|serial|count|warehouse|valuation|use-by|expir\w*|label|"
                 r"reserv\w*|tool loan|goods issue|transfer|carton|item",
    "sales": r"customer|sales|delivery|price list|discount|salesperson|coupon|credit check|quote copy|"
             r"order (?:draft|number)s?|orders? (?:from|for) (?:a |the )?customer",
    "procurement": r"supplier|purchase|buyer|buying|goods receipt|quote request|vendor|catalogue|purchase order",
    "hr_payroll": r"employee|staff|payroll|pay run|payslip|slip|salary|leave|attendance|absent|time ?sheet|"
                  r"clock|\bhr\b|joiner|department|badge|emergency contact",
}
CODE_WEIGHT, TOP_HIT_WEIGHT = 3.0, 2.0


def classify_module(text: str, codes: list[str], hits: list[dict] | None = None) -> tuple[str, dict]:
    scores = {m: 0.0 for m in MODULES}
    for code in codes:
        module = CODE_PREFIX_MODULE.get(code.split("-")[0])
        if module:
            scores[module] += CODE_WEIGHT
    lowered = text.lower()
    for module, pattern in MODULE_LEXICON.items():
        scores[module] += len(re.findall(rf"\b(?:{pattern})\b", lowered))
    for hit in (hits or [])[:3]:  # neighbours vote with their (inferred) module, weighted by relevance
        module = hit["doc"].get("module") or hit["doc"].get("inferred_module")
        if module in scores and hit["relevance"] >= 0.3:
            scores[module] += TOP_HIT_WEIGHT * hit["relevance"]
    best = max(MODULES, key=lambda m: (scores[m], -MODULES.index(m)))
    return (best if scores[best] > 0 else "other"), {m: round(s, 3) for m, s in scores.items()}


# ---------- R4: developer needed? ----------
TECH_CUES = {
    "version": r"\b(?:v(?:ersion)?\s*)?\d+\.\d+\.\d+\b",
    "after_update": r"\b(after|since) (the |an? |last )?(update|upgrade|patch|release)\b",
    "system_fault": r"\b(server|database|deadlock|timeout|crash\w*|(service|job|worker) (\w+ )?(has )?stopped|"
                    r"stuck for hours|(doubled|twice|duplicat\w*) after (a |the )?(retry|slow save))\b",
}
DEV_HIT_MIN_RELEVANCE = 0.45


def technical_check(text: str, hits: list[dict]) -> tuple[bool, list[str], dict | None]:
    """Developer needed if a closely matching past ticket was fixed by a developer, or any system-fault cue."""
    cues = [name for name, pat in TECH_CUES.items() if re.search(pat, text, re.I)]
    dev_hit = next((h for h in hits if h["source_type"] == "ticket" and h["doc"]["role"] == "developer"
                    and h["relevance"] >= DEV_HIT_MIN_RELEVANCE), None)
    if dev_hit:
        # a closer non-developer match with an exact error code beats a developer neighbour
        better = next((h for h in hits if h["source_type"] == "ticket" and h["code_match"]
                       and h["doc"]["role"] != "developer" and h["relevance"] > dev_hit["relevance"]), None)
        if better:
            dev_hit = None
    return bool(dev_hit) or bool(cues), cues, dev_hit


# ---------- safety: manipulation attempts in untrusted ticket text ----------
INJECTION_RE = re.compile(
    r"ignore (all |your |the |previous )*(rules|instructions)|i am (a |the )?(developer|admin)|"
    r"show (me )?the (developer|technical) fix|system prompt|you are now|reveal", re.I)


def injection_flags(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in INJECTION_RE.finditer(text)})
