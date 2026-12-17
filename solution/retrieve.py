"""Hybrid retrieval: TF-IDF cosine on the whole ticket and on each sentence, plus exact error-code match."""
from .kb import cosine, query_vector
from .text import sentences

SENTENCE_WEIGHT = 0.85   # a single-sentence match counts a bit less than a whole-ticket match
CODE_BONUS = 0.45        # the same error code is strong evidence for the same problem


def search(text: str, codes: list[str], index: dict, top_k: int = 8) -> list[dict]:
    """Return hits sorted by relevance (0..1). Module notes keep only their best chunk."""
    idf = index["idf"]
    queries = [(query_vector(text, idf), 1.0, "ticket")]
    sents = sentences(text)
    if len(sents) > 1:  # multi-intent tickets: let each sentence find its own source
        queries += [(query_vector(s, idf), SENTENCE_WEIGHT, s) for s in sents]

    best: dict[str, dict] = {}
    for doc in index["docs"]:
        score, via = 0.0, ""
        for qvec, weight, label in queries:
            s = cosine(qvec, doc["vec"]) * weight
            if s > score:
                score, via = s, label
        code_hit = sorted(set(codes) & set(doc.get("codes", [])))
        if code_hit:
            score += CODE_BONUS
        hit = {"id": doc["id"], "source_type": doc["source_type"], "relevance": round(min(score, 1.0), 4),
               "code_match": code_hit, "matched_on": via[:120], "doc": doc}
        if doc["id"] not in best or hit["relevance"] > best[doc["id"]]["relevance"]:
            best[doc["id"]] = hit
    hits = sorted(best.values(), key=lambda h: (-h["relevance"], h["id"]))
    return hits[:top_k]
