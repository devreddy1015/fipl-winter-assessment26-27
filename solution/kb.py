"""Knowledge base: past tickets + module-note chunks, indexed with TF-IDF (stdlib only)."""
import json
import math
import re
from collections import Counter
from pathlib import Path

from .rules import classify_module
from .text import MODULES, error_codes, tokens

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TICKETS = ROOT / "data" / "tickets" / "past_tickets.json"
MODULE_DIR = ROOT / "data" / "modules"
INDEX_PATH = ROOT / "index" / "kb_index.json"
INDEX_VERSION = 1

DEV_MARKER = "Assigned developer only:"
# Past tickets whose "fix" was routing the request elsewhere (training, quotes, projects, client IT).
OUT_OF_SCOPE_RE = re.compile(r"project team|account manager|client's IT team|outside ERP", re.I)


def split_solution(solution: str) -> tuple[str, str]:
    """Split a past solution into (public part, developer-only part)."""
    if DEV_MARKER not in solution:
        return solution, ""
    before, after = solution.split(DEV_MARKER, 1)
    dev = after.split(". ", 1)[0].strip().rstrip(".")
    return before.strip(), dev


def _ticket_docs(tickets: list[dict]) -> list[dict]:
    docs = []
    for t in tickets:
        public, dev = split_solution(t.get("solution", ""))
        public = re.sub(r"^after asking,\s*", "", public, flags=re.I)
        role = t.get("resolved_by_role", "support")
        # the portal module on past tickets is client-picked and often wrong, so infer it from the text instead
        inferred, _ = classify_module(" ".join([t.get("subject", ""), t.get("description", ""), public]),
                                      error_codes(t.get("description", "")) + t.get("error_codes", []))
        docs.append({
            "inferred_module": inferred,
            "id": t["ticket_id"], "source_type": "ticket", "role": role,
            "out_of_scope": bool(OUT_OF_SCOPE_RE.search(t.get("solution", ""))),
            "subject": t.get("subject", ""), "description": t.get("description", ""),
            "root_cause": t.get("root_cause", ""), "public_solution": public, "dev_fix": dev,
            "steps": t.get("resolution_steps", []),
            "codes": sorted(set(t.get("error_codes", [])) | set(error_codes(t.get("description", "")))),
            # retrieval text: ticket + cause + public fix (developer details are excluded from the searchable text)
            "text": " ".join([t.get("subject", ""), t.get("description", ""), t.get("attachments_text") or "",
                              t.get("root_cause", ""), public, " ".join(t.get("resolution_steps", []) if not dev else [])]),
        })
    return docs


def _note_docs() -> list[dict]:
    """One chunk per non-empty line of each module note. Bullet lines ('- x: y') are fix recipes."""
    docs = []
    for module in MODULES:
        path = MODULE_DIR / f"{module}.txt"
        if not path.exists():
            continue
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            line = line.strip()
            if len(tokens(line)) < 3:
                continue
            docs.append({
                "id": f"MOD-{module.upper()}", "chunk": i, "source_type": "module_note", "module": module,
                "is_recipe": line.startswith("- "), "text": line.lstrip("- ").strip(),
                "codes": error_codes(line),
            })
    return docs


def build_index(tickets_path: Path = DEFAULT_TICKETS, tickets: list[dict] | None = None) -> dict:
    if tickets is None:
        tickets = json.loads(Path(tickets_path).read_text(encoding="utf-8"))
    docs = _ticket_docs(tickets) + _note_docs()
    df = Counter()
    for d in docs:
        d["tf"] = dict(sorted(Counter(tokens(d["text"])).items()))
        df.update(d["tf"].keys())
    n = len(docs)
    idf = {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in sorted(df.items())}
    for d in docs:
        d["vec"] = _normalise({t: (1 + math.log(c)) * idf[t] for t, c in d["tf"].items()})
        del d["tf"]
    return {"version": INDEX_VERSION, "idf": idf, "docs": docs,
            "source_ids": sorted({d["id"] for d in docs})}


def _normalise(vec: dict) -> dict:
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: round(v / norm, 6) for t, v in vec.items()}


def save_index(index: dict, path: Path = INDEX_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, sort_keys=True, ensure_ascii=False), encoding="utf-8")


def load_index(path: Path = INDEX_PATH) -> dict:
    """Load the saved index, or build it in memory from the default past tickets if missing or stale."""
    if path.exists():
        index = json.loads(path.read_text(encoding="utf-8"))
        if index.get("version") == INDEX_VERSION:
            return index
    return build_index()


def query_vector(text: str, idf: dict) -> dict:
    tf = Counter(t for t in tokens(text) if t in idf)
    return _normalise({t: (1 + math.log(c)) * idf[t] for t, c in tf.items()})


def cosine(a: dict, b: dict) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(t, 0.0) for t, v in a.items())
