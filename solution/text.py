"""Text helpers: tokenising, light stemming, domain synonyms, error codes, sentences."""
import re

MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll")

# e.g. FIN-AP-217, SAL-112, SAL-EINV-401, HR-ATT-206 (hotfix ids like HF-9.2.6-044 do not match)
ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,4}(?:-[A-Z]{2,5})?-\d{3}\b")
CODE_PREFIX_MODULE = {"FIN": "finance", "INV": "inventory", "SAL": "sales", "PRC": "procurement", "HR": "hr_payroll"}

STOPWORDS = set("""
a an the and or but if of to in on at for from by with without as is are was were be been being it its this that
these those there here i we you he she they me us our your my their them do does did done not no can cannot could
would should will shall may might must have has had having so than then too very just also only still again
please pls plz help urgent check sort issue problem today since yesterday now one same what which who how when
why where any all some each into out up down over after before about while because get got want need needs
""".split())

# Small domain synonym map applied before and after stemming: maps variants to one canonical term.
SYNONYMS = {
    "void": "cancel", "voided": "cancel", "cancell": "cancel", "cancelled": "cancel",
    "invoice": "bill", "salary": "pay", "wage": "pay", "payslip": "slip",
    "click": "press", "product": "part", "rate": "price", "staff": "employee",
    "absent": "attend", "attendance": "attend", "timesheet": "attend", "box": "carton",
    "vendor": "supplier", "day": "date", "surplus": "extra", "purchasing": "buy", "buying": "buy", "buyer": "buy",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*")


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            word = word[: -len(suffix)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiou":
                word = word[:-1]  # cancelled -> cancell -> cancel
            break
    return word


def tokens(text: str) -> list[str]:
    out = []
    for raw in _TOKEN_RE.findall((text or "").lower().replace("'", "")):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        word = stem(SYNONYMS.get(raw, raw))
        out.append(SYNONYMS.get(word, word))
    return out


def error_codes(text: str) -> list[str]:
    return sorted(set(ERROR_CODE_RE.findall(text or "")))


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;:])\s+", (text or "").strip())
    return [p for p in parts if len(tokens(p)) >= 2]


def ticket_text(ticket: dict) -> str:
    return " ".join(filter(None, [ticket.get("subject"), ticket.get("description"), ticket.get("attachments_text")]))
