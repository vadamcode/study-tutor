"""Tiny text helpers shared by the memory modules (no heavy NLP dependencies)."""
from __future__ import annotations

import re

STOP = set("""a an the and or but if of to in on at for with by from is are was were be been am do does did
how what why when where which who whom this that these those it its i me my you your we our they their he she
can could should would will shall may might must about into than then there here please explain tell show
give me some any not no yes ok okay so just also very more most much many""".split())


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[\w']+", text.lower()) if len(w) > 1 and w not in STOP]


def fts_query(text: str, max_terms: int = 12) -> str:
    """Turn free text into a safe FTS5 OR-query with prefix matching."""
    terms = list(dict.fromkeys(tokens(text)))[:max_terms]
    return " OR ".join(f'"{t}"*' for t in terms if '"' not in t)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tokens(a)), set(tokens(b))
    return len(sa & sb) / len(sa | sb) if sa and sb else 0.0
