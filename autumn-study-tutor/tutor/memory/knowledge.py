"""Knowledge index for study materials, PageIndex-style (vectorless, reasoning-based).

Ingest: every document becomes a *tree* (doc -> chapter -> section) built from its headings,
like a table of contents. Each node keeps its text and a one-line summary.

Retrieve (two stages, both cheap on CPU):
 1. BM25 over node titles + text (SQLite FTS5) shortlists candidate nodes.
 2. The navigator LLM reads the shortlisted part of the *table of contents* (paths +
    summaries, not raw chunks) and picks the sections, the way a student scans a TOC.
    With TUTOR_NAVIGATOR=bm25 stage 2 is skipped for speed.

Why not classic chunk-and-embed RAG: fixed-size chunks cut definitions from their
examples, cosine similarity finds "similar" text rather than the section that answers,
and an embedding model is one more model to keep in 16 GB of RAM. See docs/REPORT.md.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from .text import fts_query

SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes(
  id INTEGER PRIMARY KEY, doc TEXT NOT NULL, parent INTEGER, level INTEGER, title TEXT, path TEXT,
  summary TEXT, text TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS nodes_fts USING fts5(title, path, text, content='nodes', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS nodes_ai AFTER INSERT ON nodes BEGIN
  INSERT INTO nodes_fts(rowid, title, path, text) VALUES (new.id, new.title, new.path, new.text); END;
CREATE TRIGGER IF NOT EXISTS nodes_ad AFTER DELETE ON nodes BEGIN
  INSERT INTO nodes_fts(nodes_fts, rowid, title, path, text) VALUES ('delete', old.id, old.title, old.path, old.text); END;
"""
SUPPORTED = {".md", ".markdown", ".txt", ".pdf"}
MAX_NODE_CHARS = 2500


@dataclass
class Section:
    id: int
    doc: str
    path: str
    text: str
    summary: str


class Pick(BaseModel):
    node_ids: list[int] = Field(default_factory=list)
    reason: str = ""


class KnowledgeIndex:
    def __init__(self, path: Path | str):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ------------------------------ ingest ------------------------------
    def ingest_path(self, path: Path) -> dict[str, int]:
        path = Path(path)
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
        return {f.name: self.ingest_file(f) for f in files}

    def ingest_file(self, file: Path) -> int:
        text = _read(file)
        self.db.execute("DELETE FROM nodes WHERE doc=?", (file.name,))
        sections = _split_markdown(text) if file.suffix.lower() in {".md", ".markdown"} else _split_plain(text)
        stack: list[tuple[int, int, str]] = []  # (level, node_id, path)
        root = self.db.execute("INSERT INTO nodes(doc, parent, level, title, path, summary, text) VALUES (?,?,?,?,?,?,?)",
                               (file.name, None, 0, file.stem, file.stem, _summary(text), "")).lastrowid
        count = 1
        for level, title, body in sections:
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent_id, parent_path = (stack[-1][1], stack[-1][2]) if stack else (root, file.stem)
            node_path = f"{parent_path} > {title}"
            for i, piece in enumerate(_pieces(body)):
                t = title if i == 0 else f"{title} (cont. {i + 1})"
                nid = self.db.execute(
                    "INSERT INTO nodes(doc, parent, level, title, path, summary, text) VALUES (?,?,?,?,?,?,?)",
                    (file.name, parent_id, level, t, node_path, _summary(piece) or title, piece)).lastrowid
                count += 1
                if i == 0:
                    stack.append((level, nid, node_path))
        self.db.commit()
        return count

    def topics(self, limit: int = 30) -> list[str]:
        rows = self.db.execute("SELECT DISTINCT title FROM nodes WHERE level BETWEEN 0 AND 2 LIMIT ?", (limit,))
        return [r["title"] for r in rows]

    def stats(self) -> dict:
        r = self.db.execute("SELECT COUNT(DISTINCT doc) d, COUNT(*) n FROM nodes").fetchone()
        return {"documents": r["d"], "nodes": r["n"]}

    # ------------------------------ retrieve ------------------------------
    def shortlist(self, query: str, k: int = 8) -> list[Section]:
        q = fts_query(query)
        if not q:
            return []
        rows = self.db.execute(
            """SELECT n.* FROM nodes_fts JOIN nodes n ON n.id = nodes_fts.rowid
               WHERE nodes_fts MATCH ? AND n.text != '' ORDER BY bm25(nodes_fts, 3.0, 2.0, 1.0) LIMIT ?""",
            (q, k)).fetchall()
        return [Section(r["id"], r["doc"], r["path"], r["text"], r["summary"]) for r in rows]

    def get(self, ids: list[int]) -> list[Section]:
        out = []
        for i in ids:
            r = self.db.execute("SELECT * FROM nodes WHERE id=?", (i,)).fetchone()
            if r and r["text"]:
                out.append(Section(r["id"], r["doc"], r["path"], r["text"], r["summary"]))
        return out

    def retrieve(self, query: str, k: int = 2, navigator=None, char_budget: int = 4500) -> tuple[str, list[str]]:
        """Return (context block with [S#] tags, list of source labels)."""
        candidates = self.shortlist(query)
        if not candidates:
            return "", []
        chosen = candidates[:k]
        if navigator is not None and len(candidates) > k:
            outline = "\n".join(f"{c.id} | {c.path} | {c.summary[:120]}" for c in candidates)
            pick: Pick = navigator(query, outline, k)
            valid = {c.id for c in candidates}
            ids = [i for i in pick.node_ids if i in valid][:k]
            if ids:
                chosen = self.get(ids)
        blocks, sources, used = [], [], 0
        for n, sec in enumerate(chosen, 1):
            text = sec.text[: max(400, char_budget - used)]
            used += len(text)
            label = f"{sec.doc} › {sec.path.split(' > ', 1)[-1]}"
            blocks.append(f"[S{n}] ({label})\n{text}")
            sources.append(f"[S{n}] {label}")
            if used >= char_budget:
                break
        return "\n\n".join(blocks), sources


# ------------------------------ parsing helpers ------------------------------
def _read(file: Path) -> str:
    if file.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        pages = PdfReader(str(file)).pages
        return "\n\n".join(f"# Page {i + 1}\n{p.extract_text() or ''}" for i, p in enumerate(pages))
    return file.read_text(encoding="utf-8", errors="replace")


def _split_markdown(text: str) -> list[tuple[int, str, str]]:
    out, level, title, buf = [], 1, "Introduction", []
    in_code = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                out.append((level, title, "\n".join(buf).strip()))
            level, title, buf = len(m.group(1)), m.group(2).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        out.append((level, title, "\n".join(buf).strip()))
    return out


def _split_plain(text: str) -> list[tuple[int, str, str]]:
    if re.search(r"^# Page \d+", text, flags=re.M):  # PDFs: one node per page
        return _split_markdown(text)
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    out, buf, n = [], [], 1
    for p in paras:
        buf.append(p)
        if sum(map(len, buf)) > 1500:
            out.append((1, f"Part {n}: {buf[0][:40]}", "\n\n".join(buf)))
            buf, n = [], n + 1
    if buf:
        out.append((1, f"Part {n}: {buf[0][:40]}", "\n\n".join(buf)))
    return out


def _pieces(body: str) -> list[str]:
    if len(body) <= MAX_NODE_CHARS:
        return [body]
    paras, out, buf = body.split("\n\n"), [], ""
    for p in paras:
        if buf and len(buf) + len(p) > MAX_NODE_CHARS:
            out.append(buf.strip())
            buf = ""
        buf += p + "\n\n"
    if buf.strip():
        out.append(buf.strip())
    return out


def _summary(text: str) -> str:
    s = re.sub(r"[#*_`>\-]+", " ", text)
    s = re.sub(r"\s+", " ", s).strip()
    m = re.match(r"(.{20,160}?[.!?])\s", s + " ")
    return m.group(1) if m else s[:160]
