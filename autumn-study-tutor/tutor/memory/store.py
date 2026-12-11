"""Long-term memory in one SQLite file: learner facts, episodes and the learner model.

Why SQLite and not Mem0 / Graphiti / Letta here: see docs/REPORT.md, "Memory".
Short version: zero extra services, no extra LLM calls per write (CPU budget), and the
data that matters most for a tutor (mastery, due dates) is *structured*, not text to embed.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .text import fts_query, jaccard

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL,
  valid_from TEXT NOT NULL, valid_to TEXT, superseded_by INTEGER, source TEXT DEFAULT 'chat');
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(content, content='facts', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, content) VALUES (new.id, new.content); END;
CREATE TABLE IF NOT EXISTS episodes(
  id INTEGER PRIMARY KEY, user_id TEXT NOT NULL, thread_id TEXT, summary TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS mastery(
  user_id TEXT NOT NULL, topic TEXT NOT NULL, easiness REAL DEFAULT 2.5, interval_days REAL DEFAULT 0,
  reps INTEGER DEFAULT 0, due TEXT, last_score INTEGER, history TEXT DEFAULT '[]',
  PRIMARY KEY(user_id, topic));
CREATE TABLE IF NOT EXISTS quiz_log(
  id INTEGER PRIMARY KEY, user_id TEXT, topic TEXT, question TEXT, answer TEXT, score INTEGER, created TEXT);
"""


def now() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: Path | str):
        self.path = str(path)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------- semantic memory: facts about the learner (bi-temporal) ----------
    def upsert_fact(self, user_id: str, kind: str, content: str, source: str = "chat") -> int:
        """Add a fact; if a current fact of the same kind is about the same thing, supersede it.

        Old facts are never deleted, only closed (valid_to), so history stays queryable.
        """
        content = content.strip()
        with self._lock:
            current = self.db.execute(
                "SELECT id, content FROM facts WHERE user_id=? AND kind=? AND valid_to IS NULL",
                (user_id, kind)).fetchall()
            for row in current:
                if row["content"].lower() == content.lower():
                    return row["id"]  # duplicate: NOOP
            cur = self.db.execute(
                "INSERT INTO facts(user_id, kind, content, valid_from, source) VALUES (?,?,?,?,?)",
                (user_id, kind, content, iso(now()), source))
            new_id = cur.lastrowid
            for row in current:
                if jaccard(row["content"], content) >= 0.5:  # same subject, newer statement wins
                    self.db.execute("UPDATE facts SET valid_to=?, superseded_by=? WHERE id=?",
                                    (iso(now()), new_id, row["id"]))
            self.db.commit()
            return new_id

    def search_facts(self, user_id: str, query: str, k: int = 5) -> list[dict]:
        q = fts_query(query)
        rows = []
        if q:
            rows = self.db.execute(
                """SELECT f.id, f.kind, f.content, f.valid_from FROM facts_fts JOIN facts f ON f.id = facts_fts.rowid
                   WHERE facts_fts MATCH ? AND f.user_id=? AND f.valid_to IS NULL
                   ORDER BY bm25(facts_fts) LIMIT ?""", (q, user_id, k)).fetchall()
        return [dict(r) for r in rows]

    def current_facts(self, user_id: str, limit: int = 20) -> list[dict]:
        rows = self.db.execute(
            """SELECT id, kind, content, valid_from FROM facts WHERE user_id=? AND valid_to IS NULL
               ORDER BY CASE kind WHEN 'goal' THEN 0 WHEN 'preference' THEN 1 WHEN 'struggle' THEN 2 ELSE 3 END,
               valid_from DESC LIMIT ?""", (user_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def fact_history(self, user_id: str) -> list[dict]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM facts WHERE user_id=? ORDER BY id", (user_id,)).fetchall()]

    # ---------- episodic memory ----------
    def add_episode(self, user_id: str, thread_id: str, summary: str) -> None:
        with self._lock:
            self.db.execute("DELETE FROM episodes WHERE user_id=? AND thread_id=?", (user_id, thread_id))
            self.db.execute("INSERT INTO episodes(user_id, thread_id, summary, created) VALUES (?,?,?,?)",
                            (user_id, thread_id, summary, iso(now())))
            self.db.commit()

    def recent_episodes(self, user_id: str, k: int = 2, exclude_thread: str | None = None) -> list[dict]:
        rows = self.db.execute(
            "SELECT thread_id, summary, created FROM episodes WHERE user_id=? AND thread_id IS NOT ? "
            "ORDER BY created DESC LIMIT ?", (user_id, exclude_thread, k)).fetchall()
        return [dict(r) for r in rows]

    # ---------- learner model: SM-2 spaced repetition ----------
    def record_score(self, user_id: str, topic: str, score: int, question: str = "", answer: str = "") -> dict:
        """SM-2 update with quality = score (0-5)."""
        topic = (topic or "general").strip().lower()
        score = max(0, min(5, int(score)))
        with self._lock:
            row = self.db.execute("SELECT * FROM mastery WHERE user_id=? AND topic=?", (user_id, topic)).fetchone()
            ef, interval, reps = (row["easiness"], row["interval_days"], row["reps"]) if row else (2.5, 0.0, 0)
            history = json.loads(row["history"]) if row else []
            if score < 3:
                reps, interval = 0, 1.0 / 24  # see it again in about an hour
            else:
                reps += 1
                interval = 1 if reps == 1 else 6 if reps == 2 else round(interval * ef, 1)
            ef = max(1.3, ef + 0.1 - (5 - score) * (0.08 + (5 - score) * 0.02))
            due = iso(now() + timedelta(days=interval))
            history = (history + [score])[-20:]
            self.db.execute(
                """INSERT INTO mastery(user_id, topic, easiness, interval_days, reps, due, last_score, history)
                   VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(user_id, topic) DO UPDATE SET easiness=excluded.easiness,
                   interval_days=excluded.interval_days, reps=excluded.reps, due=excluded.due,
                   last_score=excluded.last_score, history=excluded.history""",
                (user_id, topic, ef, interval, reps, due, score, json.dumps(history)))
            self.db.execute("INSERT INTO quiz_log(user_id, topic, question, answer, score, created) VALUES (?,?,?,?,?,?)",
                            (user_id, topic, question, answer, score, iso(now())))
            self.db.commit()
        return {"topic": topic, "score": score, "easiness": round(ef, 2), "interval_days": interval, "due": due}

    def mastery(self, user_id: str) -> list[dict]:
        rows = self.db.execute("SELECT * FROM mastery WHERE user_id=? ORDER BY topic", (user_id,)).fetchall()
        out = []
        for r in rows:
            hist = json.loads(r["history"])
            out.append({"topic": r["topic"], "level": round(sum(hist[-3:]) / len(hist[-3:]), 1) if hist else 0,
                        "last_score": r["last_score"], "due": r["due"], "reps": r["reps"]})
        return out

    def topic_level(self, user_id: str, topic: str) -> float | None:
        for m in self.mastery(user_id):
            if m["topic"] == (topic or "").strip().lower():
                return m["level"]
        return None

    def due_reviews(self, user_id: str) -> list[dict]:
        return [m for m in self.mastery(user_id) if m["due"] and m["due"] <= iso(now())]

    def recent_questions(self, user_id: str, topic: str, k: int = 5) -> list[str]:
        rows = self.db.execute("SELECT question FROM quiz_log WHERE user_id=? AND topic=? ORDER BY id DESC LIMIT ?",
                               (user_id, (topic or "").lower(), k)).fetchall()
        return [r["question"] for r in rows]
