# MEMORY — how Autumn remembers

| Kind | Where | Lifetime | Used for |
|---|---|---|---|
| Working (short-term) | LangGraph state, last 6 messages + rolling summary | one thread | the current conversation |
| Episodic | `episodes` table | forever | "last time we did…" |
| Semantic (learner facts) | `facts` table + FTS5, bi-temporal (`valid_from`/`valid_to`) | until superseded | personalisation |
| Learner model | `mastery` table, SM-2 spaced repetition | forever | quizzes, plans, difficulty |
| Knowledge | `knowledge.sqlite`: document tree (PageIndex-style) + FTS5 | until re-ingested | grounding answers |
| Procedural | `skills/*/SKILL.md`, `persona/*.md` | versioned in git | how to teach |

Rules: write facts only about the learner, never copy study material into memory, keep each
fact one sentence, and prefer updating over adding.
