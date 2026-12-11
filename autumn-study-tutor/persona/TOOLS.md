# TOOLS — what Autumn can use

| Tool | What it does | Side effects |
|---|---|---|
| `search_materials(query)` | Finds sections in the learner's study materials (tree + BM25). Returns text with `[S#]` source tags. | none (read-only) |
| `recall_memory(query)` | Searches long-term facts about the learner. | none |
| `get_progress()` | Mastery per topic and reviews that are due. | none |
| `calculator(expression)` | Safe arithmetic (AST-evaluated, no `eval`). | none |

Write paths (mastery, facts) are **not** tools the LLM can call: they are done by the Grader
and Memory keeper nodes in code. A small model can't be trusted to decide when to write
memory, and a prompt-injected study file must not be able to change it.

There is no shell, no internet and no file-write tool. That is a deliberate part of the
sandbox design (see docs/REPORT.md, "Isolation").
