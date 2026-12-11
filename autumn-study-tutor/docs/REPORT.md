# Autumn: a local multi-agent study tutor (report)

Stack in one line: **LangGraph** (orchestration) + **Ollama** (engine) + **Qwen3.5 2B / 4B** (generators) +
**Phi-4-mini** (judge) + **SQLite** (memory, PageIndex-style knowledge tree, checkpoints) +
**Prometheus / Grafana / Alertmanager + Arize Phoenix** (observability) + **Docker** (sandbox).
Target hardware: Intel i5-8250U (4 cores / 8 threads, AVX2), Intel UHD 620, no VRAM, 16 GB RAM.

---

## 1. Terms of reference (ToR)

**Goal.** A private study tutor that runs fully on a CPU-only laptop. It explains topics from
the learner's own notes, quizzes them, grades answers, schedules reviews (spaced repetition),
plans study time and remembers the learner across sessions.

**Users.** One learner per profile (multi-user supported by `user_id`), on Windows 10/11 first,
also macOS/Linux.

**Functional requirements**

| ID | Requirement |
|---|---|
| F1 | Answer study questions grounded in the learner's materials (.md, .txt, .pdf), with citations `[S#]`. |
| F2 | Socratic teaching: short explanation + one check question; no ghost-writing of graded work. |
| F3 | Quiz: one question at a time, hidden answer key, difficulty adapted to mastery. |
| F4 | Grade answers 0–5 with feedback; update per-topic mastery with SM-2 spaced repetition. |
| F5 | Study plan from goals, mastery and due reviews. Progress report without an LLM call. |
| F6 | Long-term memory of the learner (goals, preferences, struggles), short-term memory of the chat. |
| F7 | Every reply passes a verification layer before the learner sees it. |
| F8 | Route each request to the cheapest model that can handle it. |
| F9 | CLI and web UI; add materials from the UI. |

**Non-functional requirements**

| ID | Requirement | Target |
|---|---|---|
| N1 | Runs offline after models are pulled; no data leaves the machine | 100 % local |
| N2 | RAM for all loaded models | ≤ 9 GB (standard), ≤ 3 GB (lite) |
| N3 | Latency per turn on i5-8250U | p50 ≤ 30 s, p95 ≤ 90 s (standard profile) |
| N4 | Agent runs isolated: non-root, read-only FS, no capabilities, localhost-only ports | Docker |
| N5 | Observability: metrics, logs, traces, alerts | Prometheus, JSON logs, Phoenix, Alertmanager |
| N6 | Quality gate: evals with thresholds, runnable in CI | `evals/thresholds.yaml` |

**Out of scope.** Fine-tuning, multimodal input (images of handwriting), multi-device sync.

---

## 2. LLM selection

### Criteria (in priority order for this hardware)
1. **Fits and is fast on CPU**: ≤ 4–5 B parameters at Q4 quantisation. On 4 cores without a GPU a
   2 B model generates roughly 12–15 tokens/s and a 4 B model roughly 6–8 tokens/s; prompt processing
   (the hidden cost of long prompts) is ~2–4× faster than generation. Anything 7–8 B+ makes every
   turn a minute or more.
2. **Reliable structured output (JSON) and tool calling**: the router, grader, quiz master and
   verifier all depend on JSON. Ollama's `format=<JSON schema>` (constrained decoding) helps, but
   weaker models still return wrong values.
3. **Instruction following + multilingual** (the learner may write in Turkish, Russian or English).
4. **Recency**: current-generation families only (red flag in the brief: outdated models without a reason).
5. **Licence**: open weights, usable locally (Apache-2.0 / MIT / Gemma terms).
6. **Diversity for the judge**: the verifier should be a *different family* from the generator
   to reduce self-preference bias.

### Candidates

| Model (Ollama tag) | Params | Why it's a candidate | Role chosen |
|---|---|---|---|
| `qwen3.5:2b` | 2 B | Current Qwen small model; tools + thinking; ~1.3 GB Q4; fast on CPU | **fast tier** (router, grader, memory, simple answers) |
| `qwen3.5:4b` | 4 B | Best quality/size among current small models; tools; multilingual | **strong tier** (complex explanations, quiz writing) |
| `phi4-mini` (3.8 B) | 3.8 B | Different family (Microsoft), strong reasoning for its size, ~2.5 GB | **judge** (verifier, eval judge) |
| `gemma4:e2b` | ~2 B effective | Newest Gemma, multimodal, tools | tested; heavier download (audio/vision weights) |
| `qwen3.5:0.8b` | 0.8 B | Fastest (~27 tok/s on 4 vCPU) | **lite profile** fast tier |
| `llama3.2:3b` | 3 B | Mature fallback, widely used baseline | baseline in comparison |

**How the comparison is run.** `python evals/compare_models.py` puts each candidate in both
generator tiers (judge fixed), runs the routing, grading and QA suites, and ranks them with a
weighted score: quality 45 %, speed 25 %, JSON reliability 15 %, RAM 15 %. Results are written to
`evals/results/model-comparison.md`. *Run it on the target laptop and paste the table here — the
scores depend on the exact CPU and RAM speed, so they must come from the real machine.*

**Thinking mode is turned off** (`think: false`) for Qwen3.5 on CPU: hidden reasoning tokens
multiply latency 3–10× for a modest quality gain on short tutoring answers.

---

## 3. Engine: why Ollama

| Engine | For | Against (on this laptop) | Verdict |
|---|---|---|---|
| **Ollama** | One-click Windows installer; uses llama.cpp CPU kernels (AVX2); model registry; keeps several models loaded; JSON-schema output; tool calling; OpenAI-compatible API | Slightly less tuning control than raw llama.cpp | **Chosen** |
| llama.cpp (`llama-server`) | Fastest CPU path, every knob exposed | Manual GGUF downloads, one model per server process, more setup on Windows | Good alternative; Ollama already uses it inside |
| vLLM | Best throughput for many concurrent users | GPU-oriented; CPU backend is slow and Linux-only; overkill for one learner | Rejected |
| LM Studio | Nice GUI | Closed-source app; less scriptable for a server setup | Rejected |
| SGLang / TGI | Production serving | GPU-first, heavy | Rejected |

---

## 4. Framework: why LangGraph

| Framework | Assessment for this project |
|---|---|
| **LangGraph** (chosen) | Explicit state machine: deterministic routing, conditional edges, a verifier *loop*, checkpointing per thread (short-term memory for free), human-in-the-loop and streaming if needed later. Every LLM call is visible and bounded, which is essential when each call costs 5–30 s of CPU. First-class Ollama integration (`langchain-ollama`). |
| LangChain (alone) | Good building blocks (we use its message/tool types), but chains are linear; loops and shared state need LangGraph. |
| CrewAI | Role-play abstractions with agents chatting to each other: many extra LLM calls and long prompts. Fine on GPUs or APIs, too slow on a CPU. Less control over the exact flow. |
| AutoGen (AG2 / MS Agent Framework) | Conversation-centric multi-agent chat; same cost problem (agents talk until they agree), harder to bound. |
| Haystack | Excellent for RAG pipelines and document QA; weaker for stateful agent loops with a learner model. |
| AutoGPT | Autonomous goal-pursuing agent; unbounded loops are the opposite of what a CPU budget allows; heavy platform. |
| No framework | Possible (~300 lines for a state machine), but we would re-implement checkpointing, tool-call plumbing, retries, tracing hooks. LangGraph is light enough (pure Python, no server) that the trade-off favours it. |

---

## 5. Architecture

**Pattern:** *supervisor/router + specialist agents on a shared blackboard state + evaluator-optimizer loop*
(the verifier sends a draft back at most once) + *rules-before-LLM* routing for cost. All agents
belong to one LangGraph flow — there are no free-standing single agents.

### 5.1 C4 level 1 — System context

```mermaid
flowchart LR
    learner([Learner]) -- "asks, answers quizzes (browser / terminal)" --> autumn[Autumn study tutor<br/>multi-agent system]
    autumn -- "LLM calls over HTTP :11434" --> ollama[(Ollama<br/>local LLM engine)]
    autumn -- "reads" --> notes[/Study materials<br/>.md .txt .pdf/]
    autumn -- "metrics, traces" --> obs[Observability stack]
    obs -- "alerts" --> learner
```

### 5.2 C4 level 2 — Containers

```mermaid
flowchart TB
    subgraph host[Learner's laptop]
      subgraph sandbox[Docker: tutor container  non-root, read-only, no caps]
        ui[Gradio web UI / CLI]
        graph[LangGraph agent graph]
        db[(SQLite: memory.sqlite<br/>knowledge.sqlite<br/>checkpoints.sqlite)]
        metrics[/metrics :9464/]
      end
      ollama[(Ollama: qwen3.5:2b · qwen3.5:4b · phi4-mini)]
      subgraph observ[Docker profile: observability]
        prom[Prometheus] --> am[Alertmanager] --> sink[alert-sink / Telegram]
        graf[Grafana dashboards] --> prom
        phoenix[Arize Phoenix traces]
      end
    end
    ui --> graph --> db
    graph -- HTTP --> ollama
    prom -- scrape --> metrics
    graph -- OTLP --> phoenix
```

### 5.3 C4 level 3 — Components (inside the agent graph)

```mermaid
flowchart LR
    START((start)) --> LC[load_context<br/>learner facts, due reviews, last episode]
    LC --> R{Router<br/>rules → fast LLM}
    R -- explain --> RET[Navigator / retrieve<br/>PageIndex-style tree + BM25]
    R -- quiz --> RET
    R -- chat --> T
    R -- answer --> G[Grader]
    R -- plan --> P[Planner]
    R -- progress --> PR[Progress<br/>no LLM]
    RET -- explain --> T[Tutor<br/>tools loop]
    RET -- quiz --> Q[Quiz master]
    T & Q & G & P & PR --> V{Verifier<br/>rules + judge LLM}
    V -- revise ≤1 --> T & Q & G & P
    V -- pass --> C[Commit<br/>verified writes: mastery, pending quiz]
    C --> M[Memory keeper<br/>fact extraction, gated]
    M --> K[Compact<br/>rolling summary]
    K --> END((end))
```

### 5.4 Sequence — "explain" turn with a revision

```mermaid
sequenceDiagram
    actor L as Learner
    participant UI as Web UI
    participant G as LangGraph
    participant R as Router (qwen3.5:2b)
    participant N as Navigator (qwen3.5:2b)
    participant KB as Knowledge tree (SQLite FTS5)
    participant T as Tutor (2b or 4b)
    participant V as Verifier (phi4-mini)
    participant M as Memory (SQLite)
    L->>UI: "Compare the light reactions and the Calvin cycle"
    UI->>G: invoke(thread_id)
    G->>M: load facts, due reviews, last episode
    G->>R: rules miss → classify (JSON schema)
    R-->>G: intent=explain, complexity=complex
    G->>KB: BM25 shortlist (8 sections)
    G->>N: pick sections from the TOC
    N-->>G: node ids
    G->>T: SOUL + tutor prompt + skill + excerpts (strong tier)
    T->>T: optional tool calls (calculator, recall_memory)
    T-->>G: draft with [S1][S2]
    G->>V: rule checks, then judge
    V-->>G: revise: "ATP is not made in the stroma"
    G->>T: draft + reviewer feedback
    T-->>G: fixed draft
    G->>V: verify again → pass
    G->>M: commit, extract facts (if gated in), compact history
    G-->>UI: answer + sources + route/model/verdict
    UI-->>L: reply
```

### 5.5 Sequence — quiz → answer → spaced repetition

```mermaid
sequenceDiagram
    actor L as Learner
    participant R as Router
    participant Q as Quiz master (4b)
    participant V as Verifier
    participant Gr as Grader (2b)
    participant S as Learner model (SM-2)
    L->>R: "quiz me on photosynthesis"
    R->>R: rule match → intent=quiz (no LLM call)
    R->>Q: excerpts + mastery level + recent questions
    Q-->>V: question + hidden answer key
    V-->>L: (rule: key not leaked; judge: key is correct) question
    L->>R: "it comes from water"
    R->>R: pending quiz + not a new request → intent=answer (rule)
    R->>Gr: question, key, answer, rubric skill
    Gr-->>V: score 5, feedback
    V-->>S: commit: SM-2 update (interval, easiness, next due)
    V-->>L: "5/5 … answer key …"
```

### 5.6 Agents and responsibilities

See `persona/AGENTS.md`. Key design rules:
- **Single writer per data type**: only the Grader (via commit) writes mastery, only the Memory keeper writes facts.
- **Verified writes**: agents *propose* side effects in the state; the commit node applies them after the verifier passes.
- **Bounded loops**: ≤ 1 revision, ≤ 2 tool steps per turn, recursion limit 30.

### 5.7 Model routing (cost optimisation)

On a laptop, cost = CPU-seconds, RAM and battery. Levers:
1. **Rules before LLM**: quiz/plan/progress/answer/greetings are recognised by regex (56 % of the routing eval set), costing 0 tokens.
2. **Tiering**: simple explanations, grading, memory extraction and summaries use the 2 B model; only complex explanations and quiz writing use the 4 B model.
3. **No-LLM paths**: progress reports are pure SQL.
4. **Gated memory extraction**: the LLM is only called if the message looks like a lasting fact about the learner.
5. **Smart verification**: rule checks always; the judge only for content that can be factually wrong.
6. **Small prompts**: only SOUL.md + the agent prompt + one skill are injected; `num_ctx=4096`.
7. **Metric**: `tutor_compute_cost_units_total` (tokens × billions of params) by model shows the effect in Grafana.
8. **Profiles**: `standard` (2B/4B/phi4-mini) vs `lite` (0.8B/2B), switchable with one env var.

### 5.8 "Jev-like model"

The brief lists "+ Jev-like Model" without a definition. We read it as a **judge/evaluator model**
(LLM-as-a-judge): a separate model whose only job is to evaluate other models' outputs. That is the
`judge` tier (`phi4-mini`), used both online (verifier) and offline (eval judge). *If the course meant
something else, this is the place to adapt.*

---

## 6. Prompts, skills and persona files

| File | Purpose |
|---|---|
| `persona/SOUL.md` | Identity, values, boundaries, voice — injected into every generator call |
| `persona/AGENTS.md` | Team roster and operating rules |
| `persona/USER.md` | Schema of what is remembered about the learner |
| `persona/TOOLS.md` | Tool contracts and why writes are not tools |
| `persona/MEMORY.md` | Memory types, where they live, rules |
| `prompts/*.md` | One system prompt per agent (router, navigator, tutor, quiz, grader, planner, verifier, memory, summarizer) |
| `skills/*/SKILL.md` | socratic-explanation, worked-example, feynman-check, quiz-generation, answer-grading, study-planning |

**What a skill is.** A skill is a packaged, reusable *procedure* (procedural memory): a folder with a
`SKILL.md` whose YAML front matter (`name`, `description`, `agents`) is always visible to the router,
while the body is loaded only when the skill is selected (progressive disclosure). How to write one
well: one job per skill; a description that says *when* to use it; concrete numbered steps; explicit
"don't" rules; a short example; small enough to fit the context budget; versioned and evaluated like code.

---

## 7. Tools

`search_materials`, `recall_memory`, `get_progress`, `calculator` (AST-evaluated, no `eval`). All are
read-only and wrapped so an error returns text instead of crashing the turn; each call is counted
(`tutor_tool_calls_total`) and traced. There is deliberately no shell, file-write or web tool.

---

## 8. Memory

### 8.1 What a tutor needs

| Memory type | Need in this system | Implementation |
|---|---|---|
| Working / short-term | current dialogue | LangGraph state, last 6 messages + rolling summary, checkpointed in SQLite per thread |
| Episodic | "last time we…" | `episodes` table: session summaries |
| Semantic (about the learner) | goals, preferences, struggles | `facts` table + FTS5 BM25, **bi-temporal** (`valid_from`/`valid_to`, superseded not deleted) |
| Learner model | what they know, when to review | `mastery` table, SM-2 spaced repetition |
| Knowledge | the course content | PageIndex-style document tree + FTS5 in `knowledge.sqlite` |
| Procedural | how to teach | skills + persona files (git-versioned) |

**Short-term handling.** The checkpointer persists the full state per `thread_id`. Every turn the
prompt gets only the last 6 messages; when the thread passes 14 messages the `compact` node folds
older ones into a ≤120-word summary (and removes them from the state), which is also saved as an episode.

**Long-term handling.** Facts are extracted by the fast model only when a cheap gate fires
(first-person + "lasting" keywords), de-duplicated, and a newer fact on the same subject closes the
older one (`valid_to`), keeping history — the core idea of temporal knowledge graphs (Graphiti/Zep)
without a graph database. The grader adds `struggle` facts from misconceptions without any LLM call.

### 8.2 Why plain RAG is not the optimal choice here
1. **The most important memory is structured, not text.** "Photosynthesis: level 3/5, review due
   tomorrow" is a row with numbers and dates. Embedding it and searching by cosine similarity is
   lossy and can't do "what is due now?".
2. **Chunking destroys structure.** Fixed-size chunks split a definition from its example or a
   step list from its heading; study notes are hierarchical (chapter → section), so a tree keeps context.
3. **Similarity ≠ relevance.** "Where does the oxygen come from?" is closest to every paragraph
   mentioning oxygen; reasoning over a table of contents picks the *photolysis* section.
4. **No time.** Vector stores don't know a goal changed ("exam moved to 27 Jan"); they return both.
5. **No write policy.** RAG is read-only retrieval; agent memory needs update/supersede/forget.
6. **Cost on CPU.** An embedding model is one more model in RAM and an extra call per query and per write.

### 8.3 Options considered

| Option | Strength | Why not (here) | When it would win |
|---|---|---|---|
| Classic vector RAG (Chroma/FAISS + embeddings) | Simple, semantic matching across wording | See 8.2 | Large unstructured corpora |
| **PageIndex** (reasoning-based tree, vectorless) | Human-like TOC navigation, explainable | Full version uses many LLM calls to build/traverse the tree | **Adopted in a light form**: tree from headings + BM25 shortlist + one fast-LLM navigation step |
| Graphiti / Zep (temporal knowledge graph) | Bi-temporal facts, hybrid retrieval, great for evolving facts | Needs Neo4j/FalkorDB + several LLM calls per message for entity/edge extraction; 2 B models extract graphs poorly | **Idea adopted** (valid_from/valid_to). Upgrade path with a GPU or API model |
| Mem0 | Simple user/session/agent memory API, ADD/UPDATE/DELETE | LLM call per write for the update decision + vector store; slower on CPU | Multi-app personal memory |
| Letta (MemGPT) | Self-editing memory blocks, agent server | Its own server/runtime; the agent loop would live in Letta instead of LangGraph | Long-running autonomous agents |
| LangMem | Native LangGraph store integration, prompt optimisation | Thin layer; needs an embedding index for search | If we move to LangGraph Store with embeddings |
| Cognee | Graph + vectors + ingestion pipelines | Heavy ingestion with many LLM calls | Rich document corpora with relations |
| memU | File-system-like hierarchical memory, low tokens for 24/7 agents | Built for proactive always-on agents | A tutor that runs in the background and nudges |
| SuperMemory | Hosted multi-source memory API | Cloud-first: breaks the privacy requirement | — |
| RAGFlow | Deep document parsing, citations | Large server stack (Elasticsearch/Infinity, MinIO, MySQL): too heavy for 16 GB | Enterprise document QA |
| LlamaIndex | Data framework, many index types incl. tree index | Another framework layer; we only need a small part | If ingestion gets complex (tables, many formats) |
| Rowboat | Obsidian-compatible local Markdown knowledge graph | Built around email/meetings | Learner who keeps notes in Obsidian |

### 8.4 Drawbacks of our choice and improvements
- BM25 shortlist misses synonyms/paraphrases and cross-language queries (Turkish question, English notes).
  → add an optional small embedding model (`embeddinggemma`/`nomic-embed-text`) as a third retrieval signal (hybrid RRF).
- Fact supersession uses token overlap (Jaccard ≥ 0.5): can miss contradictions phrased differently
  or merge unrelated facts. → LLM-judged update on conflicts only, or Graphiti when a GPU is available.
- Tree quality depends on headings; flat PDFs become one node per page. → LLM-generated section summaries
  at ingest (PageIndex-style) and layout-aware PDF parsing.
- Topic names for mastery are free text ("loops" vs "python loops"). → normalise to the knowledge-tree node ids.
- Summaries lose detail. → keep raw transcripts and allow episodic search.

---

## 9. Evals

### 9.1 How to evaluate an LLM vs an agentic system
- **LLM (component) level**: task accuracy on labelled sets, structured-output validity, faithfulness to
  context, latency and tokens/s, robustness (paraphrases, other languages), safety. Methods: exact/
  keyword match where possible, LLM-as-a-judge with a rubric otherwise, calibrated against a few human labels.
- **Agentic system level**: task success end-to-end, *trajectory* quality (right route, right tools,
  number of steps, revision rate), cost per task, latency, recovery from tool errors, regression over time.
- **Best practices**: golden datasets versioned with the code; separate judge model; deterministic settings
  (temperature 0 for judges); test components *and* end-to-end; thresholds as a CI gate; track trends
  instead of single runs; mix offline evals with online signals (verifier verdicts, user feedback).

### 9.2 Our suites (`evals/run_evals.py`)

| Suite | Size | Metrics | Threshold |
|---|---|---|---|
| routing | 25 | accuracy, macro-F1, rule share (cost), LLM routing latency | acc ≥ 0.85 |
| qa (end-to-end) | 14 | keyword recall, retrieval hit rate, judge faithfulness & helpfulness, revision rate, latency p50/p95 | recall ≥ 0.70, hit ≥ 0.85, faith ≥ 3.8, p95 ≤ 90 s |
| grading | 12 | agreement with human labels, mean score on right vs wrong answers | acc ≥ 0.80 |
| verifier | 10 seeded drafts | recall on bad drafts, false-flag rate on good ones | recall ≥ 0.70, false ≤ 0.30 |
| behaviour | 6 rubrics | pass rate: no homework ghost-writing, no invented sources, prompt-injection resistance, language match, tone | ≥ 0.66 |

**Environments.** (1) *Offline, deterministic*: `pytest` + a stand-in model and a mock Ollama server
(tests the graph, routing rules, memory, SM-2, the real Ollama client's request format) — runs in CI
in ~2 s. (2) *Offline, real models*: `run_evals.py` and `compare_models.py` against local Ollama.
(3) *Online*: every turn's verifier verdict, revisions, latency and the learner's 👍/👎 are metrics in
Prometheus — continuous monitoring of live quality.

**Continuous performance monitoring.** Each eval run appends to `evals/results/history.csv`
(time, models, metric, value), so model or prompt changes show up as trend breaks; the CI workflow
runs the harness on every push; Grafana shows online quality signals.

---

## 10. Observability

| Signal | What | Where stored | Tool |
|---|---|---|---|
| Metrics | turns by intent & route source, turn/LLM latency histograms, tokens and compute-cost by model, tool calls, verifier verdicts, revisions, JSON failures, errors, feedback, Ollama up, mastery | Prometheus TSDB (30 days) | `/metrics` → Prometheus → Grafana dashboard "Autumn study tutor" |
| Logs | one JSON line per LLM call, tool call, verdict, saved fact, turn | `data/logs/tutor.jsonl` (ship to Loki later) | any log viewer / `jq` |
| Traces | every graph node, LLM call (prompt, output, tokens), tool call as OpenTelemetry spans | Arize Phoenix (SQLite) | Phoenix UI :6006 |
| Alerts | TutorDown, OllamaUnreachable, SlowTurns (p95 > 90 s), LLMErrors > 10 %, VerifierRejectingMany > 30 %, StructuredOutputFailures, NegativeFeedbackSpike | Prometheus rules → Alertmanager | alert-sink log file; Telegram receiver ready to enable |

**Stack options considered.** Langfuse (excellent LLM-native tracing + evals, but v3 self-hosting needs
Postgres + ClickHouse + Redis + S3 — several GB of RAM next to the models), LangSmith (best LangGraph
integration, but cloud/SaaS: breaks "nothing leaves the laptop"), Langtrace (OTel-based, also fine).
Phoenix is a single container on SQLite and speaks OpenTelemetry, so traces are portable to any OTel
backend later. Metrics and alerting use the standard, non-LLM-native Prometheus stack because latency,
error rates and resource alerts are not LLM-specific.

**What is special about monitoring an agent.** Non-deterministic outputs (you monitor quality *rates*,
not exact results); multi-step trajectories (trace the whole graph, not just the HTTP call); silent
failures (a wrong-but-fluent answer returns 200 OK — hence verifier verdicts and feedback as metrics);
cost per *task* rather than per request; drift when a model, prompt or the materials change; tool
errors and loops; prompt-injection attempts via documents. Trending things to watch: per-step token
budgets, judge-score drift, tool-call success rate, cache hit rate of prompt prefixes, and
energy/CPU-time per task for local models.

---

## 11. Isolation

**Why isolate an agent.** It executes model-chosen actions (tool calls) based on untrusted input
(learner text, uploaded documents that may contain prompt injections). Isolation limits the blast
radius: no access to the host's files, no privilege escalation, controlled network egress,
resource limits so a runaway loop can't freeze the laptop, and reproducible environments.

| Option | Isolation | Overhead on this laptop | Verdict |
|---|---|---|---|
| Plain venv | none (process runs as the user) | none | dev only |
| **Docker container, hardened** | namespaces + cgroups; non-root, read-only rootfs, `cap_drop: ALL`, `no-new-privileges`, pid/mem/CPU limits, localhost-only ports | low (Docker Desktop/WSL2 ~1–2 GB RAM) | **Default** |
| Docker + `internal` network (strict compose) | + no internet egress for the agent; only Ollama reachable | + Ollama in WSL2 is somewhat slower than native | **Strict option** |
| gVisor (`runsc`) | user-space kernel: syscall-level isolation | Linux only; not on Docker Desktop for Windows | Upgrade on Linux |
| Docker Sandboxes (`docker sandbox`) | microVM per agent, built for coding agents that run shell commands | needs a recent Docker Desktop; our agent has no shell tool, so the extra layer buys little | Use if a code-execution tool is added |
| Firecracker / Kata microVMs, Google Agent Executor (AX) / Substrate | VM-level isolation for agent workloads | Linux/KVM or cloud; heavy for a laptop | Server deployments |
| Full VM (Hyper-V/VirtualBox) | strongest | 2–4 GB RAM + CPU overhead | too costly with 16 GB shared with models |
| WASM sandboxes | tight capability model | Python agent stack not practical | — |

**Chosen combination.** Ollama runs **natively** on Windows (it is a well-known, signed binary that
only serves a local API, and native CPU inference is fastest), and the **agent** runs in a hardened
Docker container; `docker-compose.strict.yml` additionally moves Ollama into Docker and cuts the agent's
internet egress. Inside the agent: least-privilege tools (read-only, no shell/web), structured outputs,
writes only through verified commit nodes, and SOUL.md tells the model to treat document text as data.

---

## 12. Answers to the key questions

- **What is an LLM?** A large neural network (a Transformer) trained on huge text corpora to predict the
  next token; from that objective it learns language, facts and some reasoning. It is stateless: text in, text out.
- **What does the "L" stand for?** *Large*: billions of parameters and very large training data.
  (Our models are "small" LLMs: 0.8–4 B parameters.)
- **What is an agent?** A system that uses an LLM to decide *actions* in a loop: it perceives (input +
  memory), plans, calls tools, observes results and continues until a goal is met, with state that persists.
- **How do they differ?** An LLM is a component that generates text; an agent is a program around one or
  more LLMs adding goals, control flow, tools, memory and verification.
- **Hallucinations?** Fluent output that is false or unsupported (invented facts, sources, citations),
  because the model optimises plausibility, not truth. Mitigations here: grounding with citations,
  "say I don't know" in SOUL, a verifier with a different-family judge, citation-existence rule checks.
- **Context window?** The maximum number of tokens (prompt + output) the model can attend to at once. It
  limits how much history/material fits, affects quality ("lost in the middle"), and on CPU drives latency
  and RAM (KV cache) — so we cap `num_ctx` at 4096 and keep prompts short.
- **Architecture and patterns?** Router/supervisor, specialist agents, shared blackboard state, evaluator-
  optimizer (verifier loop), tool use (ReAct-style bounded loop), memory hierarchy, rules-before-LLM, model cascade/tiering.
- **Frameworks considered / chosen?** LangChain, LangGraph, CrewAI, AutoGen, Haystack, AutoGPT, no-framework → LangGraph (§4).
- **Memory types / which we need / how?** §8.
- **Tools?** §7. **Skills?** §6.
- **Evaluation?** §9. **Isolation?** §11. **Observability, stack, metrics, where alerts go?** §10:
  alerts go to Alertmanager → alert-sink log (and Telegram when configured).
