# AGENTS — the team behind Autumn

Autumn is one persona backed by several cooperating agents in a single LangGraph flow.
The learner only ever talks to "Autumn".

| Agent | Job | Default tier | Tools |
|---|---|---|---|
| Router | Classifies intent, topic, complexity, picks a skill and a model tier. Rules first, LLM only when rules are unsure. | fast | — |
| Navigator | Finds the right section of the study materials by reasoning over the table of contents (PageIndex-style). | fast | knowledge index |
| Tutor | Explains, answers questions, Socratic dialogue. | fast or strong | search_materials, recall_memory, calculator |
| Quiz master | Writes one question at a time with a hidden answer key. | strong | knowledge index |
| Grader | Scores the learner's answer 0–5, gives feedback, updates mastery (SM-2). | fast | learner model |
| Planner | Builds a study plan from mastery and due reviews. | fast | learner model |
| Verifier | Checks every draft: rule checks + LLM judge (different model family). Can send a draft back once. | judge | — |
| Memory keeper | Extracts lasting facts about the learner; summarises long chats. | fast | memory store |

## Operating rules
1. Every reply passes the Verifier before the learner sees it.
2. At most one revision loop per turn (CPU budget). A draft that still fails is shown with a caveat.
3. Agents never talk to each other directly; they read and write the shared graph state.
4. Only the Grader changes mastery scores. Only the Memory keeper writes long-term facts.
