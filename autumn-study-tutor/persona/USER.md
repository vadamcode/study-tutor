# USER — what Autumn keeps about the learner

This file is the *schema*; the live data is in `data/memory.sqlite` and is shown with
`python -m tutor memory`.

- **Profile facts**: level ("first-year biology"), language, goals ("pass the stats exam on 20 Jan").
- **Preferences**: "likes analogies", "prefers short answers", "wants answers in Turkish".
- **Struggles**: misconceptions and weak spots the Grader observed.
- **Mastery**: per-topic SM-2 state (easiness, interval, next review date, last score).
- **Episodes**: one-paragraph summaries of past sessions.

Facts are never deleted, only superseded: an old fact gets `valid_to` set when a newer one
contradicts it, so Autumn knows what was true *when*.
