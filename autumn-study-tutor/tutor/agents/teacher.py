"""Tutor agent: explanations and Socratic dialogue, with a bounded tool loop."""
from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from .. import llm, skills
from .. import observability as obs
from ..persona import prompt, system_prompt
from ..state import Runtime, TutorState
from ..tools import make_tools


def history(state: TutorState, window: int) -> list:
    """Short-term memory: rolling summary + the last `window` messages."""
    msgs = [m for m in state.get("messages", []) if isinstance(m, (HumanMessage, AIMessage))]
    out = []
    if state.get("summary"):
        out.append(SystemMessage(f"Summary of the earlier conversation: {state['summary']}"))
    return out + msgs[-window:]


def extras(state: TutorState) -> str:
    parts = [state.get("learner_context", "")]
    if state.get("context"):
        parts.append("## Study material excerpts\n" + state["context"])
    elif state.get("intent") == "explain":
        parts.append("## Study material excerpts\n(none found for this question)")
    if state.get("feedback"):
        parts.append("## Reviewer feedback on your previous draft (fix these)\n" + state["feedback"]
                     + "\nPrevious draft:\n" + state.get("draft", "")[:1500])
    return "\n\n".join(p for p in parts if p)


def make_tutor(rt: Runtime):
    def tutor(state: TutorState) -> dict:
        chat = state.get("intent") == "chat"
        tier = rt.settings.tier_for("tutor_complex" if state.get("complexity") == "complex" else "tutor_simple")
        skill = None if chat else skills.body_for(state.get("skill"), "tutor")
        sys = system_prompt(prompt("tutor"), skill, extras(state))
        msgs = [SystemMessage(sys)] + history(state, rt.settings.history_window)
        model_llm, model = llm.get_llm("tutor", tier)
        if chat:
            out = llm.invoke(model_llm, msgs, "tutor", model)
            return {"draft": llm.strip_think(llm._text(out)), "producer": "tutor", "model": model}

        schemas, executors = make_tools(state.get("user_id", "default"), rt.store, rt.kb, rt.settings)
        try:
            bound = model_llm.bind_tools(schemas)
        except (NotImplementedError, AttributeError):
            bound = model_llm
        out = None
        for _ in range(rt.settings.max_tool_steps + 1):
            out = llm.invoke(bound, msgs, "tutor", model)
            calls = getattr(out, "tool_calls", None) or []
            if not calls:
                break
            msgs.append(out)
            for c in calls:
                fn = executors.get(c["name"])
                result = fn(**c.get("args", {})) if fn else f"Unknown tool {c['name']}"
                obs.event("tool_call", tool=c["name"], args=c.get("args"), ok=fn is not None)
                msgs.append(ToolMessage(content=str(result)[:2500], tool_call_id=c.get("id") or c["name"]))
        text = llm.strip_think(llm._text(out)) if out else ""
        if not text:  # model kept calling tools: force a final answer without tools
            out = llm.invoke(model_llm, msgs + [HumanMessage("Now answer the learner directly.")], "tutor", model)
            text = llm.strip_think(llm._text(out))
        return {"draft": text, "producer": "tutor", "model": model}
    return tutor
