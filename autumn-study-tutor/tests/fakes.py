from __future__ import annotations

import json
import re
from typing import ClassVar

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeChat(BaseChatModel):
    agent: str = "tutor"
    model_name: str = "fake"
    calls: ClassVar[list] = []
    bad_first_draft: ClassVar[bool] = False
    use_tool: ClassVar[bool] = False

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kw):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw):
        system = "\n".join(m.content for m in messages if isinstance(m, SystemMessage))
        human = [m.content for m in messages if isinstance(m, HumanMessage)]
        last = human[-1] if human else ""
        FakeChat.calls.append(self.agent)
        from langchain_core.messages import ToolMessage
        if self.agent == "tutor" and FakeChat.use_tool and not any(isinstance(m, ToolMessage) for m in messages):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[
                {"name": "calculator", "args": {"expression": "6*7"}, "id": "c1"}]))])
        tool_out = [m.content for m in messages if isinstance(m, ToolMessage)]
        text = f"The result is {tool_out[0]}." if tool_out else self.respond(system, last)
        msg = AIMessage(content=text, usage_metadata={"input_tokens": len(system) // 4, "output_tokens": len(text) // 4,
                                                      "total_tokens": 0})
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def respond(self, system: str, last: str) -> str:
        a = self.agent
        if a == "router":
            intent = "explain"
            topic = "photosynthesis" if "photo" in last.lower() else ""
            cx = "complex" if "compare" in last.lower() else "simple"
            return json.dumps({"intent": intent, "topic": topic, "complexity": cx, "skill": "socratic-explanation"})
        if a == "navigator":
            ids = [int(x) for x in re.findall(r"^(\d+) \|", system, flags=re.M)][:2]
            return json.dumps({"node_ids": ids, "reason": "toc"})
        if a == "tutor":
            if "Reviewer feedback" in system:
                return "Fixed: photosynthesis stores light energy as glucose [S1]. What gas is released?"
            if FakeChat.bad_first_draft:
                return "WRONG claim [S9]"
            return "Photosynthesis turns light energy into chemical energy in glucose [S1]. What do plants release?"
        if a == "quiz":
            return json.dumps({"question": "Where does the oxygen released in photosynthesis come from?",
                               "kind": "short", "options": [], "answer_key": "From splitting water (photolysis).",
                               "topic": "photosynthesis"})
        if a == "grader":
            m = re.search(r"Learner's answer: (.*)", system)
            ok = bool(m and "water" in m.group(1).lower())
            return json.dumps({"score": 5 if ok else 1, "correct": ok,
                               "feedback": "Right, it comes from water." if ok else "Not quite.",
                               "misconception": "" if ok else "thinks oxygen comes from CO2"})
        if a == "verifier":
            bad = "WRONG" in system
            return json.dumps({"verdict": "revise" if bad else "pass", "grounded": not bad, "correct": not bad,
                               "pedagogical": True, "issues": "Claim is wrong." if bad else ""})
        if a == "memory":
            if "exam" in system.lower():
                return json.dumps({"facts": [{"kind": "goal", "content": "Has a biology exam on 20 January."}]})
            return json.dumps({"facts": []})
        if a == "summarizer":
            return "Covered photosynthesis basics."
        if a == "planner":
            return "- Review photosynthesis (25 min)\n- Quiz on statistics\nHow much time do you have?"
        return "ok"


def factory(agent, tier, model, json_schema=None):
    return FakeChat(agent=agent, model_name=model)
