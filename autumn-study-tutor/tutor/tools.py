"""Read-only tools the tutor LLM may call. Writes happen in graph nodes, never via tools."""
from __future__ import annotations

import ast
import operator as op

from langchain_core.tools import StructuredTool

from . import observability as obs

_OPS = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow,
        ast.Mod: op.mod, ast.FloorDiv: op.floordiv, ast.USub: op.neg, ast.UAdd: op.pos}


def safe_calc(expression: str) -> str:
    """Arithmetic without eval(): only numbers and + - * / ** % // and parentheses."""
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("only arithmetic is allowed")
    expr = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expr) > 200:
        raise ValueError("expression too long")
    result = ev(ast.parse(expr, mode="eval").body)
    return str(round(result, 10) if isinstance(result, float) else result)


def _guard(name, fn):
    def wrapped(**kwargs):
        try:
            out = fn(**kwargs)
            obs.TOOL_CALLS.labels(name, "ok").inc()
            return out
        except Exception as e:  # tools must never crash the turn; the LLM sees the error
            obs.TOOL_CALLS.labels(name, "error").inc()
            return f"Tool error: {e}"
    return wrapped


def make_tools(user_id: str, store, kb, settings):
    def search_materials(query: str) -> str:
        """Search the learner's study materials. Returns excerpts tagged [S#]."""
        ctx, _ = kb.retrieve(query, k=2, char_budget=2000)
        return ctx or "No matching section in the study materials."

    def recall_memory(query: str) -> str:
        """Search what you remember about the learner (goals, preferences, struggles)."""
        facts = store.search_facts(user_id, query) or store.current_facts(user_id, 5)
        return "\n".join(f"- ({f['kind']}) {f['content']}" for f in facts) or "Nothing remembered yet."

    def get_progress() -> str:
        """The learner's mastery per topic (0-5) and which reviews are due."""
        m = store.mastery(user_id)
        return "\n".join(f"- {x['topic']}: level {x['level']}, next review {x['due'][:10]}" for x in m) or "No quiz results yet."

    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression exactly, e.g. '(3.5*2)**2 / 7'."""
        return safe_calc(expression)

    fns = [search_materials, recall_memory, get_progress, calculator]
    schemas = [StructuredTool.from_function(f, name=f.__name__, description=f.__doc__) for f in fns]
    executors = {f.__name__: _guard(f.__name__, f) for f in fns}
    return schemas, executors
