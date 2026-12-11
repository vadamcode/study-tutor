"""Gradio web UI: chat + progress + materials upload."""
from __future__ import annotations

import shutil
from pathlib import Path

import gradio as gr

from .app import TutorApp


def launch(host: str = "127.0.0.1", port: int = 7860) -> None:
    app = TutorApp()

    def respond(message, chat, user, thread):
        r = app.ask(message, user or "default", thread)
        answer = r.answer + (("\n\n<sub>" + " · ".join(r.sources) + "</sub>") if r.sources else "")
        chat = chat + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
        info = (f"**Route:** {r.intent} ({r.route_source}) · **Model:** {r.model} · "
                f"**Check:** {r.verdict.get('verdict', '-')} ({r.verdict.get('stage', '-')}) · "
                f"**Revisions:** {r.revisions} · **Time:** {r.seconds:.1f}s")
        return "", chat, info

    def progress(user):
        rows = [[m["topic"], m["level"], m["reps"], m["due"][:16]] for m in app.store.mastery(user or "default")]
        facts = [[f["kind"], f["content"]] for f in app.store.current_facts(user or "default", 50)]
        return rows, facts

    def upload(files):
        dest = app.settings.materials_dir
        dest.mkdir(parents=True, exist_ok=True)
        out = []
        for f in files or []:
            target = dest / Path(f).name
            shutil.copy(f, target)
            out.append(f"{target.name}: {app.kb.ingest_file(target)} sections")
        return "\n".join(out) or "No files."

    def new_session(user, thread):
        app.end_session(user or "default", thread)
        return [], app.new_thread(), ""

    h = app.health()
    status = "Ollama running" if h["ollama"] else f"⚠️ Ollama not reachable at {h['url']}"
    missing = [m for m, ok in h["models"].items() if not ok]
    if missing:
        status += " · missing models: " + ", ".join(missing)

    with gr.Blocks(title="Autumn study tutor") as ui:
        gr.Markdown(f"# 🍂 Autumn, your local study tutor\n<sub>{status} · profile `{app.settings.profile}`</sub>")
        thread = gr.State(app.new_thread())
        with gr.Tab("Chat"):
            user = gr.Textbox(value="default", label="Learner name", scale=0)
            chat = gr.Chatbot(height=480)
            msg = gr.Textbox(placeholder="Ask a question, say 'quiz me on …' or 'make me a study plan'", label="")
            info = gr.Markdown()
            with gr.Row():
                up, down, new = gr.Button("👍"), gr.Button("👎"), gr.Button("New session")
            msg.submit(respond, [msg, chat, user, thread], [msg, chat, info])
            up.click(lambda: app.feedback("up"))
            down.click(lambda: app.feedback("down"))
            new.click(new_session, [user, thread], [chat, thread, info])
        with gr.Tab("Progress"):
            refresh = gr.Button("Refresh")
            mastery = gr.Dataframe(headers=["topic", "level (0-5)", "streak", "next review"])
            facts = gr.Dataframe(headers=["kind", "what Autumn remembers"])
            refresh.click(progress, [user], [mastery, facts])
        with gr.Tab("Materials"):
            files = gr.File(file_count="multiple", file_types=[".md", ".txt", ".pdf"])
            result = gr.Textbox(label="Indexed")
            files.upload(upload, [files], [result])
    ui.queue(default_concurrency_limit=1).launch(server_name=host, server_port=port)
