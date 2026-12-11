"""python -m tutor {chat,web,ingest,doctor,memory}"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="tutor", description="Autumn: local multi-agent study tutor (Ollama)")
    p.add_argument("--profile", help="standard (default) or lite")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chat", help="chat in the terminal")
    c.add_argument("--user", default="default")
    c.add_argument("--thread", default=None, help="continue a thread id (default: new thread)")
    c.add_argument("--debug", action="store_true", help="show route, model, verifier verdict")
    w = sub.add_parser("web", help="web UI on http://127.0.0.1:7860")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=7860)
    i = sub.add_parser("ingest", help="add study materials (.md .txt .pdf)")
    i.add_argument("path", nargs="?", default=None)
    sub.add_parser("doctor", help="check Ollama and models")
    m = sub.add_parser("memory", help="show what Autumn remembers")
    m.add_argument("--user", default="default")
    args = p.parse_args(argv)

    import os
    if args.profile:
        os.environ["TUTOR_PROFILE"] = args.profile
    from rich.console import Console
    from rich.markdown import Markdown
    from rich.table import Table

    from .app import TutorApp
    con = Console()

    if args.cmd == "web":
        from .web import launch
        launch(args.host, args.port)
        return 0

    app = TutorApp(serve_metrics=args.cmd == "chat")

    if args.cmd == "doctor":
        h = app.health()
        con.print(f"Profile: [bold]{app.settings.profile}[/]   Ollama at {h['url']}: "
                  + ("[green]running[/]" if h["ollama"] else f"[red]NOT reachable[/] ({h.get('error', '')})"))
        for model, ok in h["models"].items():
            con.print(f"  {'[green]✓[/]' if ok else '[red]✗[/]'} {model}" + ("" if ok else f"   → run: ollama pull {model}"))
        con.print(f"Study materials: {h['knowledge']['documents']} documents, {h['knowledge']['nodes']} sections")
        return 0 if h["ollama"] and all(h["models"].values()) else 1

    if args.cmd == "ingest":
        path = Path(args.path) if args.path else app.settings.materials_dir
        for name, n in app.kb.ingest_path(path).items():
            con.print(f"  indexed {name}: {n} sections")
        return 0

    if args.cmd == "memory":
        t = Table("kind", "fact", "since", title="Current facts")
        for f in app.store.current_facts(args.user, 50):
            t.add_row(f["kind"], f["content"], f["valid_from"][:10])
        con.print(t)
        t = Table("topic", "level", "streak", "next review", title="Mastery (SM-2)")
        for x in app.store.mastery(args.user):
            t.add_row(x["topic"], str(x["level"]), str(x["reps"]), x["due"][:16])
        con.print(t)
        return 0

    thread = args.thread or app.new_thread()
    h = app.health()
    if not h["ollama"]:
        con.print(f"[red]Ollama is not reachable at {h['url']}.[/] Start the Ollama app, then run `python -m tutor doctor`.")
        return 1
    con.print(f"[bold]Autumn[/] is ready (profile {app.settings.profile}, thread {thread}). "
              "Type 'exit' to leave. Try: [italic]explain photosynthesis[/], [italic]quiz me[/], [italic]make me a study plan[/].")
    while True:
        try:
            text = con.input("[bold cyan]you ›[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            text = "exit"
        if text.lower() in {"exit", "quit", ":q"}:
            con.print("[dim]Saving a summary of this session…[/]")
            app.end_session(args.user, thread)
            return 0
        if not text:
            continue
        with con.status("Autumn is thinking (CPU: this can take 10-60 s)…"):
            r = app.ask(text, args.user, thread)
        con.print(Markdown(r.answer))
        if r.sources:
            con.print("[dim]" + "  ".join(r.sources) + "[/]")
        if args.debug:
            con.print(f"[dim]intent={r.intent} ({r.route_source}) model={r.model} "
                      f"verdict={r.verdict.get('verdict')}/{r.verdict.get('stage')} revisions={r.revisions} {r.seconds:.1f}s[/]")


if __name__ == "__main__":
    sys.exit(main())
