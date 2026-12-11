from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fakes import FakeChat

ROLES = [("ROUTER", "router"), ("NAVIGATOR", "navigator"), ("QUIZ MASTER", "quiz"), ("ROLE: GRADER", "grader"),
         ("VERIFIER", "verifier"), ("MEMORY KEEPER", "memory"), ("Summarise this tutoring", "summarizer"),
         ("ROLE: PLANNER", "planner"), ("ROLE: TUTOR", "tutor")]
REQUESTS: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, body: bytes, ctype="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/tags"):
            models = [{"name": n, "model": n} for n in ("qwen3.5:2b", "qwen3.5:4b", "phi4-mini:latest")]
            self._send(json.dumps({"models": models}).encode())
        else:
            self._send(b"{}")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append(req)
        if self.path.startswith("/api/show"):
            return self._send(json.dumps({"capabilities": ["completion", "tools"], "model_info": {}}).encode())
        msgs = req.get("messages", [])
        system = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        human = [m["content"] for m in msgs if m["role"] == "user"]
        agent = next((a for marker, a in ROLES if marker in system), "tutor")
        text = FakeChat(agent=agent).respond(system, human[-1] if human else "")
        base = {"model": req["model"], "created_at": "2026-12-06T00:00:00Z"}
        lines = [{**base, "message": {"role": "assistant", "content": text}, "done": False},
                 {**base, "message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop",
                  "prompt_eval_count": len(system) // 4, "eval_count": len(text) // 4,
                  "total_duration": 1, "load_duration": 1, "prompt_eval_duration": 1, "eval_duration": 1}]
        if req.get("stream", True):
            self._send("\n".join(json.dumps(x) for x in lines).encode() + b"\n", "application/x-ndjson")
        else:
            final = {**lines[1], "message": lines[0]["message"]}
            self._send(json.dumps(final).encode())


def start(port: int = 0):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
