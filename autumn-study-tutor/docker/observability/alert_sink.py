"""Receives Alertmanager webhooks and appends them to /alerts/alerts.log (and stdout)."""
import json
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        for a in body.get("alerts", []):
            line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [{a.get('status')}] {a['labels'].get('alertname')}: " \
                   f"{a.get('annotations', {}).get('summary', '')}"
            print(line, flush=True)
            with open("/alerts/alerts.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        self.send_response(200)
        self.end_headers()


HTTPServer(("0.0.0.0", 8080), H).serve_forever()
