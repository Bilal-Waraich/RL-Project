#!/usr/bin/env python
"""Local web viewer for the MPE games of our MAPPO reproduction.

Start:   python game_viewer/server.py   (any Python with this repo's onpolicy installed)
Then open http://localhost:8790 in a browser.

Endpoints (JSON):
  GET  /api/catalog                      games, roles, available models
  POST /api/random_setup {game, seed}    a random start state as the scenario draws it
  POST /api/style        {game, setup}   sizes / colours for a start state
  POST /api/rollout      {game, policies, setup, steps, deterministic, seed}
"""
import argparse
import json
import os
import sys
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
torch.set_num_threads(1)
import engine  # noqa: E402

STATIC = HERE / "static"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s\n" % (fmt % args))

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/catalog":
            return self._send(200, engine.public_catalog())
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            game = req.get("game")
            if game not in engine.GAMES:
                return self._send(400, {"error": "unknown game %r" % game})
            if self.path == "/api/random_setup":
                setup = engine.random_setup(game, int(req.get("seed", 0)))
                return self._send(200, {"setup": setup, "style": engine.setup_style(game, setup)})
            if self.path == "/api/style":
                return self._send(200, engine.setup_style(game, req["setup"]))
            if self.path == "/api/rollout":
                out = engine.rollout(game, req.get("policies", {}), req["setup"],
                                     steps=req.get("steps", 25),
                                     deterministic=bool(req.get("deterministic", True)),
                                     seed=int(req.get("seed", 0)))
                return self._send(200, out)
            return self._send(404, {"error": "not found"})
        except Exception as e:  # report to the page instead of dropping the connection
            traceback.print_exc()
            return self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8790)))
    p.add_argument("--host", default="127.0.0.1")
    a = p.parse_args()
    counts = {g: len(r) for g, r in engine.catalog().items()}
    print("models found: " + ", ".join("%s %d" % kv for kv in counts.items()))
    print("open http://localhost:%d" % a.port, flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
