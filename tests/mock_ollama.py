"""TEST DOUBLE - a tiny HTTP server speaking Ollama's /api/chat and /api/tags protocol,
answering with FakeLLM. Lets the tests exercise the real OllamaClient + CLI end to end."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fake_llm import FakeLLM


def start_mock_ollama(fake: FakeLLM, model: str = "mock-model") -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/tags":
                self._send({"models": [{"name": model}]})
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text, p, c = fake._chat(data["messages"], data.get("format") == "json", 0.0)
            self._send({"message": {"role": "assistant", "content": text}, "prompt_eval_count": p, "eval_count": c})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"
