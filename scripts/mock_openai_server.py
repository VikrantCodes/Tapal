"""A minimal OpenAI-compatible server used to test the LM Studio provider.

It behaves like LM Studio's local server: ``GET /v1/models`` lists the loaded
models and ``POST /v1/chat/completions`` answers chat requests.  Structured
output can be switched off to emulate a server that ignores JSON Schema.

Usage:
    python scripts/mock_openai_server.py --port 1234 --model google/gemma-4-e2b
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

MODELS: list[str] = []
SCHEMA_SUPPORT = True


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # noqa: A003 - silence the default logging
        pass

    def _send(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send(
                {
                    "object": "list",
                    "data": [
                        {"id": name, "object": "model", "owned_by": "mock"}
                        for name in MODELS
                    ],
                }
            )
            return
        self._send({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except Exception:  # noqa: BLE001
            self._send({"error": "bad json"}, 400)
            return

        if not self.path.rstrip("/").endswith("/chat/completions"):
            self._send({"error": "not found"}, 404)
            return

        if not SCHEMA_SUPPORT:
            self._send({"error": {"message": "json_schema is not supported"}}, 400)
            return

        messages = request.get("messages") or []
        user_text = ""
        for message in messages:
            if message.get("role") == "user":
                user_text = message.get("content") or ""
        schema = (
            (request.get("response_format") or {})
            .get("json_schema", {})
            .get("schema", {})
        )
        properties = schema.get("properties") or {}
        answer: dict = {}
        for name, spec in properties.items():
            enum = spec.get("enum")
            if enum:
                # Echo a plausible category so the classifier can be tested.
                answer[name] = enum[0]
            else:
                answer[name] = "mock answer"
        if "category" in answer:
            if re.search(r"margao|crash|collision", user_text, re.I):
                answer["category"] = "accident"
            elif re.search(r"cocaine|drug|crime|fir|arrest", user_text, re.I):
                answer["category"] = "crime"
            elif re.search(r"scheme|budget|policy|tender", user_text, re.I):
                answer["category"] = "govt_scheme"
            if re.search(r"margao", user_text, re.I):
                answer["place"] = "Margao"
            elif re.search(r"mapusa", user_text, re.I):
                answer["place"] = "Mapusa"
            elif re.search(r"panaji", user_text, re.I):
                answer["place"] = "Panaji"
            else:
                answer["place"] = ""
        if "summary" in answer:
            answer["summary"] = "Mock summary grounded in the snippet."

        self._send(
            {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": request.get("model") or (MODELS[0] if MODELS else "mock"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 12,
                    "total_tokens": 32,
                },
            }
        )


def main() -> int:
    global MODELS, SCHEMA_SUPPORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=1234)
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--no-schema", action="store_true",
                        help="Emulate a server that rejects json_schema.")
    args = parser.parse_args()
    MODELS = args.model or ["google/gemma-4-e2b"]
    SCHEMA_SUPPORT = not args.no_schema
    server = HTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock OpenAI server on http://127.0.0.1:{args.port}/v1 models={MODELS}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
