"""Run the risk-engine Lambda on your laptop, exactly as API Gateway would call it.

    python backend/local_server.py            -> http://localhost:8787
    curl -X POST localhost:8787/assess -H "content-type: application/json" \
         -d '{"trainA":"00001","trainB":"00002","date":"2026-12-18"}'

No packages needed (standard library only). Uses datasets/processed/*.csv, or the
SIMULATED datasets/sample/*.csv until the real data has been built.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent / "assess"))
from lambda_function import lambda_handler  # noqa: E402

PORT = int(os.environ.get("PORT", "8787"))


class Handler(BaseHTTPRequestHandler):
    def _call(self, method):
        url = urlparse(self.path)
        length = int(self.headers.get("content-length") or 0)
        event = {
            "rawPath": url.path,
            "queryStringParameters": {k: v[0] for k, v in parse_qs(url.query).items()} or None,
            "requestContext": {"http": {"method": method}},
            "body": self.rfile.read(length).decode("utf-8") if length else None,
        }
        out = lambda_handler(event, None)
        body = out["body"].encode("utf-8")
        self.send_response(out["statusCode"])
        for k, v in out["headers"].items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._call("GET")

    def do_POST(self):
        self._call("POST")

    def do_OPTIONS(self):
        self._call("OPTIONS")

    def log_message(self, fmt, *args):
        sys.stderr.write("  %s %s\n" % (self.command, self.path))


if __name__ == "__main__":
    import data

    print(f"WinterShield API on http://localhost:{PORT}  (data: {data.source_name()})")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
