import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import llm_bf16

TEST_KEY = "sk-bf16-v1-test"


class FakeAPI:
    """A tiny local stand-in for api.bf16.ai.

    Runs a real HTTP server on 127.0.0.1 so the tests do not depend on which
    HTTP library the ``openai`` package uses internally, and so no request can
    ever reach the real service.
    """

    def __init__(self):
        self.responses = {}
        self.requests = []
        handler = self._handler()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.base_url = f"http://{host}:{port}/v1"

    def add(self, method, path, json_body=None, sse_body=None, status=200):
        if sse_body is not None:
            content, content_type = sse_body, "text/event-stream"
        else:
            content, content_type = json.dumps(json_body).encode(), "application/json"
        self.responses.setdefault((method, path), []).append(
            (status, content_type, content)
        )

    def last(self):
        assert self.requests, "no requests were made"
        return self.requests[-1]

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def _handler(self):
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _serve(self, method):
                length = int(self.headers.get("content-length") or 0)
                raw = self.rfile.read(length) if length else b""
                path = self.path.split("?")[0]
                api.requests.append(
                    {
                        "method": method,
                        "path": path,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "json": json.loads(raw) if raw else None,
                    }
                )
                queue = api.responses.get((method, path))
                if queue:
                    status, content_type, content = queue.pop(0)
                else:
                    status, content_type = 418, "application/json"
                    content = json.dumps(
                        {"error": {"message": f"unexpected {method} {path}"}}
                    ).encode()
                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self):
                self._serve("GET")

            def do_POST(self):
                self._serve("POST")

        return Handler


@pytest.fixture
def user_path(tmpdir):
    path = tmpdir / "llm.datasette.io"
    path.mkdir()
    return path


@pytest.fixture(autouse=True)
def fake_api(monkeypatch):
    llm_bf16.clear_manifest_cache()
    api = FakeAPI()
    monkeypatch.setattr(llm_bf16, "API_BASE", api.base_url)
    yield api
    llm_bf16.clear_manifest_cache()
    api.close()


@pytest.fixture(autouse=True)
def env_setup(monkeypatch, user_path):
    monkeypatch.setenv("LLM_USER_PATH", str(user_path))
    monkeypatch.setenv("BF16_API_KEY", TEST_KEY)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "LLM_OPENAI_SHOW_RESPONSES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
