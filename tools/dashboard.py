"""Live training dashboard: pulls the run logs from Colab and serves the charts locally.

    python tools/dashboard.py --data E:/rl-bot/bench-results/giga --session giga
    python tools/dashboard.py --data E:/rl-bot/bench-results/giga          # local files only
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

RUNS = ("main", "kickoff")
PAGE = Path(__file__).with_name("dashboard.html")
MARK = "GIGA_SYNC "
REMOTE = '''
import base64, json, os, zlib
have = {have}
out = {{}}
for run, at in have.items():
    path = "{root}/" + run + "/run.jsonl"
    if os.path.exists(path):
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(at if at <= size else 0)
            data = f.read({limit})
        data = data[: data.rfind(b"\\n") + 1]
        out[run] = [at if at <= size else 0, base64.b64encode(zlib.compress(data)).decode()]
print("{mark}" + json.dumps(out))
'''


class RunLog:
    """Local copy of one ``run.jsonl``, parsed once per appended line."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._rows: list[dict[str, Any]] = []
        self._read_to = 0
        self._lock = threading.Lock()

    def append(self, at: int, data: bytes) -> None:
        """Write bytes that start at remote offset ``at``; a shorter remote file starts over."""
        if not data:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            size = self.path.stat().st_size if self.path.exists() else 0
            if at < size:
                self.path.replace(self.path.with_name(f"run-{int(time.time())}.jsonl"))
                self._rows, self._read_to = [], 0
            elif at > size:
                raise ValueError(f"{self.path}: remote offset {at} is past the local end {size}")
            with self.path.open("ab") as f:
                f.write(data)

    def size(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.size() > self._read_to:
                with self.path.open("rb") as f:
                    f.seek(self._read_to)
                    data = f.read()
                whole = data[: data.rfind(b"\n") + 1]
                self._read_to += len(whole)
                self._rows += [json.loads(line) for line in whole.splitlines() if line.strip()]
            return self._rows


class Puller(threading.Thread):
    """Copies new log lines out of the Colab session every ``every`` seconds."""

    def __init__(self, cli: str, session: str, root: str, logs: dict[str, RunLog], every: float) -> None:
        super().__init__(daemon=True)
        self.cli, self.session, self.root, self.logs, self.every = cli, session, root, logs, every
        self.last_ok = 0.0
        self.error = "waiting for the first pull"

    def pull(self) -> None:
        have = {run: log.size() for run, log in self.logs.items()}
        code = REMOTE.format(have=json.dumps(have), root=self.root, limit=4_000_000, mark=MARK)
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "pull.py"
            script.write_text(code)
            done = subprocess.run(
                [self.cli, "exec", "-s", self.session, "--timeout", "30", "-f", str(script)],
                capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL, check=False)
        lines = [x for x in done.stdout.splitlines() if MARK in x]
        if not lines:
            raise RuntimeError((done.stderr or done.stdout or "no answer").strip()[-300:])
        for run, (at, blob) in json.loads(lines[-1].split(MARK, 1)[1]).items():
            self.logs[run].append(at, zlib.decompress(base64.b64decode(blob)))

    def run(self) -> None:
        while True:
            try:
                self.pull()
                self.last_ok, self.error = time.time(), ""
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as err:
                self.error = str(err)
            time.sleep(self.every)


def make_handler(logs: dict[str, RunLog], puller: Puller | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if url.path == "/":
                self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/data":
                query = parse_qs(url.query)
                runs = {}
                for name, log in logs.items():
                    rows = log.rows()
                    since = int(query.get(name, ["0"])[0])
                    since = since if since <= len(rows) else 0
                    runs[name] = {"from": since, "rows": rows[since:]}
                body = {"runs": runs, "now": time.time(), "pulled": puller.last_ok if puller else time.time(),
                        "error": puller.error if puller else ""}
                self._send(json.dumps(body).encode(), "application/json")
            else:
                self.send_error(404)

        def _send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            """Requests arrive every few seconds; the console stays quiet on purpose."""

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="folder that holds main/run.jsonl and kickoff/run.jsonl")
    p.add_argument("--session", default="", help="Colab session to pull from; empty reads local files only")
    p.add_argument("--cli", default="E:/tools/colab-cli/bin/colab.exe")
    p.add_argument("--remote-root", default="/content/giga")
    p.add_argument("--every", type=float, default=20.0)
    p.add_argument("--port", type=int, default=8777)
    args = p.parse_args()
    logs = {run: RunLog(Path(args.data) / run / "run.jsonl") for run in RUNS}
    puller = Puller(args.cli, args.session, args.remote_root, logs, args.every) if args.session else None
    if puller:
        puller.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(logs, puller))
    print(f"dashboard: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
