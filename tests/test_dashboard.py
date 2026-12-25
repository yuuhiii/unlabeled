"""Dashboard log syncing and HTTP answers (no Colab, no GPU)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from dashboard import RunLog, make_handler  # noqa: E402


def line(update: int) -> bytes:
    return json.dumps({"kind": "train", "update": update}).encode() + b"\n"


class DashboardTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.log = RunLog(Path(self._tmp.name) / "main" / "run.jsonl")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_appends_and_skips_half_written_lines(self) -> None:
        self.log.append(0, line(1) + line(2)[:5])
        self.assertEqual([r["update"] for r in self.log.rows()], [1])
        self.log.append(self.log.size(), line(2)[5:])
        self.assertEqual([r["update"] for r in self.log.rows()], [1, 2])

    def test_new_remote_file_starts_over_but_keeps_the_old_copy(self) -> None:
        self.log.append(0, line(1) + line(2))
        self.log.rows()
        self.log.append(0, line(7))
        self.assertEqual([r["update"] for r in self.log.rows()], [7])
        self.assertEqual(len(list(self.log.path.parent.glob("*.jsonl"))), 2)

    def test_gap_is_an_error(self) -> None:
        with self.assertRaises(ValueError):
            self.log.append(10, line(1))

    def test_serves_only_new_rows(self) -> None:
        self.log.append(0, line(1) + line(2) + line(3))
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler({"main": self.log}, None))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(base + "/data?main=2") as answer:
                run = json.load(answer)["runs"]["main"]
            with urllib.request.urlopen(base + "/") as page:
                self.assertIn(b"Giga bot training", page.read())
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual((run["from"], [r["update"] for r in run["rows"]]), (2, [3]))


if __name__ == "__main__":
    unittest.main()
