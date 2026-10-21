"""Rerun viewer command must expose the viewer WebSocket separately."""

import tempfile
import unittest
from pathlib import Path

from scripts.view_recording import serve_recording


class FakeProcess:
    def __init__(self, returncode=0):
        self.returncode = returncode

    def wait(self):
        return self.returncode


class FakePopen:
    def __init__(self, process):
        self.process = process
        self.commands = []

    def __call__(self, command):
        self.commands.append(command)
        return self.process


class ViewRecordingTests(unittest.TestCase):
    def test_http_ws_and_sdk_ports_are_distinct(self):
        with tempfile.NamedTemporaryFile(suffix=".rrd") as recording:
            popen = FakePopen(FakeProcess())
            result = serve_recording(
                Path(recording.name),
                http_port=19090,
                grpc_port=19877,
                ws_port=19876,
                popen=popen,
                check_ports=False,
            )
            self.assertEqual(result, 0)
            command = popen.commands[0]
            self.assertIn("--serve-web", command)
            self.assertEqual(command[command.index("--port") + 1], "19877")
            self.assertEqual(
                command[command.index("--ws-server-port") + 1], "19876"
            )
            self.assertEqual(
                command[command.index("--web-viewer-port") + 1], "19090"
            )

    def test_duplicate_ports_are_rejected(self):
        with tempfile.NamedTemporaryFile(suffix=".rrd") as recording:
            with self.assertRaisesRegex(RuntimeError, "must differ"):
                serve_recording(
                    Path(recording.name),
                    http_port=19876,
                    grpc_port=19877,
                    ws_port=19876,
                    check_ports=False,
                )


if __name__ == "__main__":
    unittest.main()
