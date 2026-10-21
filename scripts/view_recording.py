#!/usr/bin/env python3
"""Serve a recorded .rrd over HTTP/WebSocket for remote viewing.

The service binds loopback by default. Access it through SSH port forwarding;
do not expose the ports publicly.

    ssh -N -L 9090:localhost:9090 -L 9876:localhost:9876 user@host
    # then open http://localhost:9090
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional


def _rerun_cli() -> str:
    found = shutil.which("rerun")
    if found:
        return found
    local = Path(sys.executable).with_name("rerun")
    if local.is_file():
        return str(local)
    raise RuntimeError(
        "rerun CLI not found; activate the flow-droid environment "
        "or install rerun-sdk==0.22.1"
    )


def _check_port(host: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError as exc:
            raise RuntimeError(
                f"port {port} on {host} is unavailable: {exc}"
            ) from exc


def serve_recording(
    path: Path,
    http_port: int = 9090,
    grpc_port: int = 9876,
    ws_port: int = 9877,
    *,
    bind: str = "127.0.0.1",
    popen: Optional[Callable[[list[str]], Any]] = None,
    check_ports: bool = True,
    wait: bool = True,
) -> Any:
    """Serve one .rrd recording; returns the process or its exit code.

    ``grpc_port`` is Rerun's SDK/TCP port; the web viewer uses
    ``ws_port`` (``--ws-server-port``). They are different ports.
    """

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if len({http_port, grpc_port, ws_port}) != 3:
        raise RuntimeError("http_port, grpc_port and ws_port must differ")
    if check_ports:
        _check_port(bind, http_port)
        _check_port(bind, grpc_port)
        _check_port(bind, ws_port)

    command = [
        _rerun_cli(),
        str(path),
        "--serve-web",
        "--bind",
        bind,
        "--port",
        str(grpc_port),
        "--ws-server-port",
        str(ws_port),
        "--web-viewer-port",
        str(http_port),
        "--hide-welcome-screen",
    ]
    process = (popen or subprocess.Popen)(command)
    if not wait:
        return process
    try:
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            process.wait(timeout=5)
        except BaseException:
            pass
        return 130


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="path to recording.rrd")
    parser.add_argument("--http-port", type=int, default=9090)
    parser.add_argument(
        "--grpc-port", type=int, default=9876, help="Rerun SDK/TCP port"
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        default=9877,
        help="viewer WebSocket port (--ws-server-port)",
    )
    parser.add_argument(
        "--bind",
        default="127.0.0.1",
        help="bind address; keep loopback and use SSH forwarding",
    )
    args = parser.parse_args(argv)

    print(f"Serving {args.recording}")
    print(
        f"  HTTP viewer: http://localhost:{args.http_port}/"
        f"?url=ws://localhost:{args.ws_port}\n"
        f"  Viewer WebSocket: {args.bind}:{args.ws_port}\n"
        f"  SDK/TCP:          {args.bind}:{args.grpc_port}\n"
        "  From your laptop:\n"
        f"    ssh -N -L {args.http_port}:localhost:{args.http_port} "
        f"-L {args.ws_port}:localhost:{args.ws_port} user@host\n"
        f"  If local port {args.ws_port} is taken, forward a different "
        f"local port and use it in the ?url= parameter."
    )
    return serve_recording(
        args.recording,
        http_port=args.http_port,
        grpc_port=args.grpc_port,
        ws_port=args.ws_port,
        bind=args.bind,
    )


if __name__ == "__main__":
    raise SystemExit(main())
