"""Lightweight stdlib HTTP server for live `flotilla viz <run_dir> --serve`."""

from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from flotilla.viz.renderer import load_viz_state, render_viz_html


def create_viz_server(
    run_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a live HTTP server serving `/` (HTML UI) and `/api/state` (JSON polling)."""
    target_dir = Path(run_dir).resolve()

    class _VizHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = render_viz_html(target_dir, live=True).encode("utf-8")
                self._send_bytes(html, "text/html; charset=utf-8")
            elif path == "/api/state":
                payload = json.dumps(load_viz_state(target_dir)).encode("utf-8")
                self._send_bytes(payload, "application/json; charset=utf-8")
            elif path == "/healthz":
                self._send_bytes(b'{"ok":true}', "application/json; charset=utf-8")
            else:
                self._send_bytes(b"Not Found", "text/plain; charset=utf-8", status=404)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _VizHandler)


def serve_viz(
    run_dir: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Serve live interactive swarm visualization until interrupted."""
    server = create_viz_server(run_dir, host=host, port=port)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
