"""Server launcher with readiness check and automatic browser opening."""

from __future__ import annotations

import socket
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

import uvicorn


def _find_available_port(host: str, preferred_port: int) -> int:
    """Return preferred_port if free, otherwise pick an ephemeral free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if sock.connect_ex((host, preferred_port)) != 0:
            return preferred_port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _wait_and_open_browser(url: str, timeout_s: float = 15.0) -> None:
    """Poll /api/health until the server responds, then open the main URL."""
    health_url = f"{url.rstrip('/')}/api/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    webbrowser.open(url)
                    return
        except OSError:
            time.sleep(0.15)


def launch(
    workspace: str | Path = ".badge_workspace",
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    log_level: str = "info",
) -> None:
    """Start the local Badge web application and optionally open it in the browser."""
    workspace_path = Path(workspace).expanduser().resolve()
    actual_port = _find_available_port(host, port)
    url = f"http://{host}:{actual_port}"

    from badge.api.app import create_app

    app = create_app(workspace_path)
    print(f"Badge running at {url} (workspace: {workspace_path})")

    if open_browser:
        opener = threading.Thread(
            target=_wait_and_open_browser,
            args=(url,),
            daemon=True,
        )
        opener.start()

    uvicorn.run(app, host=host, port=actual_port, log_level=log_level)
