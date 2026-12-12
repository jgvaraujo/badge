"""Command-line entry point for Badge."""

from __future__ import annotations

import argparse
from pathlib import Path

from badge.server import launch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="badge",
        description="Launch the Badge Actuarial Data & GLM Studio web application.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(".badge_workspace"),
        help="Directory to store datasets, schemas, and fitted models (default: .badge_workspace).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to serve on (default: 8765; auto-selects another port if busy).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start server without automatically opening the web browser.",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug"],
        help="Uvicorn log level (default: info).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    launch(
        workspace=args.workspace,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        log_level=args.log_level,
    )


if __name__ == "__main__":
    main()
