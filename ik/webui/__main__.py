"""CLI entry point: python -m ik.webui --host 127.0.0.1 --port 8765."""

from __future__ import annotations

import argparse

from .server import run_server


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m ik.webui")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--robot", default="cobot_6dof")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    run_server(
        host=args.host,
        port=args.port,
        robot=args.robot,
        open_browser=not args.no_open,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
