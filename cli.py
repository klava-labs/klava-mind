"""`hermes klava-mind import`"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from .embed import Embedder
from .history import run


def command(args: Any) -> None:
    if getattr(args, "klava_mind_command", None) != "import":
        print("Usage: hermes klava-mind import [--yes]")
        return
    home = Path(os.environ.get("HERMES_HOME") or Path(__file__).resolve().parents[2])

    def agree(question: str) -> bool:
        if args.yes:
            print(question.rsplit(" ", 2)[0])
            return True
        if not sys.stdin.isatty():
            print(question + " Add --yes to agree.")
            return False
        return input(question + " [y/N] ").strip().lower() in ("y", "yes")

    sys.exit(run(home, Embedder(home / "klava-mind" / "model"), print, agree))


def register_cli(subparser: Any) -> None:
    commands = subparser.add_subparsers(dest="klava_mind_command")
    bring = commands.add_parser("import", help="Remember the conversations you had before Klava Mind")
    bring.add_argument("--yes", action="store_true", help="do not ask")
    subparser.set_defaults(func=command)
