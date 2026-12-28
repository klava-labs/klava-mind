"""`hermes klava-mind import`, `erase` and `restore`"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any  # Hermes imports this file on every start: the heavy modules wait until they are needed


def answer(question: str) -> bool:
    return input(question + " [y/N] ").strip().lower() in ("y", "yes")


def erase(store: Any) -> int:
    """For a person at a terminal: there is deliberately no flag that answers the question."""
    if not (hidden := store.hidden()):
        print("Nothing is waiting to be erased.")
        return 0
    for i, person, at, text in hidden:
        words = "".join(c if c.isprintable() else "?" for c in " ".join(text.split())) if person == "owner" else "(from someone else's memory)"
        print(f"{i:>6}  {at[:10]}  {words[:100]}{'…' if len(words) > 100 else ''}")
    if not answer(f"Erase {len(hidden)} forgotten turns for good, each message together with its reply? This cannot be undone."):
        print("Nothing was erased.")
        return 0
    print(f"Erased {store.erase([i for i, *_ in hidden])}.")
    return 0


def command(args: Any) -> None:
    home, what = Path(os.environ.get("HERMES_HOME") or Path(__file__).resolve().parents[2]), getattr(args, "klava_mind_command", None)
    if what == "import":
        from .embed import Embedder
        from .history import run

        def agree(question: str) -> bool:
            if args.yes:
                print(question.rsplit(" ", 2)[0])
                return True
            if not sys.stdin.isatty():
                print(question + " Add --yes to agree.")
                return False
            return answer(question)

        sys.exit(run(home, Embedder(home / "klava-mind" / "model"), print, agree))
    if what in ("erase", "restore"):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):  # an agent would show one person's words in another's chat
            sys.exit(f"`hermes klava-mind {what}` is for you, not for the agent: run it in a terminal.")
        from .store import Store

        store = Store(home / "klava-mind" / "memory.sqlite")
        try:
            if what == "restore":
                print(f"Restored {store.restore(args.ids)}.")
            sys.exit(erase(store) if what == "erase" else 0)
        finally:
            store.close()
    print("Usage: hermes klava-mind import [--yes] | erase | restore ID [ID ...]")


def register_cli(subparser: Any) -> None:
    commands = subparser.add_subparsers(dest="klava_mind_command")
    bring = commands.add_parser("import", help="Remember the conversations you had before Klava Mind")
    bring.add_argument("--yes", action="store_true", help="do not ask")
    commands.add_parser("erase", help="Show what was forgotten and delete it for good")
    back = commands.add_parser("restore", help="Bring forgotten turns back")
    back.add_argument("ids", type=int, nargs="+", metavar="ID", help="numbers from `erase`")
    subparser.set_defaults(func=command)
