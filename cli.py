"""`hermes klava-mind import`, `erase`, `restore`, `model` and `learn`"""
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


def connect(home: Path, args: Any) -> int:
    """Name the model that writes down facts. Everyone's conversations will go there, so only a person at a terminal can do it."""
    import json

    from .facts import allowed, load

    path = home / "klava-mind" / "model.json"
    if args.off:
        path.unlink(missing_ok=True)
        print("No model is connected. Facts that are written down already stay.")
        return 0
    if not args.url:
        now = load(path.parent)
        print(f"{now['model']} at {now['url']}" if now else "No model is connected. Memory works without one.")
        return 0
    if not args.name or not allowed(args.url):
        print("Give an address and a model, like: http://localhost:11434/v1 qwen3:14b\nThe address must be on this machine or start with https.")
        return 1
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("Run this in a terminal: it decides where conversations are sent.")
        return 1
    if not answer(f"`hermes klava-mind learn` will send the conversations of everyone who writes to your agent to {args.url}. Go on?"):
        print("Nothing was changed.")
        return 0
    path.parent.mkdir(mode=0o700, exist_ok=True)
    path.write_text(json.dumps({"url": args.url, "model": args.name}), "utf-8")
    path.chmod(0o600)
    print("Connected. Run `hermes klava-mind learn` now or every night.")
    return 0


def learn(home: Path) -> int:
    from . import facts, rules
    from .embed import Embedder
    from .store import Store

    model = facts.load(home / "klava-mind")
    if not model or not facts.allowed(model["url"]):
        print("No model is connected. See `hermes klava-mind model --help`.")
        return 1
    store = Store(home / "klava-mind" / "memory.sqlite")
    try:
        ask = lambda system, user: facts.ask(model["url"], model["model"], system, user)  # noqa: E731
        print(f"Done, {facts.learn(store, Embedder(home / 'klava-mind' / 'model'), ask, print)} new facts.")
        if written := rules.learn(store, ask, print):
            print(f"{written} rules from your corrections. See them: hermes klava-mind rules")
        return 0
    except KeyboardInterrupt:
        print("Stopped. What is written down stays.")
        return 130
    finally:
        store.close()


def show_rules(store: Any, drop: int | None) -> int:
    if drop is not None:
        print("Dropped, and it will not be written again." if store.drop_rule(drop) else "There is no rule with this number.")
        return 0
    listed = [(person, i, text) for person in store.people() for i, text in store.rules(person)]
    if not listed:
        print("No rules yet. They come from corrections that were made more than once: hermes klava-mind learn")
    for person, i, text in listed:
        print(f"{i:>6}  {text if person == 'owner' else '(from someone else, ' + person + ')'}")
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
    if what in ("erase", "restore", "rules"):
        if not (sys.stdin.isatty() and sys.stdout.isatty()):  # an agent would show one person's words in another's chat
            sys.exit(f"`hermes klava-mind {what}` is for you, not for the agent: run it in a terminal.")
        from .store import Store

        store = Store(home / "klava-mind" / "memory.sqlite")
        try:
            if what == "rules":
                sys.exit(show_rules(store, args.drop))
            if what == "restore":
                print(f"Restored {store.restore(args.ids)}.")
            sys.exit(erase(store) if what == "erase" else 0)
        finally:
            store.close()
    if what in ("model", "learn"):
        sys.exit(connect(home, args) if what == "model" else learn(home))
    print("Usage: hermes klava-mind import [--yes] | erase | restore ID [ID ...] | model [URL NAME | --off] | learn | rules [--drop ID]")


def register_cli(subparser: Any) -> None:
    commands = subparser.add_subparsers(dest="klava_mind_command")
    bring = commands.add_parser("import", help="Remember the conversations you had before Klava Mind")
    bring.add_argument("--yes", action="store_true", help="do not ask")
    commands.add_parser("erase", help="Show what was forgotten and delete it for good")
    back = commands.add_parser("restore", help="Bring forgotten turns back")
    back.add_argument("ids", type=int, nargs="+", metavar="ID", help="numbers from `erase`")
    which = commands.add_parser("model", help="Connect a model that writes down facts and rules (optional)")
    which.add_argument("url", nargs="?", metavar="URL", help="an OpenAI-compatible address, for Ollama http://localhost:11434/v1")
    which.add_argument("name", nargs="?", metavar="NAME", help="the model there")
    which.add_argument("--off", action="store_true", help="disconnect it")
    commands.add_parser("learn", help="Write down facts and rules from new conversations with the connected model")
    kept = commands.add_parser("rules", help="Show what the agent learned from your corrections")
    kept.add_argument("--drop", type=int, metavar="ID", help="throw a rule away for good")
    subparser.set_defaults(func=command)
