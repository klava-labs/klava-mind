"""Remember the conversations that happened before the plugin.

Hermes gives an SDK plugin only the current session, so this reads its history file, ``state.db``, directly: read-only,
and only when the person runs the command. The file says who wrote in each conversation, so everyone gets their own back.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .people import linked, person_key, plain, worth_keeping
from .store import Store

MACHINES = ("cron", "webhook", "tool", "oneshot", "kanban", "subagent", "batch", "api_server")  # nobody was talking
SESSION = ("id", "source", "user_id", "chat_id", "chat_type", "session_key", "parent_session_id", "end_reason", "model_config")
MESSAGE = ("session_id", "role", "content", "timestamp", "active", "compacted", "observed", "_compressed_summary", "display_kind")
# Hermes masks secrets in what it hands to a memory plugin. Its history file is raw, so the common shapes are masked here.
SECRET = re.compile(r"(?:(?<![A-Za-z0-9])|(?<=\\[nrt])|(?<=%[0-9A-Fa-f]{2}))sk-[A-Za-z0-9_-]{16,}|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w{20,}|glpat-[\w-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}"
                    r"|xox[a-z]-[\w-]{10,}|AIza[\w-]{30,}|hf_[A-Za-z0-9]{20,}|\b\d{8,10}:AA[\w-]{30,}|eyJ[\w-]{10,2000}\.[\w-]{10,4000}\.[\w-]{10,2000}"
                    r"|-----BEGIN [A-Z ]{0,30}PRIVATE KEY(?: BLOCK)?-----(?:[^-]|-(?!----))*(?:-----END [A-Z ]{0,30}PRIVATE KEY(?: BLOCK)?-----)?")
IN_LINK = re.compile(r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|rediss?|amqps?)://[^/\s:@]{0,100}:)\S{1,300}@|(://[^/\s:@]{0,100}:)[^/\s]{1,300}@")
# after "Authorization" anything is a secret, elsewhere only what does not look like a word: people learn basic Japanese
SCHEME = re.compile(r"(?i)(\bauthorization[\\\"']{0,4}\s{0,5}[:=,]\s{0,5}[\\\"']{0,4}(?:bearer|basic)\s{1,5}"
                    r"|\b(?:bearer|basic)\s{1,5}(?=[\w.~+/-]{0,200}[\d=]|(?-i:[\w.~+/-]{0,200}[a-z][A-Z])[\w.~+/-]{0,200}(?<=[\w.~+/-]{16})))[\w.~+/=-]{8,}")
NAMED = re.compile(r"""(?i)((?<![\w-])[\w-]{0,40}(?:password|passwd|pwd|passphrase|secret|token|api[ _-]?key|access[_-]?key|private[_-]?key|парол\w{0,5}|токен\w{0,5})(?:[_-]\w{1,20}){0,3}\\?["']?"""
                   r"""\s{0,5}(?:is\s{0,5}[:=]?\s{1,5}|[:=]\s{0,5}))(\\?"[^"]*"\S*|\\?'[^']*'\S*|\S+)""")


def mask(text: str) -> str:
    return NAMED.sub(r"\1***", SCHEME.sub(r"\1***", IN_LINK.sub(lambda m: (m[1] or m[2]) + "***@", SECRET.sub("***", text))))


def stored(content: Any) -> str:
    """A message with a picture is stored as marked JSON."""
    if isinstance(content, str) and content.startswith("\0json:"):
        try:
            content = json.loads(content[6:])
        except ValueError:
            return ""
    return plain(content)


class History:
    def __init__(self, path: Path) -> None:
        self.con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10)

    def fits(self) -> bool:
        """The file is Hermes's own format, not a public interface: if it changed, stop instead of guessing who wrote what."""
        has = lambda table: {r[1] for r in self.con.execute(f"pragma table_info({table})")}  # noqa: E731
        return set(SESSION) <= has("sessions") and set(MESSAGE) <= has("messages")

    def conversations(self) -> list[dict[str, Any]]:
        rows = [dict(zip(SESSION, r)) for r in self.con.execute(f"select {','.join(SESSION)} from sessions order by started_at, rowid")]
        return [s for s in rows if s["source"] not in MACHINES and "_delegate_from" not in (s["model_config"] or "")]

    def exchanges(self, session: str) -> Iterator[tuple[float, float, str, str]]:
        """(when it began, when the next one did, what the person wrote, the final reply). Progress notes and tool output in between are left out."""
        at, user, reply = 0.0, "", ""
        for role, content, when, notice in self.con.execute(
                "select role, content, timestamp, display_kind from messages where session_id=? and role in ('user','assistant') "
                "and (active=1 or compacted=1) and observed=0 and _compressed_summary=0 order by timestamp, id", (session,)):
            text = stored(content)
            if role == "user":
                if user:
                    yield at, when, user, reply
                at, user, reply = when, "" if notice else text, ""  # a notice Hermes showed is nobody's question
            elif text:
                reply = text
        if user:
            yield at, math.inf, user, reply


def chain(session: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> tuple[str, ...]:
    """A long conversation is stored in pieces, a new one after each compression. The pieces before this one, and itself."""
    out = [session["id"]]
    while (parent := by_id.get(session["parent_session_id"] or "")) and parent["end_reason"] == "compression" and parent["id"] not in out:
        out.append(parent["id"])
        session = parent
    return tuple(out)


def run(home: Path, embedder: Any, say: Callable[[str], None], agree: Callable[[str], bool]) -> int:
    path, ours = home / "state.db", home / "klava-mind"
    if not path.exists():
        say("There is no Hermes history here yet.")
        return 1
    history, store = History(path), None
    try:
        if not history.fits():
            say("This version of Hermes keeps its history in a different form. Nothing was read. Please update Klava Mind.")
            return 1
        sessions = history.conversations()
        by_id = {s["id"]: s for s in sessions}
        whose = {s["id"]: linked(ours, person_key(s["id"], platform=s["source"], user_id=s["user_id"], chat_id=s["chat_id"], chat_type=s["chat_type"],
                                                  gateway_session_key=s["session_key"])) for s in sessions}
        kinds = ", ".join(f"{n} from {source}" for source, n in Counter(s["source"] for s in sessions).most_common())
        if not sessions or not agree(f"Found {len(sessions)} conversations ({kinds}), {len(set(whose.values()))} separate memories. "
                                     "Everyone gets only their own. Remember them?"):
            say("Nothing was changed.")
            return 0
        store, added = Store(ours / "memory.sqlite"), 0
        for s in sessions:
            pieces = chain(s, by_id)
            for at, until, user, reply in history.exchanges(s["id"]):
                user, reply = mask(user), mask(reply)
                # the same words in the same conversation: saved live, imported before, or carried over by a compression
                who = whose[s["id"]]
                if worth_keeping(user, reply) and not store.has(who, pieces, user) and not store.was_forgotten(s["id"], pieces, at, until):
                    store.add(who, s["id"], f"{user}\n{reply}".strip(), datetime.fromtimestamp(at, timezone.utc))
                    added += 1
        say(f"Added {added} turns. They can already be found by words.")
        if left := store.pending():
            say(f"Preparing {left} turns for search by meaning. You can stop with Ctrl-C and go on later.")
            store.embed_pending(embedder, each=lambda done: say(f"  {done} of {left}"))
        say("Done.")
        return 0
    except sqlite3.DatabaseError as exc:
        say(f"The history could not be read ({exc}). What is done stays. Run the command again to finish.")
        return 1
    except KeyboardInterrupt:
        say("Stopped. What is done stays. Run the command again to finish.")
        return 130
    finally:
        history.con.close()
        if store:
            store.close()
