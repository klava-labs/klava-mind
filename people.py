"""Whose memory a conversation belongs to, and what in it is worth keeping. Live messages and old ones follow the same rules."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hermes_sdk.memory import is_trivial_prompt

LOCAL = {"cli", "tui", "gui", "desktop", "acp", "local"}  # the surfaces on this machine; "local" is what Hermes stores for them
PRIVATE = {"dm", "private", "direct"}


def plain(content: Any) -> str:
    """The words of a message. Of a message with a picture the text parts stay, the picture does not. Half an emoji, which SQLite refuses, becomes "?"."""
    if isinstance(content, list):
        content = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content.encode("utf-8", "replace").decode("utf-8").strip() if isinstance(content, str) else ""


def person_key(session_id: str = "", **kw: Any) -> str:
    """Whose memory this is. Unless it is certain who is writing, and in private, the memory is not a person's."""
    user, chat = kw.get("user_id") or kw.get("user_id_alt"), kw.get("chat_id")
    remote = bool(user or chat or kw.get("gateway_session_key") or str(kw.get("chat_type") or "dm") not in PRIVATE)
    platform = str(kw.get("platform") or ("unknown" if remote else "cli"))
    if platform in LOCAL - {"local"} and not remote:
        return "owner"
    if platform in LOCAL and str(user).startswith(("uid:", "sid:")) and str(chat).startswith("local-") and str(kw.get("chat_type")) in PRIVATE:
        return "owner"  # a chat the gateway runs for the account it runs under: the same person in the terminal and in the app
    if user and (str(kw.get("chat_type") or "") in PRIVATE or (not kw.get("chat_type") and str(chat) == str(user))):
        return f"{platform}:user:{user}"
    if chat := chat or kw.get("gateway_session_key"):
        return f"{platform}:chat:{chat}"
    return f"{platform}:session:{session_id}"


def linked(home: Path, key: str) -> str:
    """people.json maps accounts to one person: {"telegram:user:123": "owner"}. Unlisted accounts stay apart."""
    path = home / "people.json"
    if not path.exists():
        return key
    people = json.loads(path.read_text("utf-8"))
    if not isinstance(people, dict) or not all(isinstance(v, str) and v for v in people.values()):
        raise ValueError(f"{path}: expected accounts and names, like {{\"telegram:user:123\": \"owner\"}}")
    return people.get(key, key)


def worth_keeping(user: str, reply: str) -> bool:
    size = len(f"{user}\n{reply}".strip())
    return size >= 25 and not (is_trivial_prompt(user) and size < 200)
