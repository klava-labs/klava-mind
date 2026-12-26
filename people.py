"""Whose memory a conversation belongs to, and what in it is worth keeping. Live messages and old ones follow the same rules."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hermes_sdk.memory import is_trivial_prompt

LOCAL = {"cli", "tui", "gui", "desktop", "acp"}  # the person at this machine
PRIVATE = {"dm", "private", "direct"}


def person_key(session_id: str = "", **kw: Any) -> str:
    """Whose memory this is. Unless it is certain who is writing, and in private, the memory is not a person's."""
    user, chat = kw.get("user_id") or kw.get("user_id_alt"), kw.get("chat_id")
    remote = bool(user or chat or kw.get("gateway_session_key") or str(kw.get("chat_type") or "dm") not in PRIVATE)
    platform = str(kw.get("platform") or ("unknown" if remote else "cli"))
    if platform in LOCAL and not remote:
        return "owner"
    if user and (str(kw.get("chat_type") or "") in PRIVATE or (not kw.get("chat_type") and str(chat) == str(user))):
        return f"{platform}:user:{user}"
    if chat := chat or kw.get("gateway_session_key"):
        return f"{platform}:chat:{chat}"
    return f"{platform}:session:{session_id}"


def linked(home: Path, key: str) -> str:
    """people.json maps accounts to one person: {"telegram:user:123": "owner"}. Unlisted accounts stay apart."""
    path = home / "people.json"
    return str(json.loads(path.read_text("utf-8")).get(key, key)) if path.exists() else key


def worth_keeping(user: str, reply: str) -> bool:
    size = len(f"{user}\n{reply}".strip())
    return size >= 25 and not (is_trivial_prompt(user) and size < 200)
