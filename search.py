"""Ranking: four independent views of every turn, added up, then nudged by the date the question names."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo

import numpy as np

from .dates import window
from .store import Store
from .words import match_query

_NOW = re.compile(r"\b(сейчас|текущ|актуальн|последн|теперь|на данный момент|current|latest)\w*", re.I)
DATE_BONUS = 1.0    # a turn from the days the question names; the views themselves add up to at most 4
SAME_SESSION = 0.6  # each further turn of a conversation already shown counts for less


@dataclass(frozen=True)
class Hit:
    id: int
    session: str
    at: str
    score: float
    meaning: float  # similarity of the card, 0..1
    agree: bool     # best both by meaning and by words


def scaled(s: np.ndarray, dense: bool) -> np.ndarray:
    """0..1 per view. Similarities sit in a narrow band, so they are measured above their median."""
    if not len(s) or s.max() <= 0:
        return np.zeros(len(s))
    floor = float(np.median(s[s > 0])) if dense else 0.0
    return np.clip((s - floor) / (float(s.max()) - floor + 1e-6), 0, 1)


class Searcher:
    def __init__(self, store: Store, embedder, zone: tzinfo = timezone.utc) -> None:
        self.store, self.embedder, self.zone = store, embedder, zone
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _load(self, person: str) -> tuple:
        with self._lock:
            hit = self._cache.get(person)
            if hit is None or hit[0] != self.store.version:
                version = self.store.version
                ids, sessions, at, head, full = self.store.vectors(person)
                days = np.array([datetime.fromisoformat(a).astimezone(self.zone).date().toordinal() for a in at], np.int64)
                hit = self._cache[person] = (version, ids, sessions, at, days, head, full, {int(i): n for n, i in enumerate(ids)})
            return hit

    def search(self, query: str, person: str, k: int = 5, *, now: datetime | None = None, exclude: str = "") -> list[Hit]:
        """``exclude`` drops one session: the conversation the agent is already looking at."""
        _, ids, sessions, at, days, head, full, place = self._load(person)
        if not len(ids):
            return []
        q = self.embedder.query(query)
        words = match_query(query)

        def lexical(table: str) -> np.ndarray:
            s = np.zeros(len(ids))
            for i, v in self.store.words(table, words).items():
                if i in place:
                    s[place[i]] = v
            return s

        near, spoken = head @ q, lexical("head_words")
        total = scaled(near, True) + scaled(spoken, False) + scaled(full @ q, True) + scaled(lexical("full_words"), False)
        agree = int(np.argmax(near)) == int(np.argmax(spoken)) and spoken.max() > 0
        today = (now or datetime.now(timezone.utc)).astimezone(self.zone).date()
        if span := window(query, today):
            total = total + DATE_BONUS * ((days >= span[0].toordinal()) & (days <= span[1].toordinal()))
        elif _NOW.search(query):
            total = total * np.where(days >= days.max() - 30, 1.08, 1.0)
        out: list[Hit] = []
        seen: dict[str, int] = {}
        order = [n for n in np.argsort(-(total + 1e-6 * near), kind="stable") if not exclude or sessions[n] != exclude][:max(k * 8, 40)]
        while order and len(out) < k:
            n = max(order, key=lambda m: total[m] * SAME_SESSION ** seen.get(sessions[m], 0))
            order.remove(n)
            seen[sessions[n]] = seen.get(sessions[n], 0) + 1
            out.append(Hit(int(ids[n]), sessions[n], at[n], round(float(total[n]), 4), round(float(near[n]), 4),
                           agree and n == int(np.argmax(near))))
        return out
