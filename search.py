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


FACTS = 20                 # facts shown next to what the search tool found
SURE, AGREED = 0.86, 0.84  # similarity that counts on its own / together with the keyword search
FIRST, SHOWN = 3, 5        # how many of the best may decide that memory speaks at all; how many it then offers at most
NEAR = 0.08                # how far behind the closest turn its neighbours may be


def worth_offering(hits: list[Hit]) -> list[Hit]:
    """What to put before a reply unasked, oldest first. One sure hit brings its neighbours: alone, it may be the old answer to a question that has a newer one."""
    if not any(h.meaning >= SURE or (h.agree and h.meaning >= AGREED) for h in hits[:FIRST]):
        return []
    closest = max(h.meaning for h in hits[:SHOWN])
    return sorted((h for h in hits[:SHOWN] if h.meaning >= closest - NEAR), key=lambda h: h.at)


class Searcher:
    def __init__(self, store: Store, embedder, zone: tzinfo = timezone.utc) -> None:
        self.store, self.embedder, self.zone = store, embedder, zone
        self._cache: dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _load(self, person: str) -> tuple:
        with self._lock:
            hit, version = self._cache.get(person), self.store.version()
            if hit is None or hit[0] != version:
                ids, sessions, at, head, full = self.store.vectors(person)
                days = np.array([datetime.fromisoformat(a).astimezone(self.zone).date().toordinal() for a in at], np.int64)
                hit = self._cache[person] = (version, ids, sessions, at, days, head, full, {int(i): n for n, i in enumerate(ids)})
            return hit

    def search(self, query: str, person: str, k: int = 5, *, now: datetime | None = None, exclude: str = "") -> list[Hit]:
        """``exclude`` drops one session: the conversation the agent is already looking at."""
        _, ids, sessions, at, days, head, full, place = self._load(person)
        if not len(ids):
            return []
        q = self.embedder.query(query) if self.embedder.ready() else None  # no model yet: the words are enough to search
        words = match_query(query)

        def lexical(table: str) -> np.ndarray:
            s = np.zeros(len(ids))
            for i, v in self.store.words(table, words).items():
                if i in place:
                    s[place[i]] = v
            return s

        blank = np.zeros(len(ids))
        near, whole = (blank, blank) if q is None else (head @ q, full @ q)
        spoken, said = lexical("head_words"), lexical("full_words")
        total = scaled(near, True) + scaled(spoken, False) + scaled(whole, True) + scaled(said, False)
        agree = q is not None and int(np.argmax(near)) == int(np.argmax(spoken)) and spoken.max() > 0
        today = (now or datetime.now(timezone.utc)).astimezone(self.zone).date()
        if span := window(query, today):
            total = total + DATE_BONUS * ((days >= span[0].toordinal()) & (days <= span[1].toordinal()))
        elif _NOW.search(query):
            total = total * np.where(days >= days.max() - 30, 1.08, 1.0)
        order = [n for n in np.argsort(-(total + 1e-6 * near), kind="stable")
                 if (not exclude or sessions[n] != exclude) and (q is not None or total[n] > 0)][:k]
        return [Hit(int(ids[n]), sessions[n], at[n], round(float(total[n]), 4), round(float(near[n]), 4),
                    agree and n == int(np.argmax(near))) for n in order]

    def facts(self, query: str, person: str, hits: list[Hit]) -> list[tuple[int, str, str]]:
        """(turn, when it was said, the fact) closest to the question, from the conversations the search has found, oldest first."""
        rows = self.store.facts(person, list(dict.fromkeys(h.session for h in hits))) if hits and self.embedder.ready() else []
        if not rows:
            return []
        near = np.vstack([np.frombuffer(r[3], np.float32) for r in rows]) @ self.embedder.query(query)
        return [rows[n][:3] for n in sorted(np.argsort(-near, kind="stable")[:FACTS], key=lambda n: (rows[n][1], n))]
