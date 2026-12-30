"""Everything Klava Mind keeps: one SQLite file with the turns, two word indexes and the vectors."""
from __future__ import annotations

import math
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .words import stems

HEAD = 700  # characters of a turn that work as its card
SCHEMA = """
create table if not exists turns(
    id integer primary key autoincrement, person text not null, session text not null, at text not null,
    text text not null, head_vec blob, full_vec blob);
create index if not exists turns_person on turns(person, id);
create index if not exists turns_session on turns(session);
create virtual table if not exists head_words using fts5(stems, content='', contentless_delete=1);
create virtual table if not exists full_words using fts5(stems, content='', contentless_delete=1);
create table if not exists hidden(id integer primary key, at text not null);
create table if not exists facts(id integer primary key autoincrement, turn integer not null, text text not null, vec blob not null);
create index if not exists facts_turn on facts(turn);
create table if not exists read_in(turn integer primary key, reading integer not null);
create index if not exists read_in_reading on read_in(reading);
create table if not exists notes(id integer primary key autoincrement, turn integer not null, text text not null);
create index if not exists notes_turn on notes(turn);
create table if not exists heard_in(turn integer primary key, reading integer not null);
create index if not exists heard_in_reading on heard_in(reading);
create table if not exists rules(id integer primary key autoincrement, person text not null, text text not null);
create table if not exists rests_on(rule integer not null, turn integer not null);
create table if not exists dropped(person text not null, text text not null, unique(person, text));
create table if not exists unsettled(person text primary key, version integer not null);
create table if not exists forgotten(person text not null, session text not null, at text not null);
create table if not exists state(one integer primary key check(one=1), version integer not null);
insert or ignore into state values(1, 0);
"""


def head_of(text: str) -> tuple[str, str]:
    """(words to index, text to embed) of a turn's card: its first line and its opening."""
    title, opening = " ".join(text.split("\n", 1)[0].split())[:90], " ".join(text.split())[:HEAD]
    return title + "\n" + opening, (title + "\n" + opening)[:2000]


class Store:
    """Connections are per thread, writes are serialized: Hermes calls a provider from several threads."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.parent.chmod(0o700)
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))  # before SQLite: its -wal and -shm copy these rights
        self.path.chmod(0o600)
        self._local, self._write, self._all = threading.local(), threading.Lock(), set()
        self.con().executescript(SCHEMA)
        with self._write, self.con() as con:
            if con.execute("select 1 from sqlite_master where name='read_turns'").fetchone():  # facts from before a reading was noted: read again
                con.execute("delete from facts")
                con.execute("drop table read_turns")

    def con(self) -> sqlite3.Connection:
        con = getattr(self._local, "con", None)
        if con is None:
            con = self._local.con = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            con.execute("pragma journal_mode=wal")
            con.execute("pragma secure_delete=on")
            self._all.add(con)
        return con

    @contextmanager
    def visit(self):
        """For threads that come and go: whatever connection this one has is closed on the way out."""
        try:
            yield self
        finally:
            if con := self._local.__dict__.pop("con", None):
                self._all.discard(con)
                con.close()

    def add(self, person: str, session: str, text: str, at: datetime | None = None) -> int:
        at = (at or datetime.now(timezone.utc)).astimezone(timezone.utc)
        with self._write, self.con() as con:
            i = con.execute("insert into turns(person, session, at, text) values(?,?,?,?)",
                            (person, session, at.isoformat(timespec="seconds"), text)).lastrowid
            con.execute("insert into head_words(rowid, stems) values(?,?)", (i, stems(head_of(text)[0])))
            con.execute("insert into full_words(rowid, stems) values(?,?)", (i, stems(text)))
            self._changed(con)
        return int(i or 0)

    def has(self, person: str, sessions: tuple[str, ...], opening: str) -> bool:
        """Is a turn that starts with these words already kept for one of these sessions?"""
        return self.con().execute(f"select 1 from turns where session in ({','.join('?' * len(sessions))}) and person=? and (text=? or substr(text, 1, ?)=?)",
                                  (*sessions, person, opening, len(opening) + 1, opening + "\n")).fetchone() is not None

    def was_forgotten(self, session: str, sessions: tuple[str, ...], at: float, until: float) -> bool:
        """Was the turn hidden or erased that began at ``at``, before the next one at ``until``? An imported turn is dated by its first
        message, a live one when Hermes started it (by its end, if that was not seen), so allow two seconds. In the other pieces of the conversation, look no further than an hour. Whose it was does not matter: accounts can be linked later, sessions stay the same."""
        first, last = math.floor(at) - 2, max(math.floor(min(until, 32503680000)), math.floor(at) + 1)
        iso = lambda t: datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")  # noqa: E731
        return self.con().execute("select 1 from (select session, at from forgotten union all select session, at from turns where id in (select id from hidden)) "
                                  f"where at>=? and ((session=? and at<?) or (session in ({','.join('?' * len(sessions))}) and at<?))",
                                  (iso(first), session, iso(last), *sessions, iso(min(last, first + 3602)))).fetchone() is not None

    def pending(self) -> int:
        return self.con().execute("select count(*) from turns where full_vec is null").fetchone()[0]

    def embed_pending(self, embedder, batch: int = 32, each=lambda done: None) -> int:
        """Vectors come after the write, so a slow model never delays or loses a turn."""
        done = 0
        while rows := self.con().execute("select id, text from turns where full_vec is null limit ?", (batch,)).fetchall():
            vecs = embedder.passages([head_of(t)[1] for _, t in rows] + [t for _, t in rows])
            with self._write, self.con() as con:
                con.executemany("update turns set head_vec=?, full_vec=? where id=?",
                                [(vecs[n].tobytes(), vecs[len(rows) + n].tobytes(), i) for n, (i, _) in enumerate(rows)])
                self._changed(con)
            done += len(rows)
            each(done)
        return done

    def hide(self, person: str, ids: list[int]) -> int:
        """Put turns out of sight: only the person's own, and only until they are restored or erased."""
        with self._write, self.con() as con:
            at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            gone = [i for i in ids if con.execute("insert or ignore into hidden select id, ? from turns where id=? and person=?", (at, i, person)).rowcount]
            for i in gone:
                same = [i] + [t for t, in con.execute("select turn from read_in where reading=(select reading from read_in where turn=?)", (i,))]
                con.executemany("delete from facts where turn=?", [(t,) for t in same])
                con.executemany("delete from read_in where turn=?", [(t,) for t in same])
                same = [i] + [t for t, in con.execute("select turn from heard_in where reading=(select reading from heard_in where turn=?)", (i,))]
                for t in same:
                    if con.execute("delete from notes where turn=?", (t,)).rowcount:
                        self._unsettle(con, person)
                    con.execute("delete from heard_in where turn=?", (t,))
                    self._unrule(con, "id in (select rule from rests_on where turn=?)", (t,))
            self._changed(con)
        return len(gone)

    def hidden(self) -> list[tuple[int, str, str, str]]:
        return self.con().execute("select id, person, turns.at, text from turns join hidden using(id) order by id").fetchall()

    def restore(self, ids: list[int]) -> int:
        with self._write, self.con() as con:
            n = sum(con.execute("delete from hidden where id=?", (i,)).rowcount for i in ids)
            self._changed(con)
        return n

    def erase(self, ids: list[int]) -> int:
        """Delete hidden turns for good, text and indexes together.

        What stays is whose, in which session and when, without a word of it: otherwise the next import would bring it back."""
        n = 0
        with self._write, self.con() as con:
            for i in ids:
                if con.execute("delete from hidden where id=?", (i,)).rowcount:
                    con.execute("insert into forgotten select person, session, at from turns where id=?", (i,))
                    for table, key in (("turns", "id"), ("head_words", "rowid"), ("full_words", "rowid")):
                        con.execute(f"delete from {table} where {key}=?", (i,))
                    n += 1
            for table in ("head_words", "full_words"):
                con.execute(f"insert into {table}({table}) values('optimize')")  # rewrites the index without the deleted words
            self._changed(con)
        self.con().execute("pragma wal_checkpoint(truncate)").fetchall()
        return n

    # -- facts, only if the person connected a model (see facts.py) ------------

    def people(self) -> list[str]:
        return [p for p, in self.con().execute("select distinct person from turns order by person")]

    def unread(self, person: str) -> list[tuple[int, str, str]]:
        return self.con().execute("select id, at, text from turns where person=? and id not in (select turn from read_in) and id not in (select id from hidden) order by id", (person,)).fetchall()

    def learned(self, turns: list[int], facts: list[tuple[int, str]], vecs) -> bool:
        """Keep the facts of one reading. Not if, while the model was reading, a turn was forgotten or another run read it."""
        with self._write, self.con() as con:
            con.execute("begin immediate")
            free = "id not in (select turn from read_in) and id not in (select id from hidden)"
            if con.execute(f"select count(*) from turns where id in ({','.join('?' * len(turns))}) and {free}", turns).fetchone()[0] != len(turns):
                return False
            reading = con.execute("select coalesce(max(reading), 0) + 1 from read_in").fetchone()[0]
            con.executemany("insert into read_in values(?,?)", [(i, reading) for i in turns])
            con.executemany("insert into facts(turn, text, vec) values(?,?,?)", [(turn, words, vec.tobytes()) for (turn, words), vec in zip(facts, vecs)])
            self._changed(con)
        return True

    def facts(self, person: str, sessions: list[str]) -> list[tuple[int, str, str, bytes]]:
        """(turn, when it was said, the fact, its vector) from these conversations of this person."""
        return self.con().execute(f"select turn, at, facts.text, vec from facts join turns on turns.id=turn where person=? and session in ({','.join('?' * len(sessions))}) "
                                  "and turn not in (select id from hidden) order by facts.id", (person, *sessions)).fetchall()

    # -- rules, likewise (see rules.py) -----------------------------------------

    @staticmethod
    def _unsettle(con: sqlite3.Connection, person: str) -> None:
        """This person's notes are no longer the ones the rules were made of."""
        con.execute("insert into unsettled values(?, 1) on conflict(person) do update set version = version + 1", (person,))

    @staticmethod
    def _unrule(con: sqlite3.Connection, where: str, values: tuple) -> int:
        n = con.execute(f"delete from rules where {where}", values).rowcount
        con.execute("delete from rests_on where rule not in (select id from rules)")
        return n

    def unheard(self, person: str) -> list[tuple[int, str, str]]:
        return self.con().execute("select id, at, text from turns where person=? and id not in (select turn from heard_in) and id not in (select id from hidden) order by id", (person,)).fetchall()

    def heard(self, turns: list[int], notes: list[tuple[int, str]]) -> bool:
        """Keep the notes of one reading, under the same conditions as facts."""
        with self._write, self.con() as con:
            con.execute("begin immediate")
            free = "id not in (select turn from heard_in) and id not in (select id from hidden)"
            people = con.execute(f"select person, count(*) from turns where id in ({','.join('?' * len(turns))}) and {free} group by person", turns).fetchall()
            if sum(n for _, n in people) != len(turns):
                return False
            reading = con.execute("select coalesce(max(reading), 0) + 1 from heard_in").fetchone()[0]
            con.executemany("insert into heard_in values(?,?)", [(i, reading) for i in turns])
            con.executemany("insert into notes(turn, text) values(?,?)", notes)
            for person, _ in people if notes else []:
                self._unsettle(con, person)
        return True

    def notes_to_settle(self, person: str) -> tuple[int | None, list[tuple[int, str, str, str]]]:
        """(version, [(turn, session, when, note)]) if the notes changed since the rules were made, else (None, [])."""
        version = self.con().execute("select version from unsettled where person=?", (person,)).fetchone()
        return (version[0], self.con().execute("select turn, session, at, notes.text from notes join turns on turns.id=turn where person=? and turn not in (select id from hidden) order by turn, notes.id", (person,)).fetchall()) if version else (None, [])

    def settle(self, person: str, version: int, rules: list[tuple[str, list[int]]]) -> bool:
        """Put the new list in place of the old one. Not if the notes changed while the model was thinking."""
        with self._write, self.con() as con:
            con.execute("begin immediate")
            if not con.execute("delete from unsettled where person=? and version=?", (person, version)).rowcount:
                return False
            self._unrule(con, "person=?", (person,))
            for text, turns in rules:
                rule = con.execute("insert into rules(person, text) values(?,?)", (person, text)).lastrowid
                con.executemany("insert into rests_on values(?,?)", [(rule, t) for t in turns])
        return True

    def rules(self, person: str) -> list[tuple[int, str]]:
        return self.con().execute("select id, text from rules where person=? order by id", (person,)).fetchall()

    def dropped(self, person: str) -> list[str]:
        return [t for t, in self.con().execute("select text from dropped where person=? order by rowid", (person,))]

    def drop_rule(self, i: int) -> int:
        with self._write, self.con() as con:
            con.execute("insert or ignore into dropped select person, text from rules where id=?", (i,))
            return self._unrule(con, "id=?", (i,))

    @staticmethod
    def _changed(con: sqlite3.Connection) -> None:
        con.execute("update state set version = version + 1")

    def version(self) -> int:
        """Grows with every write from any session or process: each session has its own Store on this file."""
        return self.con().execute("select version from state").fetchone()[0]

    def words(self, table: str, query: str) -> dict[int, float]:
        assert table in ("head_words", "full_words")
        if not query:
            return {}
        return dict(self.con().execute(f"select rowid, -bm25({table}) from {table} where {table} match ?", (query,)))

    def vectors(self, person: str) -> tuple[np.ndarray, list[str], list[str], np.ndarray, np.ndarray]:
        rows = self.con().execute("select id, session, at, head_vec, full_vec from turns where person=? and id not in (select id from hidden) order by id", (person,)).fetchall()
        blank = np.zeros(384, np.float32)
        mat = lambda k: np.vstack([np.frombuffer(r[k], np.float32) if r[k] else blank for r in rows]) if rows else np.zeros((0, 384), np.float32)  # noqa: E731
        return np.array([r[0] for r in rows], np.int64), [r[1] for r in rows], [r[2] for r in rows], mat(3), mat(4)

    def texts(self, person: str, ids: list[int]) -> dict[int, str]:
        return dict(self.con().execute(f"select id, text from turns where person=? and id not in (select id from hidden) and id in ({','.join('?' * len(ids))})", (person, *ids)))

    def close(self) -> None:
        self._local = threading.local()  # a thread that comes back gets a new connection, not a closed one
        while self._all:
            self._all.pop().close()


def view(text: str, head: int = 1900, tail: int = 500) -> str:
    """A turn short enough to show: long answers keep their beginning and end."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text if len(text) <= head + tail else text[:head] + "\n[…]\n" + text[-tail:]
