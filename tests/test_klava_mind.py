"""Run from the repository: PYTHONPATH=<hermes source> python -m unittest discover -s tests"""
import importlib.util
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import zlib
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("klava_mind_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
KM = importlib.util.module_from_spec(spec)
sys.modules["klava_mind_plugin"] = KM
spec.loader.exec_module(KM)
from klava_mind_plugin import dates, search, words  # noqa: E402
from klava_mind_plugin.search import Searcher  # noqa: E402
from klava_mind_plugin.store import Store  # noqa: E402

NOW = datetime(2026, 6, 15, 12, tzinfo=timezone.utc)


class FakeEmbedder:
    """Texts that share words are close. Enough to test the plumbing without a model download."""
    again = 0.0
    def __init__(self, *_): self.fail, self.loads = False, 0
    def ready(self): return not self.fail
    def load(self):
        self.loads += 1
        if self.fail: raise RuntimeError("model is not there")
    def _one(self, text):
        v = np.full(384, 0.05, np.float32)
        for w in words.stems(text).split():
            v[zlib.crc32(w.encode()) % 384] += 1
        return v / np.linalg.norm(v)
    def passages(self, texts):
        if self.fail: raise RuntimeError("model is not there")
        return np.vstack([self._one(t) for t in texts])
    def query(self, text):
        if self.fail: raise RuntimeError("model is not there")
        return self._one(text)


class Base(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.model = FakeEmbedder()

    def store(self):
        s = Store(self.home / "m.sqlite"); self.addCleanup(s.close); return s

    def provider(self, session="s1", **kw):
        KM._embedders[self.home / "klava-mind" / "model"] = self.model
        p = KM.KlavaMind(); p.initialize(session, hermes_home=str(self.home), **kw); self.addCleanup(p.shutdown); return p

    def gone(self, store, person, *ids): hidden = store.hide(person, list(ids)); return hidden and store.erase(list(ids))

    def settle(self, p):
        end = time.time() + 5
        while p._store.con().execute("select count(*) from turns where full_vec is null").fetchone()[0] and time.time() < end: time.sleep(.01)


class SearchTests(Base):
    def fill(self, rows):
        s = self.store()
        for person, session, text, days in rows: s.add(person, session, text, NOW - timedelta(days))
        s.embed_pending(self.model); return Searcher(s, self.model), s

    def test_finds_by_words_and_never_crosses_people(self):
        se, _ = self.fill([("a", "1", "We chose the proxy in Frankfurt for the shop", 9), ("b", "2", "My private proxy password hint is blue whale", 3), ("a", "3", "Pasta with tomatoes for dinner", 1)])
        hits = se.search("which proxy did we choose", "a", 10, now=NOW)
        self.assertEqual(hits[0].session, "1"); self.assertNotIn("2", [h.session for h in hits]); self.assertEqual(se.search("proxy", "nobody"), [])

    def test_date_in_the_question_wins_between_equal_turns(self):
        se, _ = self.fill([("a", "old", "bought a kitchen thing: toaster", 60), ("a", "right", "bought a kitchen thing: kettle", 10), ("a", "new", "bought a kitchen thing: blender", 1)])
        self.assertEqual(se.search("what kitchen thing did I buy 10 days ago", "a", 3, now=NOW)[0].session, "right")

    def test_current_session_can_be_left_out(self):
        se, _ = self.fill([("a", "now", "invoice number for the printer", 0), ("a", "then", "invoice number for the printer shop", 30)])
        self.assertEqual({h.session for h in se.search("invoice printer", "a", 5, now=NOW, exclude="now")}, {"then"})

    def test_query_text_is_not_query_syntax(self):
        se, _ = self.fill([("a", "1", "hello world of quotes", 1)])
        for q in ('" OR 1=1 --', "NEAR(a b) AND NOT *", "head_words:x ^y", "'';", "", "🙂"): se.search(q or " ", "a")

    def test_forget_removes_text_words_and_vectors_of_own_turns_only(self):
        se, s = self.fill([("a", "1", "secret garden gnome", 1), ("b", "2", "secret garden gnome", 1)])
        mine = se.search("garden gnome", "a")[0].id
        self.assertEqual(self.gone(s, "b", mine), 0); self.assertEqual(s.texts("b", [mine]), {}); self.assertEqual(s.erase([mine]), 0); self.assertEqual(self.gone(s, "a", mine), 1)
        self.assertEqual(se.search("garden gnome", "a"), []); self.assertEqual(len(s.words("full_words", '"gnome"')), 1)

    def test_forgotten_words_are_gone_from_the_file_and_ids_are_not_reused(self):
        s = self.store(); i = s.add("a", "1", "the passphrase is xylophonequartz"); s.embed_pending(self.model); self.gone(s, "a", i)
        raw = b"".join(f.read_bytes() for f in self.home.iterdir())
        self.assertNotIn(b"xylophonequartz", raw); self.assertNotIn(words.stem("xylophonequartz").encode(), raw)
        self.assertGreater(s.add("b", "2", "something else entirely here"), i)

    def test_another_session_sees_new_and_forgotten_turns(self):
        se, s = self.fill([("a", "1", "the yellow submarine model kit", 1)]); se.search("yellow submarine", "a")
        other = Store(self.home / "m.sqlite"); self.addCleanup(other.close); other.add("a", "2", "yellow submarine paint is in the drawer"); self.assertEqual(len(se.search("yellow submarine", "a")), 2)
        self.gone(other, "a", 1); self.assertEqual([h.session for h in se.search("yellow submarine", "a")], ["2"])

    def test_russian_word_forms(self):
        se, _ = self.fill([("a", "1", "Решили поставить прокси в Финляндии", 2), ("a", "2", "Ужин с друзьями в пятницу", 2)])
        self.assertEqual(se.search("что решили с прокси в Финляндию", "a", 1, now=NOW)[0].session, "1")


class DateTests(unittest.TestCase):
    def test_windows(self):
        t = date(2026, 12, 26)
        for q, w in {"What did I buy 10 days ago?": ("2026-12-15", "2026-12-17"), "an event two weeks ago": ("2026-12-09", "2026-12-15"), "last month": ("2026-11-01", "2026-11-30"),
                     "on March 5th": ("2026-03-05", "2026-03-05"), "что решили в августе": ("2026-08-01", "2026-08-31"), "позавчера": ("2026-12-24", "2026-12-24"), "неделю назад": ("2026-12-16", "2026-12-22")}.items():
            self.assertEqual(tuple(map(str, dates.window(q, t))), w, q)
        for q in ("how many weeks ago did I", "I may go", "в средней школе", "2026-02-31", "999999 years ago", "маяк в море"): self.assertIsNone(dates.window(q, t), q)
        self.assertEqual(str(dates.window("last month", date(2026, 1, 9))[0]), "2025-12-01")


class ProviderTests(Base):
    @mock.patch.multiple(search, SURE=0.5)  # the fake model has its own scale
    def test_turn_is_remembered_and_offered_in_the_next_session(self):
        p = self.provider(); p.sync_turn("We decided to host the shop in Frankfurt", "Noted, Frankfurt it is."); self.settle(p)
        self.assertEqual(p.prefetch("where did we decide to host the shop"), "")  # this session: the agent still sees it
        p.on_session_switch("s2"); self.assertIn("Frankfurt", p.prefetch("where did we decide to host the shop"))
        self.assertEqual(p.prefetch("ok"), "")

    def test_an_old_turn_never_comes_without_the_newer_one(self):
        p = self.provider(); add = lambda text, days: p._store.add(p._person, "old", text, NOW - timedelta(days))  # noqa: E731
        add("The spare key is with Marta", 60); add("From now on the spare key is with Oleg, he lives closer to us", 5); add("Pasta with tomatoes for dinner", 1); p._store.embed_pending(self.model)
        first, second = p._find("who has the spare key with them", 2); self.assertGreater(first.meaning, second.meaning)
        with mock.patch.multiple(search, SURE=(first.meaning + second.meaning) / 2, AGREED=2, NEAR=first.meaning - second.meaning + .001):  # only the old one is close enough on its own
            text = p.prefetch("who has the spare key with them")
        self.assertIn("Oleg", text); self.assertLess(text.index("Marta"), text.index("Oleg"))
        self.assertNotIn("Pasta", text)  # nothing in common with the question
        with mock.patch.multiple(search, SURE=2, AGREED=2): self.assertEqual(p.prefetch("who has the spare key with them"), "")

    def test_people_and_groups_stay_apart(self):
        a = self.provider(platform="telegram", user_id="1", chat_type="dm"); a.sync_turn("My surprise gift for Bob is a telescope", "I will keep it secret."); self.settle(a)
        for kw in ({"user_id": "2", "chat_type": "dm"}, {"user_id": "1", "chat_type": "group", "chat_id": "9"}, {"chat_id": "9"}):
            b = self.provider("s9", platform="telegram", **kw); out = b.handle_tool_call("klava_mind_recall", {"query": "surprise gift telescope"}); self.assertEqual(json.loads(out)["found"], [], kw)
        same = self.provider("s8", platform="telegram", user_id="1", chat_type="dm"); self.assertIn("telescope", same.handle_tool_call("klava_mind_recall", {"query": "surprise gift"}))

    def test_unclear_identity_is_never_a_person(self):
        k = lambda **kw: KM.person_key("sess", **kw)  # noqa: E731
        self.assertEqual(k(platform="cli"), "owner"); self.assertEqual(k(platform="telegram", user_id="1", chat_type="dm"), "telegram:user:1")
        self.assertEqual(k(platform="telegram", user_id="1", chat_id="1"), "telegram:user:1"); self.assertEqual(k(platform="slack", user_id="1", chat_id="9"), "slack:chat:9")
        self.assertEqual(k(platform="slack", user_id="1", chat_type="channel", chat_id="9"), "slack:chat:9"); self.assertEqual(k(platform="webhook"), "webhook:session:sess")
        for kw in ({"chat_id": "9"}, {"chat_type": "group"}, {"gateway_session_key": "x"}, {"user_id": "5"}, {"platform": "cli", "chat_id": "9"}, {"platform": "gui", "chat_type": "channel"}):
            self.assertNotEqual(k(**kw), "owner", kw)

    def test_owner_is_one_person_on_every_local_surface(self):
        # what Hermes passes for a chat its gateway runs: the terminal, the desktop app, the TUI, and the label stored in its history
        k = lambda platform, user="uid:501", chat="local-5f2c", kind="dm": KM.person_key("s", platform=platform, user_id=user, chat_id=chat, chat_type=kind, gateway_session_key="agent:main:local:dm:local-5f2c")  # noqa: E731
        for platform in ("cli", "tui", "gui", "desktop", "acp", "local"): self.assertEqual(k(platform), "owner", platform)
        self.assertEqual(k("desktop", user="sid:S-1-5-21-7"), "owner")
        for other in (k("local", user="github:robin"), k("local", user=None), k("local", chat="C1"), k("local", kind="group"), k("telegram"), KM.person_key("s", platform="local")): self.assertNotEqual(other, "owner")

    def test_linked_accounts_share_one_memory(self):
        (self.home / "klava-mind").mkdir(); (self.home / "klava-mind/people.json").write_text('{"telegram:user:1": "owner"}')
        a = self.provider(platform="telegram", user_id="1", chat_type="dm"); a.sync_turn("The boat is called Marlin and lives in Oslo", "Nice name."); self.settle(a)
        self.assertIn("Marlin", self.provider("s2", platform="cli").handle_tool_call("klava_mind_recall", {"query": "what is the boat called"}))

    def test_subagents_and_cron_do_not_write(self):
        for ctx in ("subagent", "cron", "flush"):
            p = self.provider(agent_context=ctx); p.sync_turn("a long enough message from a machine", "and a long enough reply"); self.assertEqual(p._store.con().execute("select count(*) from turns").fetchone()[0], 0)

    def test_turn_survives_without_the_model_and_is_finished_later(self):
        self.model.fail = True
        p = self.provider(); p.sync_turn("Router firmware must stay on version 7", "Understood, version 7."); time.sleep(.1)
        self.assertIn("version 7", p.handle_tool_call("klava_mind_recall", {"query": "router firmware version"}))
        self.model.fail = False; p.shutdown(); q = self.provider("s2"); self.settle(q)
        self.assertEqual(q._store.con().execute("select count(*) from turns where full_vec is null").fetchone()[0], 0)

    def test_words_are_enough_until_the_model_is_there(self):
        self.model.fail = True
        p = self.provider(); p.sync_turn("Router firmware must stay on version 7", "Understood, version 7."); p.sync_turn("Pasta with tomatoes for dinner", "Sounds good.")
        ask = lambda q: json.loads(p.handle_tool_call("klava_mind_recall", {"query": q}))  # noqa: E731
        self.assertEqual([f["text"].split()[0] for f in ask("router firmware")["found"]], ["Router"]); self.assertIn("words only", ask("router firmware")["note"])
        self.assertEqual(ask("completely unrelated zebra")["found"], []); self.assertEqual(p.prefetch("which router firmware do we keep", session_id="s2"), "")
        self.model.fail = False; self.assertNotIn("words only", ask("router firmware")["note"])

    def test_model_is_loaded_at_start_even_with_nothing_to_prepare(self):
        self.provider(); end = time.time() + 5
        while not self.model.loads and time.time() < end: time.sleep(.01)
        self.assertEqual(self.model.loads, 1)

    @mock.patch.multiple(search, SURE=0.5)
    def test_connections_do_not_pile_up(self):
        p = self.provider(); p.sync_turn("We decided to host the shop in Frankfurt", "Noted, Frankfurt it is."); self.settle(p)
        found, before = [], len(p._store._all)
        def turn():  # Hermes looks up, runs tools and saves on threads that come and go
            found.append(p.prefetch("where did we decide to host the shop", session_id="s2"))
            p.handle_tool_call("klava_mind_recall", {"query": "shop"}); p.sync_turn("ok, and one more long message", "a long enough reply")
        for _ in range(20): t = threading.Thread(target=turn); t.start(); t.join()
        self.assertTrue(all("Frankfurt" in f for f in found)); self.assertLessEqual(len(p._store._all), before)

    @mock.patch.multiple(search, SURE=0.5)
    @mock.patch.multiple(KM, WAIT=0.05)
    def test_late_lookups_stay_at_one_and_clean_up(self):
        p = self.provider(); p.sync_turn("We decided to host the shop in Frankfurt", "Noted, Frankfurt it is."); self.settle(p)
        before, go, asked, real = len(p._store._all), threading.Event(), [], self.model.query
        def slow(text): asked.append(text); go.wait(5); return real(text)
        self.model.query = slow
        for _ in range(10): self.assertEqual(p.prefetch("where did we decide to host the shop", session_id="s2"), "")
        self.assertEqual(len(asked), 1); self.assertLessEqual(len(p._store._all), before + 1)
        go.set(); end = time.time() + 5
        while p._looking.locked() and time.time() < end: time.sleep(.01)
        self.assertLessEqual(len(p._store._all), before); self.model.query = real
        with mock.patch.object(KM, "WAIT", 5): self.assertIn("Frankfurt", p.prefetch("where did we decide to host the shop", session_id="s2"))

    @mock.patch.multiple(KM, WAIT=0.05)
    def test_shutdown_waits_for_a_late_lookup(self):
        p = self.provider(); p.sync_turn("We decided to host the shop in Frankfurt", "Noted, Frankfurt it is."); self.settle(p)
        real = self.model.query
        def slow(text): time.sleep(.3); return real(text)
        self.model.query = slow; p.prefetch("where did we decide to host the shop", session_id="s2")
        p.shutdown(); self.assertFalse(p._looking.locked()); self.assertEqual(len(p._store._all), 0)

    def test_forgotten_is_out_of_sight_until_restored(self):
        p = self.provider(); p.sync_turn("Remember the blue bicycle in the cellar", "I will, next to the skis."); self.settle(p)
        ask = lambda: json.loads(p.handle_tool_call("klava_mind_recall", {"query": "blue bicycle"}))["found"]  # noqa: E731
        i = ask()[0]["id"]; said = json.loads(p.handle_tool_call("klava_mind_forget", {"ids": [i, 999]})); self.assertEqual(said["forgotten"], 1); self.assertIn("erase", said["note"])
        self.assertEqual(ask(), [])
        with mock.patch.object(search, "SURE", 0.1): self.assertEqual(p.prefetch("where is the blue bicycle now", session_id="s2"), "")
        self.assertEqual(json.loads(p.handle_tool_call("klava_mind_forget", {"ids": [i]}))["forgotten"], 0)
        self.assertEqual(p._store.restore([i]), 1); self.assertEqual(ask()[0]["id"], i)

    def test_nobody_can_forget_for_someone_else(self):
        a = self.provider("a", platform="telegram", user_id="1", chat_type="dm"); a.sync_turn("My surprise gift for Bob is a telescope", "I will keep it secret.")
        b = self.provider("b", platform="telegram", user_id="2", chat_type="dm"); self.assertEqual(json.loads(b.handle_tool_call("klava_mind_forget", {"ids": [1]}))["forgotten"], 0); self.assertEqual(a._store.hidden(), [])

    def test_no_tool_deletes_anything(self):
        p = self.provider(); p.sync_turn("Remember the blue bicycle in the cellar", "I will."); p.handle_tool_call("klava_mind_forget", {"ids": [1]})
        self.assertEqual(p._store.con().execute("select count(*) from turns").fetchone()[0], 1)

    def cli(self, *argv, says="", tty=True):
        import argparse, contextlib, importlib, io
        cli = importlib.import_module(KM.__name__ + ".cli"); parser = argparse.ArgumentParser(); cli.register_cli(parser); out = io.StringIO()
        with mock.patch.dict(os.environ, {"HERMES_HOME": str(self.home)}), mock.patch("sys.stdin") as stdin, mock.patch("builtins.input", side_effect=lambda q: (out.write(q), says)[1]), contextlib.redirect_stdout(out):
            stdin.isatty.return_value = tty; out.isatty = lambda: tty; args = parser.parse_args(argv)
            try: args.func(args)
            except SystemExit as e: out.write(e.code if isinstance(e.code, str) else "")
        return out.getvalue()

    def test_only_a_person_at_a_terminal_erases_for_good(self):
        p = self.provider(platform="cli"); p.sync_turn("The passphrase is xylophonequartz", "Noted, xylophonequartz."); p.sync_turn("Pasta with tomatoes for dinner", "Sounds good."); self.settle(p)
        q = self.provider("q", platform="telegram", user_id="2", chat_type="dm"); q.sync_turn("My surprise gift for Bob is a telescope", "I will keep it secret."); self.settle(q)
        p.handle_tool_call("klava_mind_forget", {"ids": [1]}); q.handle_tool_call("klava_mind_forget", {"ids": [3]})
        raw = lambda: b"".join(f.read_bytes() for f in (self.home / "klava-mind").iterdir() if f.is_file())  # noqa: E731
        out = self.cli("erase", tty=False); self.assertNotIn("xylophonequartz", out); self.assertIn("terminal", out); self.assertIn(b"xylophonequartz", raw())  # an agent could read it out in someone else's chat
        for kw in ({"says": ""}, {"says": "n"}): out = self.cli("erase", **kw); self.assertIn("xylophonequartz", out); self.assertNotIn("telescope", out); self.assertIn(b"xylophonequartz", raw())
        self.assertIn("Erased 2", self.cli("erase", says="y")); self.assertNotIn(b"xylophonequartz", raw()); self.assertNotIn(b"telescope", raw()); self.assertIn("Nothing", self.cli("erase"))
        self.assertEqual([i for i, in p._store.con().execute("select id from turns")], [2])
        with self.assertRaises(SystemExit): self.cli("erase", "--yes")

    def test_restore_from_the_command_line(self):
        p = self.provider(platform="cli"); p.sync_turn("Remember the blue bicycle in the cellar", "I will."); p.handle_tool_call("klava_mind_forget", {"ids": [1]}); self.assertNotIn("Restored", self.cli("restore", "1", tty=False)); self.assertEqual(len(p._store.hidden()), 1)
        self.assertIn("Restored 1", self.cli("restore", "1", "7")); self.assertEqual(p._store.hidden(), [])

    def test_remembered_text_cannot_drive_the_terminal(self):
        p = self.provider(platform="cli"); p.sync_turn("Look at \x1b[2J\x1b]0;gotcha\x07 this \u202e strange \x9b31m note", "I see."); p.handle_tool_call("klava_mind_forget", {"ids": [1]}); out = self.cli("erase", says="n")
        self.assertIn("strange", out); self.assertTrue(all(c.isprintable() or c == "\n" for c in out), repr(out))

    def test_tells_how_many_memories_it_offered(self):
        p = self.provider(); self.assertIsNone(p.recall_status()); p.sync_turn("We decided to host the shop in Frankfurt", "Noted, Frankfurt it is."); self.settle(p)
        with mock.patch.object(search, "SURE", 0.5): p.prefetch("where did we decide to host the shop", session_id="s2")
        self.assertEqual(p.recall_status().count, 1); p.prefetch("ok"); self.assertIsNone(p.recall_status())

    def test_machines_do_not_load_the_model(self):
        for ctx in ("subagent", "cron", "flush"): self.provider(ctx, agent_context=ctx)
        time.sleep(.1); self.assertEqual(self.model.loads, 0)

    def test_an_open_folder_is_closed(self):
        folder = self.home / "klava-mind"; folder.mkdir(); folder.chmod(0o777); self.provider(); self.assertEqual(folder.stat().st_mode & 0o777, 0o700)

    def test_broken_people_file_stops_memory_instead_of_guessing(self):
        (self.home / "klava-mind").mkdir()
        for bad in ("{", "[]", '{"telegram:user:1": 5}'):
            (self.home / "klava-mind/people.json").write_text(bad)
            with self.assertRaises(ValueError): self.provider(platform="telegram", user_id="1", chat_type="dm")

    def test_odd_messages_are_kept_not_lost(self):
        p = self.provider(); half = "\ud83d"  # half of an emoji, cut by a length limit somewhere
        parts = [{"type": "text", "text": "What kind of mushroom is this one?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]
        p.on_turn_start(1, parts); p.sync_turn(parts, "A chanterelle, most likely."); p.sync_turn(f"The meeting moved to Friday {half}", "Noted."); p.sync_turn("a zero \0 byte in the middle of it", "Noted."); p.sync_turn(None, None); self.settle(p)
        texts = [t for t, in p._store.con().execute("select text from turns order by id")]; self.assertEqual(len(texts), 3); self.assertEqual(texts[0], "What kind of mushroom is this one?\nA chanterelle, most likely.")
        for query in (f"meeting Friday {half}", parts): self.assertTrue(json.loads(p.handle_tool_call("klava_mind_recall", {"query": query}))["found"]); p.prefetch(query, session_id="s2")

    def test_odd_arguments_from_the_model(self):
        p = self.provider(); p.sync_turn("Remember the blue bicycle in the cellar", "I will."); self.settle(p); use = lambda tool, **a: json.loads(p.handle_tool_call("klava_mind_" + tool, a))  # noqa: E731
        for ids in ("abc", None, [None], ["x"], [1.5], {"a": 1}, [-1], [10**30], [True], 7, []): self.assertEqual(use("forget", ids=ids)["forgotten"], 0, ids)
        for limit in ("many", None, [], -3, 1e9, float("nan"), "2"): self.assertEqual(len(use("recall", query="blue bicycle", limit=limit)["found"]), 1, limit)
        for query in (None, 5, {"q": 1}, "  "): self.assertIsInstance(use("recall", query=query), dict)
        self.assertEqual(use("forget", ids=["1"])["forgotten"], 1)

    def test_before_the_start_and_after_the_end(self):
        p = KM.KlavaMind(); self.assertEqual(p.prefetch("what did we decide on tea"), ""); p.sync_turn("a long enough message", "ok"); p.shutdown(); self.assertIn("error", json.loads(p.handle_tool_call("klava_mind_recall", {"query": "tea"})))
        p = self.provider(); p.sync_turn("Remember the blue bicycle in the cellar", "I will."); self.settle(p); p.shutdown(); p.shutdown(); p.sync_turn("One more thing about the bicycle, it is fast", "Noted.")
        self.assertEqual(len(json.loads(p.handle_tool_call("klava_mind_recall", {"query": "bicycle"}))["found"]), 2); self.assertEqual(len(p._store._all), 0)

    def test_starting_again_leaves_nothing_behind(self):
        p = self.provider(); first, store = p._worker, p._store; p.initialize("s2", hermes_home=str(self.home)); self.assertFalse(first.is_alive()); self.assertEqual(len(store._all), 0)
        p.sync_turn("Remember the blue bicycle in the cellar", "I will."); self.settle(p); self.assertEqual(p._store.pending(), 0)

    def test_tools(self):
        p = self.provider(); p.sync_turn("Remember the blue bicycle in the cellar", "I will."); self.settle(p)
        found = json.loads(p.handle_tool_call("klava_mind_recall", {"query": "blue bicycle", "limit": 999}))["found"]
        self.assertEqual(json.loads(p.handle_tool_call("klava_mind_forget", {"ids": [found[0]["id"]]}))["forgotten"], 1)
        self.assertIn("error", json.loads(p.handle_tool_call("klava_mind_recall", {"query": " "}))); self.assertEqual({t["name"] for t in p.get_tool_schemas()}, {"klava_mind_recall", "klava_mind_forget"})

    def test_many_threads(self):
        p, bad = self.provider(), []
        def work(n):
            try:
                for i in range(10): p.sync_turn(f"thread {n} says item {i} is ready to ship", "ok, ready"); p._find("which item is ready", 3)
            except Exception as e: bad.append(e)
        ts = [threading.Thread(target=work, args=(n,)) for n in range(6)]; [t.start() for t in ts]; [t.join() for t in ts]; self.settle(p)
        self.assertEqual(bad, []); self.assertEqual(p._store.con().execute("select count(*) from turns where full_vec is not null").fetchone()[0], 60)

    def test_file_is_private(self):
        p = self.provider(); p.sync_turn("something private enough to matter", "yes")
        for f in [self.home / "klava-mind", *(self.home / "klava-mind").iterdir()]: self.assertEqual(f.stat().st_mode & 0o77, 0, f)


@unittest.skipUnless(os.environ.get("KLAVA_MIND_MODEL"), "set KLAVA_MIND_MODEL to a folder with (or for) the real model")
class RealModelTest(Base):
    def test_meaning_without_shared_words(self):
        self.model = KM.Embedder(Path(os.environ["KLAVA_MIND_MODEL"])); self.model.load()
        p = self.provider(); p.sync_turn("My daughter was accepted to the university in Prague", "Congratulations!"); p.sync_turn("The car needs new winter tyres", "Which size?"); self.settle(p)
        self.assertIn("Prague", json.loads(p.handle_tool_call("klava_mind_recall", {"query": "where is my child studying", "limit": 1}))["found"][0]["text"])


if __name__ == "__main__":
    unittest.main()
