"""Bringing in the conversations people had before the plugin. All people, chats and texts here are invented."""
import importlib
import json
import sqlite3
import time
import unittest
from datetime import datetime, timezone
from unittest import mock

from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession, SessionLineageKind
from persistence_assembly import open_persistence, profile_scope
from test_klava_mind import KM, Base

history = importlib.import_module(KM.__name__ + ".history")
DAY, MAY = 86400.0, 1778760000.0  # 14 May 2026, 12:00 UTC
TEA = ("user", "Which tea did we pick for the office?"), ("assistant", "You picked the smoky one from the corner shop.")
KITE = ("user", "My private surprise for Robin is a red kite"), ("assistant", "I will not tell anyone.")


class ImportTests(Base):
    def setUp(self):
        super().setUp(); KM._embedders[self.home / "klava-mind" / "model"] = self.model
        self.hermes = open_persistence(profile_scope(home=self.home)); self.addCleanup(self.hermes.close)  # Hermes's own store, as it writes it

    def chat(self, sid, source, *rows, at=MAY, **who):
        """rows: (role, text) or (role, text, {field: value}), a minute apart. active and compacted are what a rewind and a compaction leave behind."""
        end = who.pop("end_reason", None); self.hermes.sessions.create(NewSession(session_id=sid, source=source, **who)); marks = []
        for n, (role, text, *extra) in enumerate(rows):
            m = {"timestamp": at + 60 * n, **(extra[0] if extra else {})}; mark = {k: m.pop(k) for k in ("active", "compacted") if k in m}
            i = self.hermes.messages.append(sid, NewMessage(role=role, content=text, **m)); marks += [(k, v, i) for k, v in mark.items()]
        if end: self.hermes.sessions.end(sid, end)
        con = sqlite3.connect(self.home / "state.db"); con.execute("update sessions set started_at=? where id=?", (at, sid))
        for k, v, i in marks: con.execute(f"update messages set {k}=? where id=?", (v, i))
        con.commit(); con.close()

    def go(self, **kw):
        self.said = []; return history.run(self.home, self.model, say=self.said.append, agree=lambda question: kw.get("yes", True))

    def memory(self):
        store = KM.Store(self.home / "klava-mind" / "memory.sqlite"); self.addCleanup(store.close)
        return store.con().execute("select person, session, at, text from turns order by at, id").fetchall()

    def firsts(self, person=None): return [t.split("\n")[0] for p, _, _, t in self.memory() if person in (None, p)]

    def test_old_conversation_is_found_with_its_own_date(self):
        self.chat("s1", "cli", *TEA); self.assertEqual(self.go(), 0)
        self.assertEqual(self.memory(), [("owner", "s1", "2026-05-14T12:00:00+00:00", "Which tea did we pick for the office?\nYou picked the smoky one from the corner shop.")])
        self.assertIn("smoky", self.provider("new").handle_tool_call("klava_mind_recall", {"query": "which tea for the office"}))

    # -- whose conversation it is -------------------------------------------------

    def test_everyone_gets_only_their_own(self):
        self.chat("c", "cli", *TEA); self.chat("t1", "telegram", *KITE, user_id="7", chat_id="7", chat_type="dm")
        self.chat("t2", "telegram", ("user", "What is my sister planning for me this week"), ("assistant", "I cannot say."), user_id="8", chat_id="8", chat_type="dm"); self.go()
        self.assertEqual(self.firsts("owner"), [TEA[0][1]]); self.assertEqual(self.firsts("telegram:user:7"), [KITE[0][1]]); self.assertEqual(len(self.firsts("telegram:user:8")), 1)
        robin = self.provider("new", platform="telegram", user_id="8", chat_type="dm")
        self.assertNotIn("kite", robin.handle_tool_call("klava_mind_recall", {"query": "private surprise red kite for Robin"}))

    def test_group_talk_stays_in_the_group(self):
        self.chat("g", "telegram", *KITE, user_id="7", chat_id="-100", chat_type="group"); self.go(); self.assertEqual({p for p, *_ in self.memory()}, {"telegram:chat:-100"})

    def test_unclear_owner_is_never_a_person(self):
        self.chat("a", "telegram", *KITE); self.chat("b", "telegram", *KITE, user_id="7"); self.chat("c", "telegram", *KITE, user_id="7", chat_id="9"); self.chat("d", "slack", *KITE, chat_id="C1"); self.chat("e", "somethingnew", *KITE); self.go()
        people = {p for p, *_ in self.memory()}; self.assertNotIn("owner", people); self.assertFalse([p for p in people if ":user:" in p], people)

    def test_the_same_rule_as_for_live_messages(self):
        for n, who in enumerate(({"user_id": "7", "chat_id": "7", "chat_type": "dm"}, {"user_id": "7", "chat_id": "-1", "chat_type": "group"}, {"chat_id": "5"}, {"user_id": "7", "chat_id": "7"})):
            self.chat(f"s{n}", "telegram", *KITE, at=MAY + n * DAY, **who); live = KM.person_key(f"s{n}", platform="telegram", **who)
            self.go(); self.assertEqual(self.memory()[-1][0], live)

    def test_linked_account_goes_to_the_same_memory(self):
        (self.home / "klava-mind").mkdir(); (self.home / "klava-mind/people.json").write_text('{"telegram:user:7": "owner"}')
        self.chat("t", "telegram", *KITE, user_id="7", chat_id="7", chat_type="dm"); self.go(); self.assertEqual({p for p, *_ in self.memory()}, {"owner"})

    def test_machines_are_not_people(self):
        for s in ("cron", "webhook", "tool", "oneshot", "kanban", "subagent"): self.chat(s, s, *TEA)
        self.chat("child", "cli", *TEA, parent_session_id="cron", lineage_kind=SessionLineageKind.DELEGATE); self.go(); self.assertEqual(self.memory(), [])

    # -- what is worth keeping ----------------------------------------------------

    def test_only_the_question_and_the_final_reply_are_kept(self):
        self.chat("s1", "cli", ("system", "You are an agent"), ("user", "Find the train to the lake on Friday"), ("assistant", "Let me look."), ("tool", "RAW TIMETABLE DUMP"), ("assistant", None),
                  ("assistant", "It leaves at nine from platform two."), ("user", "ok"), ("assistant", "Great. Anything else?")); self.go()
        self.assertEqual([t for *_, t in self.memory()], ["Find the train to the lake on Friday\nIt leaves at nine from platform two."])

    def test_what_nobody_said_to_the_agent_is_left_out(self):
        self.chat("s1", "cli", ("user", "This message was taken back by the person", {"active": 0}), ("assistant", "A reply that was taken back too.", {"active": 0}), ("user", "A summary written by the machine itself", {"compressed_summary": True}),
                  ("user", "Overheard in the group, not for the agent", {"observed": True}), ("user", "A notice that Hermes showed on its own", {"display_kind": "notice"}), *TEA, ("user", "Folded away by an in-place compaction but really said", {"active": 0, "compacted": 1}), ("assistant", "Yes, said.", {"active": 0, "compacted": 1}))
        self.go(); self.assertEqual(self.firsts(), [TEA[0][1], "Folded away by an in-place compaction but really said"])

    def test_text_next_to_a_picture_is_kept_without_the_picture(self):
        self.chat("s1", "cli", ("user", [{"type": "text", "text": "What kind of mushroom is this one?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJDREVG"}}]), ("assistant", "A chanterelle, most likely."))
        self.go(); self.assertEqual(self.firsts(), ["What kind of mushroom is this one?"]); self.assertNotIn("QUJDREVG", self.memory()[0][3])

    def test_keys_and_passwords_are_masked(self):
        fakes = ["sk-" + "ant-api03-" + "Ab3" * 20, "gh" + "p_" + "A1b2" * 9, "1234567890:" + "AA" + "Hx" * 18, "hunter2hunter2"]
        for n, f in enumerate(fakes): self.chat(f"s{n}", "cli", ("user", f"Please remember for the demo that password: {f}" if "hunter" in f else f"Use this one for the demo server {f} today"), ("assistant", f"Saved: password={f}" if "hunter" in f else f"I will use {f} then."))
        self.go(); self.assertEqual(len(self.memory()), 4); raw = b"".join(f.read_bytes() for f in (self.home / "klava-mind").iterdir() if f.is_file())
        for f in fakes: self.assertNotIn(f.encode(), raw, f[:6])

    def test_more_shapes_of_secrets(self):
        v = "Qz7" * 9
        for n, line in enumerate((f"DB_PASSWORD={v}", f"AWS_SECRET_ACCESS_KEY={v}", f"client_secret: {v}", f'"accessToken": "{v}"', f"Authorization: Bearer {v}", f"curl -H 'authorization: Basic {v}'", f"postgres://bob:{v}@db.example/shop",
                                  f"my password is {v}", f"password is: {v}", "sk_" + f"live_{v}", "glpat" + f"-{v}", "ASIA" + "QWERTYUIOP123456", f"пароль: {v}")):
            self.assertNotIn(v, history.mask("note " + line + " end"), line); self.assertNotIn("QWERTYUIOP123456", history.mask(line)); self.assertTrue(history.mask("note " + line).startswith("note "))
        for line in ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "authorization: bearer abcdefghijklmnop", "'Authorization': 'Bearer abcdefghijklmnop'", "send Basic dXNlcjpwYXNz1A with it", "use bearer abcDEF123456 there", '{\\"Authorization\\": \\"Bearer abcdefghijklmnop\\"}', "('Authorization', 'Bearer abcdefghijklmnop')", "say Bearer abcdefGHIJKLmnopQRST now"): self.assertIn("***", history.mask(line), line); self.assertNotRegex(history.mask(line), "dXNl|abcdef|abcDEF")
        for before in ("\\n", "\\t", "%3D", "%20", "=", "'", "/"):
            for key in ("s" + "k-" + "Qz7a" * 6, "s" + "k_live_" + "Qz7a" * 6): self.assertNotIn("Qz7a", history.mask(f"key{before}{key} end"), before)
        for harmless in ("I want to learn basic Japanese phrases", "Basic Techniques, basic introduction.", "basic JavaScript and basic PowerPoint", "the bearer certificates", "https://example.com/ris" + "k-factors-in-patients-with-mild-hypertension", "as" + "k-when-interviewing-someone-for-a-role", "The secretary: Anna, room 5", "keyboard: the blue one", "We talked about tokens and passwords today", "http://example.com:8080/a@b"): self.assertEqual(history.mask(harmless), harmless)

    def test_every_name_with_every_way_to_write_it(self):
        names = ("password", "DB_PASSWORD", "db-password", "clientSecret", "secret", "api key", "API_KEY", "access_token", "token", "AWS_SECRET_ACCESS_KEY", "SECRET_KEY_BASE", "private_key", "pwd",
                 "пароль", "пароля", "паролем", "токен", "токена", "Пароль")
        marks, values = (": ", "=", " = ", ":", " is ", " is: "), ("Qz7xQz7x", "a'Qz7xQz7x", 'a"Qz7xQz7x', "Qz7x#Qz7x", "a-Qz7x-Qz7x")
        for name in names:
            for mark in marks:
                for v in values:
                    for line in (f"{name}{mark}{v}", f"note, {name}{mark}{v} end", f"({name}{mark}{v})", f'{{"{name}"{mark}"{v}"}}' if mark == ": " and '"' not in v else "", f'\\"{name}\\": \\"{v}\\"', f'{name}{mark}"{v}', f"export {name}{mark}'{v}"):
                        self.assertNotIn("Qz7x", history.mask(line), line)
                self.assertNotIn("Qz7x", history.mask(f'{name}{mark}"two words Qz7x"'))

    def test_passwords_in_links(self):
        for link in ("postgres://bob:a@Qz7x@db.example/shop", "https://bob:Qz7x@@host.example/", "postgres://bob:a/Qz7x@db.example/shop", "redis://:Qz7x@cache.example:6379/0"): self.assertNotIn("Qz7x", history.mask(f"see {link} now"), link)

    def test_whole_private_keys(self):
        dash, body = "-" * 5, "MIIEQz7x\nQz7x+/ab\n"
        for kind, head in (("RSA PRIVATE KEY", "Proc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,00\n\n"), ("OPENSSH PRIVATE KEY", ""), ("PGP PRIVATE KEY BLOCK", "Comment: a-b -- c\n\n")):
            key = f"{dash}BEGIN {kind}{dash}\n{head}{body}{dash}END {kind}{dash}"; self.assertEqual(history.mask(f"here {key} thanks"), "here *** thanks"); self.assertNotIn("Qz7x", history.mask(key[:-20]))

    def test_masking_stays_fast_on_odd_text(self):
        start = time.monotonic()
        for odd in ("basic " * 15000, "basic " + "aB" * 50000, "a-" * 50000, "password" * 9000, "token " * 15000, "://" * 30000, ("-----BEGIN PRIVATE" + " KEY-----") * 2000, "eyJ" + "a." * 40000): history.mask(odd)
        self.assertLess(time.monotonic() - start, 3)

    # -- forgetting -----------------------------------------------------------------

    def forget(self, words, **who):
        p = self.provider("later", **who); found = json.loads(p.handle_tool_call("klava_mind_recall", {"query": words, "limit": 1}))["found"]
        self.assertEqual(json.loads(p.handle_tool_call("klava_mind_forget", {"ids": [found[0]["id"]]}))["forgotten"], 1)
        self.go(); self.assertEqual(len(p._store.hidden()), 1); self.assertEqual(p._store.erase([found[0]["id"]]), 1); p.shutdown()  # an import in between changes nothing

    def test_forgotten_stays_forgotten(self):
        self.chat("s1", "cli", *TEA, *KITE, ("user", "Who waters the plants on Monday?"), ("assistant", "Sam does, before lunch.")); self.go(); self.forget("surprise red kite"); self.go()
        self.assertEqual(self.firsts(), [TEA[0][1], "Who waters the plants on Monday?"])

    def test_forgotten_live_turn_does_not_come_back_even_if_the_text_differs(self):
        now = datetime.now(timezone.utc).timestamp(); self.chat("s1", "cli", *TEA, ("user", "My private surprise is a red kite, password: hunter2hunter2"), ("assistant", "Quiet as a mouse."), at=now - 150.5)
        p = self.provider("s1"); p.sync_turn("My private surprise is a red kite, password: [REDACTED]", "Quiet as a mouse."); self.settle(p); p.shutdown(); self.forget("surprise red kite"); self.go(); self.assertEqual(self.firsts(), [TEA[0][1]])

    def test_forgotten_in_a_compressed_conversation(self):
        self.chat("a", "cli", *TEA, *KITE, end_reason="compression"); self.go(); self.forget("surprise red kite")
        self.chat("b", "cli", *KITE, ("user", "Who waters the plants on Monday?"), ("assistant", "Sam does, before lunch."), parent_session_id="a", at=MAY + 120); self.go()
        self.assertEqual(self.firsts(), [TEA[0][1], "Who waters the plants on Monday?"])

    def test_forgetting_is_personal(self):
        for n, u in enumerate("78"): self.chat(f"t{u}", "telegram", *KITE, user_id=u, chat_id=u, chat_type="dm")
        self.go(); self.forget("surprise red kite", platform="telegram", user_id="7", chat_type="dm"); self.go(); self.assertEqual({p for p, *_ in self.memory()}, {"telegram:user:8"})

    def test_forgotten_stays_forgotten_after_accounts_are_linked(self):
        self.chat("t", "telegram", *TEA, *KITE, user_id="7", chat_id="7", chat_type="dm"); self.go(); self.forget("surprise red kite", platform="telegram", user_id="7", chat_type="dm")
        (self.home / "klava-mind/people.json").write_text('{"telegram:user:7": "owner"}'); self.go(); self.assertEqual(set(self.firsts()), {TEA[0][1]})

    def test_forgetting_a_turn_that_was_overtaken_by_the_next_message(self):
        now = datetime.now(timezone.utc).timestamp(); p = self.provider("s1"); clock = mock.patch.object(KM, "now", side_effect=lambda: datetime.fromtimestamp(self.t, timezone.utc))
        with clock:
            self.t = now - 300; p.on_turn_start(1, KITE[0][1])
            self.t = now - 200; p.on_turn_start(2, TEA[0][1])  # written while the first answer was still on its way
            self.t = now - 190; p.sync_turn(KITE[0][1], KITE[1][1]); self.t = now - 100; p.sync_turn(TEA[0][1], TEA[1][1])
        self.settle(p); p.shutdown(); self.forget("surprise red kite")
        self.chat("s1", "cli", (*KITE[0], {"timestamp": now - 299.5}), (*KITE[1], {"timestamp": now - 190}), (*TEA[0], {"timestamp": now - 200.2}), (*TEA[1], {"timestamp": now - 100})); self.go()
        self.assertEqual(self.firsts(), [TEA[0][1]])

    def test_what_is_remembered_about_forgetting_has_no_words(self):
        self.chat("s1", "cli", *KITE); self.go(); self.forget("surprise red kite"); raw = b"".join(f.read_bytes() for f in (self.home / "klava-mind").iterdir() if f.is_file())
        for w in (b"kite", b"Robin", b"surpris"): self.assertNotIn(w, raw)

    # -- running it more than once ------------------------------------------------

    def test_second_run_adds_nothing(self):
        self.chat("s1", "cli", *TEA, ("user", "Remember that the spare key is under the blue pot")); self.go(); self.go(); self.assertEqual(len(self.memory()), 2)

    def test_turn_already_saved_live_is_not_doubled(self):
        p = self.provider("s1"); p.sync_turn(TEA[0][1], TEA[1][1] + " (sent)"); self.settle(p); p.shutdown(); self.chat("s1", "cli", *TEA); self.go(); self.assertEqual(len(self.memory()), 1)

    def test_compressed_conversation_is_read_whole_and_once(self):
        again = ("user", "And which biscuits go with that tea?"), ("assistant", "The ginger ones, two boxes.")
        self.chat("a", "cli", *TEA, *again, end_reason="compression"); self.chat("b", "cli", *again, ("user", "Who waters the plants on Monday?"), ("assistant", "Sam does, before lunch."), parent_session_id="a", at=MAY + DAY)
        self.go(); self.assertEqual(self.firsts(), [TEA[0][1], again[0][1], "Who waters the plants on Monday?"])

    def test_same_question_in_another_conversation_is_another_memory(self):
        self.chat("s1", "cli", *TEA); self.chat("s2", "cli", *TEA, at=MAY + DAY, parent_session_id="s1"); self.go(); self.assertEqual(len(self.memory()), 2)

    def test_interrupted_import_finishes_next_time(self):
        for n in range(40): self.chat(f"s{n}", "cli", ("user", f"Note number {n} about the garden shed"), ("assistant", "Noted, thank you."), at=MAY + n)
        add, left = KM.Store.add, iter(range(10))
        def tired(*a, **k):
            if next(left, None) is None: raise KeyboardInterrupt
            return add(*a, **k)
        with mock.patch.object(KM.Store, "add", tired): self.assertNotEqual(self.go(), 0)
        self.assertEqual(len(self.memory()), 10); self.assertEqual(self.go(), 0); self.assertEqual(len(self.memory()), 40)
        store = KM.Store(self.home / "klava-mind" / "memory.sqlite"); self.addCleanup(store.close); self.assertEqual(store.pending(), 0)

    # -- manners ------------------------------------------------------------------

    def test_nothing_happens_without_a_yes(self):
        self.chat("s1", "cli", *TEA); self.go(yes=False); self.assertFalse((self.home / "klava-mind" / "memory.sqlite").exists())

    def test_it_tells_counts_and_never_names_or_quotes(self):
        self.chat("s1", "cli", *TEA); self.chat("t", "telegram", *KITE, user_id="778899", chat_id="778899", chat_type="dm"); self.go(); said = " ".join(self.said); self.assertIn("2", said)
        for word in ("smoky", "tea", "kite", "Robin", "778899"): self.assertNotIn(word, said)

    def test_hermes_history_is_not_changed(self):
        self.chat("s1", "cli", *TEA); self.hermes.close(); before = (self.home / "state.db").read_bytes(); self.go(); self.assertEqual((self.home / "state.db").read_bytes(), before)

    def test_missing_or_broken_history_is_refused(self):
        self.assertNotEqual(self.go(), 0); self.assertFalse((self.home / "state.db").exists())
        (self.home / "state.db").write_bytes(b"this is not a database at all" * 200); self.assertNotEqual(self.go(), 0); self.assertFalse((self.home / "klava-mind" / "memory.sqlite").exists())

    def test_changed_format_is_refused(self):
        self.chat("s1", "cli", *TEA); con = sqlite3.connect(self.home / "state.db"); con.execute("alter table messages rename column observed to seen"); con.commit(); con.close()
        self.assertNotEqual(self.go(), 0); self.assertIn("different form", self.said[-1]); self.assertFalse((self.home / "klava-mind" / "memory.sqlite").exists())

    def test_owner_chats_from_every_local_surface_come_to_one_memory(self):
        for n, source in enumerate(("cli", "tui", "gui", "local")): self.chat(source, source, *TEA, at=MAY + n * DAY, user_id="uid:501", chat_id=f"local-{n}", chat_type="dm", session_key=f"agent:main:local:dm:local-{n}")
        self.chat("old", "cli", *KITE); self.go(); self.assertEqual([p for p, *_ in self.memory()], ["owner"] * 5)

    def test_chats_before_a_reset_and_archived_ones_are_included(self):
        self.chat("a", "cli", *TEA, end_reason="session_reset"); self.chat("b", "cli", *KITE, parent_session_id="a", lineage_kind=SessionLineageKind.RESET, at=MAY + DAY)
        self.hermes.sessions.set_archived("a", True); self.go(); self.assertEqual(self.firsts(), [TEA[0][1], KITE[0][1]])


if __name__ == "__main__":
    unittest.main()
