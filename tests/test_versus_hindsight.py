"""The ruler of benchmarks/versus_hindsight.py. Needs neither Hermes nor the search model."""
import importlib.util
import math
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("versus_hindsight", Path(__file__).resolve().parents[1] / "benchmarks" / "versus_hindsight.py")
vh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vh)


class RulerTests(unittest.TestCase):
    def test_place_is_where_the_answer_ends_in_tokens(self):
        self.assertEqual(vh.place("x" * 35 + " blue", "blue"), 10); self.assertEqual(vh.place("bluebird", "blue"), math.inf); self.assertEqual(vh.place("", "blue"), math.inf)

    def test_quotes_and_markup_do_not_hide_an_answer(self):
        self.assertLess(vh.place('{"text": "**Sunset**,\\nBoulevard"}', "sunset boulevard"), 100)

    def test_messages_go_in_pairs(self):
        self.assertEqual(vh.exchanges('[{"speaker": "Ann", "text": "Hi"}, {"speaker": "Bo", "text": "Yo"}, {"speaker": "Ann", "text": "Tea?"}]'), ["Ann: Hi\nBo: Yo", "Ann: Tea?"])

    def test_word_search_puts_the_most_matching_turn_first_and_the_newer_of_equals(self):
        self.assertEqual(vh.word_search("Where did Ann buy the red boat?", ["Bo sleeps", "Ann saw a boat", "ANN will buy boats, red ones", "Ann has a boat"]), ["ANN will buy boats, red ones", "Ann has a boat", "Ann saw a boat"])

    def test_facts_leave_the_quoted_passages_out(self):
        self.assertEqual(vh.facts("**[world]** Ann likes tea\n_mentioned: 2023_\n> [{\"text\": \"tea\"}]\nnext"), "**[world]** Ann likes tea\nnext")


if __name__ == "__main__":
    unittest.main()
