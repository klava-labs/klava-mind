"""LongMemEval_S retrieval with this plugin's own code, and what it would offer before a reply. No language model is involved.

  python benchmarks/longmemeval.py score                      recompute the table from the committed rankings (seconds)
  python benchmarks/longmemeval.py run DATASET MODEL_DIR [N]  rank again; on a laptop CPU a question takes minutes

DATASET is longmemeval_s_cleaned.json from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
"""
import importlib
import json
import sys
import tempfile
import types
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RANKINGS, OFFERS = HERE / "rankings.jsonl", HERE / "offers.jsonl"


def score(rows):
    """Conversations in the order their best turn was found. any: one with evidence is there, all: every one is."""
    first = lambda r, k: set(list(dict.fromkeys(r["turns"]))[:k])  # noqa: E731
    for title, group in [("all", rows), *((t, [r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows}))]:
        cells = [f"{name}@{k} {100 * sum(test(first(r, k), set(r['gold'])) for r in group) / len(group):5.1f}" for k in (5, 10)
                 for name, test in (("any", lambda got, gold: bool(got & gold)), ("all", lambda got, gold: gold <= got))]
        print(f"{title:28}{len(group):4}  " + "  ".join(cells))


def when(s):
    """2023/05/23 (Tue) 02:14, the way the dataset writes it"""
    return datetime.strptime(s[:10] + s[-6:], "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)


def plugin(*modules):
    pkg = sys.modules.setdefault("klava_mind_bench", types.ModuleType("klava_mind_bench"))
    pkg.__path__ = [str(HERE.parent)]
    return [importlib.import_module(f"klava_mind_bench.{m}") for m in modules]


def score_offers(rows):
    """What the agent is shown before it replies, unasked. gold is oldest first: in a question about something that changed, the last one holds the current answer."""
    search, = plugin("search")
    alone = lambda hits: [h for h in hits[:3] if h.meaning >= search.SURE or (h.agree and h.meaning >= search.AGREED)]  # noqa: E731  (0.2.4 and earlier)
    print("\noffered before a reply      questions  says something  whole evidence  older evidence without the newest")
    for title, group in (("something changed", [r for r in rows if r["type"] == "knowledge-update"]), ("all", rows)):
        for name, rule in (("each turn on its own", alone), ("with its neighbours", search.worth_offering)):
            shown = [({h.session for h in rule([search.Hit(0, s, at, 0.0, m, a) for s, m, a, at in r["top"]])}, r["gold"]) for r in group]
            print(f"{title + ', ' + name:40}{len(group):4}{sum(bool(s) for s, _ in shown):12}{sum(set(g) <= s for s, g in shown):16}{sum(bool(s & set(g[:-1])) and g[-1] not in s for s, g in shown):18}")


def run(dataset, model_dir, count=None):
    store, search, embed = plugin("store", "search", "embed")
    model, rows = embed.Embedder(model_dir, threads=0), []
    questions = [q for q in json.load(open(dataset)) if not q["question_id"].endswith("_abs")]  # these have no evidence to find
    for q in questions[:count]:
        with tempfile.TemporaryDirectory() as tmp:
            s = store.Store(Path(tmp) / "memory.sqlite")
            for at, sid, turns in sorted(zip(map(when, q["haystack_dates"]), q["haystack_session_ids"], q["haystack_sessions"]), key=lambda x: x[0]):
                for i in range(0, len(turns), 2):
                    if len(text := "\n".join(t["content"] for t in turns[i:i + 2]).strip()) >= 25:
                        s.add("exam", sid, text, at)
            s.embed_pending(model)
            hits = search.Searcher(s, model).search(q["question"], "exam", 30, now=when(q["question_date"]))
            rows.append({"id": q["question_id"], "type": q["question_type"], "gold": sorted(q["answer_session_ids"], key=dict(zip(q["haystack_session_ids"], map(when, q["haystack_dates"]))).get), "turns": [h.session for h in hits],
                         "top": [[h.session, h.meaning, h.agree, h.at] for h in hits[:search.SHOWN]]})
            s.close()
        print(len(rows), rows[-1]["id"], flush=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        done = run(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else None)
        score(done)
        score_offers(done)
    else:
        score([json.loads(line) for line in open(RANKINGS)])
        score_offers([json.loads(line) for line in open(OFFERS)])
