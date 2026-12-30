"""Hindsight on the same questions: does the text a memory returns contain the answer, and how much has to be read to reach it? No language model involved.

  python benchmarks/versus_hindsight.py score              recompute the table from places-locomo.jsonl (a second)
  python benchmarks/versus_hindsight.py run AMB MODEL_DIR  search and measure again, a few minutes on a laptop

AMB is a clone of https://github.com/hindsightai/agent-memory-benchmark, commit f98e7c5: LoCoMo comes from its data/, Hindsight and
hybrid search from its outputs/, runs its authors published. Klava Mind searches here, one pair of messages per turn, and gives what
klava_mind_recall gives at its limit of 20 turns. Word search ranks the same turns by how many of the question's words they contain.
A question counts if its answer, one to six words, stands word for word in the conversation it comes from, and neither the question
nor the speakers' names give it away. A place is where the answer first ends, in tokens (characters / 4), best results first.
"""
import gzip
import html
import json
import math
import random
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLACES = HERE / "places-locomo.jsonl"
SIZES = (500, 1000, 2000, 4000, 8000, 16000, math.inf)
OURS = "Klava Mind"
COMMON = set("a an the is are was were be been do does did has have had what when where who whom whose which why how to of in on at for with and or by from about as it its his her "
             "their they he she him them i you your my me we our this that these those there s t not no any some".split())


def flat(text):
    return " " + " ".join(re.findall(r"\w+", html.unescape(re.sub(r"\\[nrt]|\\u[0-9a-f]{4}", " ", text)).lower())) + " "


def place(context, answer):
    text = re.sub(r"\\[nrt]|\\u[0-9a-f]{4}", lambda m: " " * len(m[0]), context)
    found = re.search(r"(?<!\w)" + r"[\W_]+".join(map(re.escape, re.findall(r"\w+", answer))) + r"(?!\w)", text, re.I)
    return found.end() / 4 if found else math.inf


def exchanges(conversation):
    said = [f"{m['speaker']}: {m['text']}" for m in json.loads(conversation)]
    return ["\n".join(said[i:i + 2]) for i in range(0, len(said), 2)]


def facts(context):
    """Hindsight without the passages it quotes under its facts, and without their dates."""
    return "\n".join(line for line in context.split("\n") if not line.startswith(("> ", "_")))


def word_search(question, turns):
    """What grep would give a patient reader: the turns with the most of the question's words first, the newer of two equals first."""
    words = {w for w in re.findall(r"\w+", question.lower()) if w not in COMMON}
    count = [sum(bool(re.search(r"(?<!\w)" + re.escape(w), t, re.I)) for w in words) for t in turns]
    return [turns[i] for i in sorted(range(len(turns)), key=lambda i: (-count[i], -i)) if count[i]]


def questions(docs, queries):
    whole = {d["id"]: flat(d["content"]) for d in docs}
    for q in queries:
        answer, asked = str(q["gold_answers"][0]), flat(q["query"]) + flat(q["meta"]["speaker_a"] + " " + q["meta"]["speaker_b"])
        words = re.findall(r"\w+", answer)
        if 1 <= len(words) <= 6 and len("".join(words)) >= 4 and flat(answer) not in asked and any(flat(answer) in whole.get(g, "") for g in q["gold_ids"]):
            yield q, answer


def run(amb, model_dir):
    from longmemeval import plugin
    store, search, embed = plugin("store", "search", "embed")
    load = lambda name: json.loads(gzip.open(Path(amb) / name).read())  # noqa: E731
    docs, model, luck, own = load("data/locomo/locomo10/documents.json.gz"), embed.Embedder(Path(model_dir), threads=0), random.Random(3), {}
    asked = list(questions(docs, load("data/locomo/locomo10/queries.json.gz")))
    theirs = {name: {r["query_id"]: re.sub(r"^## Memory \d+\n", "", r["context"], flags=re.M) for r in load(f"outputs/locomo/{path}/rag/locomo10.json.gz")["results"]}
              for name, path in (("Hindsight", "locomo-hindsight"), ("Hybrid search", "hybrid-search"))}
    with tempfile.TemporaryDirectory() as tmp, open(PLACES, "w") as out:
        s = store.Store(Path(tmp) / "memory.sqlite")
        for d in docs:
            for text in exchanges(d["content"]):
                s.add(d["user_id"], d["id"], text, datetime.fromisoformat(d["timestamp"]))
                own.setdefault(d["user_id"], []).append(text)
        s.embed_pending(model)
        searcher = search.Searcher(s, model)
        for q, answer in asked:
            hits = searcher.search(q["query"], q["user_id"], 20, now=datetime.fromisoformat(q["meta"]["query_timestamp"]))
            texts = s.texts(q["user_id"], [h.id for h in hits])
            context = {OURS: "\n\n".join(f"[{h.at[:10]}] {store.view(texts[h.id])}" for h in hits), **{name: c[q["id"]] for name, c in theirs.items()}}
            context["Hindsight, its facts alone"] = facts(context["Hindsight"])
            context["Word search"] = "\n\n".join(word_search(q["query"], own[q["user_id"]]))
            context["Turns in random order"] = "\n\n".join(luck.sample(own[q["user_id"]], len(own[q["user_id"]])))
            row = {name: [None if (at := place(c, answer)) == math.inf else round(at), round(len(c) / 4)] for name, c in context.items()}
            out.write(json.dumps({"id": q["id"], **row}) + "\n")
        s.close()


def score():
    rows = [json.loads(line) for line in open(PLACES)]
    print(f"{len(rows)} questions, % with the answer in the first N tokens\n" + " " * 28 + "".join(f"{'all' if s == math.inf else s:>7}" for s in SIZES) + "   returns")
    at = {name: [math.inf if r[name][0] is None else r[name][0] for r in rows] for name in rows[0] if name != "id"}
    for name, places in at.items():
        print(f"{name:28}" + "".join(f"{100 * sum(p <= s and p < math.inf for p in places) / len(rows):7.1f}" for s in SIZES) + f"{sum(r[name][1] for r in rows) / len(rows):10,.0f}")
    for size in (1000, 2000, 8000):
        for name in ("Word search", "Hybrid search", "Hindsight"):
            a, b = (sum(x <= size < y for x, y in zip(*pair)) for pair in ((at[OURS], at[name]), (at[name], at[OURS])))
            print(f"first {size}: only {OURS} {a}, only {name} {b}, sign test p={min(1, 2 * sum(math.comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b)):.2g}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(*sys.argv[2:4])
    score()
