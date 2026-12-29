"""Mnemosyne on the same exam: 470 questions of LongMemEval_S, no language model involved.

  python benchmarks/versus_mnemosyne.py score                          recompute the table from the committed rankings (seconds)
  python benchmarks/versus_mnemosyne.py run DATASET OUT [START STEP]   rank again; pip install "mnemosyne-memory[embeddings]==4.2.5", about a minute per question

Every message of both sides is saved whole through BeamMemory.remember, all conversations in one memory, with the prefixes and
importance of Mnemosyne's own Hermes provider. Each question is asked twice: plain recall(), where raw dialog is found by words only,
and recall(source="conversation"), where it is found by meaning too.
Close results can swap places from run to run. 48 questions asked twice gave the same score.
DATASET is longmemeval_s_cleaned.json from https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned
"""
import json
import os
import sys
import tempfile
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = lambda name: [json.loads(line) for line in open(HERE / name)]  # noqa: E731


def score():
    ours, theirs = {r["id"]: r for r in rows("rankings.jsonl")}, rows("rankings-mnemosyne.jsonl")
    tuned = json.load(open(HERE / "tuning_ids.json"))
    tuned = set(tuned if isinstance(tuned, list) else sum(tuned.values(), []))
    found = lambda turns, gold: (lambda five: (bool(five & gold), gold <= five))(set(list(dict.fromkeys(turns))[:5]))  # noqa: E731
    for title, group in (("all", theirs), ("not used to choose our weight of dates", [r for r in theirs if r["id"] not in tuned])):
        us = [found(ours[r["id"]]["turns"], set(r["gold"])) for r in group]
        print(f"\n{title}, {len(group)} questions{'':12}any@5  all@5\nKlava Mind   {100 * sum(a for a, _ in us) / len(us):.1f}  {100 * sum(b for _, b in us) / len(us):.1f}")
        for mode in ("words", "words+meaning"):
            them = [found(r[mode], set(r["gold"])) for r in group]
            print(f"Mnemosyne, {mode}   {100 * sum(a for a, _ in them) / len(them):.1f}  {100 * sum(b for _, b in them) / len(them):.1f}")
            for i, name in enumerate(("any@5", "all@5")):
                w, l = sum(u[i] > t[i] for u, t in zip(us, them)), sum(t[i] > u[i] for u, t in zip(us, them))
                print(f"    {name}: only Klava Mind {w}, only Mnemosyne {l}, sign test p={min(1, 2 * sum(comb(w + l, k) for k in range(min(w, l) + 1)) / 2 ** (w + l)):.2g}")


def run(dataset, out, start=0, step=1):
    home = tempfile.mkdtemp()
    os.environ.update(MNEMOSYNE_DATA_DIR=home, MNEMOSYNE_LLM_ENABLED="false")
    from mnemosyne.core import embeddings
    from mnemosyne.core.beam import BeamMemory
    assert embeddings.available(), 'no embeddings: pip install "mnemosyne-memory[embeddings]"'
    questions = [q for q in json.load(open(dataset)) if not q["question_id"].endswith("_abs")]  # these have no evidence to find
    for q in questions[start::step]:
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            memory, came_from = BeamMemory(session_id="exam", db_path=Path(tmp) / "memory.db"), {}
            for _, sid, turns in sorted(zip(q["haystack_dates"], q["haystack_session_ids"], q["haystack_sessions"]), key=lambda x: x[0][:10] + x[0][-6:]):
                for t in turns:
                    user = t["role"] == "user"
                    if len(t["content"]) > (5 if user else 10):
                        saved = memory.remember(("[USER] " if user else "[ASSISTANT] ") + t["content"], source="conversation", importance=0.5 if user else 0.15, scope="session", extract_entities=True)
                        came_from.setdefault(saved, []).append(sid)
            ask = lambda **how: list(dict.fromkeys(s for hit in memory.recall(q["question"], top_k=40, temporal_weight=0.0, **how) for s in came_from.get(hit["id"], ["?"])))  # noqa: E731
            row = {"id": q["question_id"], "type": q["question_type"], "gold": q["answer_session_ids"], "words": ask(), "words+meaning": ask(source="conversation")}
            memory.conn.close()
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row["id"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2], sys.argv[3], *map(int, sys.argv[4:6]))
    else:
        score()
