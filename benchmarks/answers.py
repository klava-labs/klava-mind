"""Do the answers come out right? 100 questions of LongMemEval_S, answered from what Klava Mind found and then marked.

  python benchmarks/answers.py score                               count our own answers (a second)
  python benchmarks/answers.py run DATASET OUT [TURNS] [N] [facts]  ask again with your model: TURNS is 20 (default) or fewer, N is how many
                                                                   questions, "facts" puts the facts we collected before the turns

`run` talks to any OpenAI-compatible server and spends its tokens: about 8,700 per question with 20 turns, 4,500 with 9.
Set MODEL, OPENAI_API_KEY and, for anything but OpenAI, OPENAI_BASE_URL. JUDGE is the model that marks, MODEL unless you set it.
We used gpt-5.6-luna for both. Answers go to OUT as they come: run it again and it goes on from there.

found.jsonl says which turns Klava Mind found, best first, so nothing has to be searched again. facts.jsonl holds the facts gpt-5.6-luna wrote
down from those conversations with facts.py, up to 30,000 characters per request. DATASET is the same file longmemeval.py takes.
"""
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from longmemeval import HERE, plugin, when  # noqa: E402
from prompts import ANSWER, JUDGE, JUDGE_SYSTEM  # noqa: E402


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None  # the key goes to the server you named and nowhere else


def ask(model, *messages):
    url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    body = json.dumps({"model": model, "messages": [{"role": r, "content": c} for r, c in messages]}).encode()
    request = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=300) as reply:
        return json.load(reply)["choices"][0]["message"]["content"] or ""


def reading(question, found):
    """The turns as the model reads them: dated, long ones cut in the middle, best first."""
    store, = plugin("store")
    sessions = {s: (when(d), turns) for s, d, turns in zip(question["haystack_session_ids"], question["haystack_dates"], question["haystack_sessions"])}
    return "\n\n".join(f"[{sessions[s][0]:%Y-%m-%d %H:%M}] {store.view(chr(10).join(t['content'] for t in sessions[s][1][n:n + 2]).strip())}" for s, n in found)


def noted(facts):
    return "Facts written down from these conversations, oldest first:\n" + "\n".join(f"[{day}] {fact}" for day, fact in facts) + "\n\n" if facts else ""


def task(question, found, facts=()):
    return ANSWER.format(context=noted(facts) + reading(question, found), question_date=question["question_date"], question=question["question"])


def marked(text):
    labels = set(re.findall(r"\b(CORRECT|WRONG)\b", text.upper()))
    if len(labels) != 1:
        raise ValueError(f"the judge gave no single mark: {text[:100]!r}")
    return labels == {"CORRECT"}


def one(question, found, facts):
    answer = ask(os.environ["MODEL"], ("user", task(question, found, facts)))
    mark = ask(os.environ.get("JUDGE") or os.environ["MODEL"], ("system", JUDGE_SYSTEM),
               ("user", JUDGE.format(question=question["question"], golden_answer=question["answer"], response=answer)))
    return {"id": question["question_id"], "answer": answer, "correct": marked(mark)}


def run(dataset, out, turns=20, count=100, with_facts=False):
    out = Path(out)
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    found = {r["id"]: r["found"][:turns] for r in map(json.loads, open(HERE / "found.jsonl"))}
    facts = {r["id"]: r["facts"] for r in map(json.loads, open(HERE / "facts.jsonl"))} if with_facts else {}
    wanted = set(list(found)[:count]) - done
    failed = 0
    with open(out, "a") as f, ThreadPoolExecutor(4) as pool:
        for job in [pool.submit(one, q, found[q["question_id"]], facts.get(q["question_id"], ())) for q in json.load(open(dataset)) if q["question_id"] in wanted]:
            try:
                f.write(json.dumps(job.result(), ensure_ascii=False) + "\n")
                f.flush()
            except Exception as exc:
                failed += 1
                print(f"not answered: {type(exc).__name__}: {exc}")
    print(f"{failed} questions failed, run it again to retry them" if failed else "every question is answered")
    return out


def score(path):
    rows = [json.loads(line) for line in open(path)]
    print(f"{sum(r['correct'] for r in rows)} of {len(rows)} answers are right ({path.name})")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) > 3:
        numbers = [int(a) for a in sys.argv[4:] if a.isdecimal()]
        score(run(sys.argv[2], sys.argv[3], *numbers, with_facts="facts" in sys.argv[4:]))
    elif sys.argv[1:2] == ["score"]:
        score(HERE / "answers.jsonl")
        score(HERE / "answers-facts.jsonl")
    else:
        sys.exit(__doc__)
