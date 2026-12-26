# Klava Mind

Long-term memory for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that stays on your machine.

Your agent forgets you between sessions. Klava Mind keeps every conversation, finds the right one by meaning, by words and by date, and puts it in front of the agent when it matters.

```
you, in May       The accountant is Marta, she only answers before noon.
you, in August    who do I call about the tax letter?
Klava Mind        [2026-05-14] The accountant is Marta, she only answers before noon. …
```

- **Local.** One SQLite file and one small model on your CPU. No server, no API key, no telemetry
- **No extra model calls.** Remembering and searching cost no tokens. Only the text it finds goes into the prompt
- **Understands time.** "Ten days ago", "last month", "in August", "в прошлую пятницу"
- **Keeps people apart.** Everyone who writes to your agent has their own memory. A group chat has a separate one, so nothing said in private surfaces there
- **Quiet.** It offers a memory only when it is close enough, and says nothing on "ok" and "thanks"
- **Forgets for real.** Ask it to forget something and the text is deleted, together with its search entries

It is the first part of Klava, a personal agent that has been running every day since spring 2026. The memory grew there, on real conversations in Russian and English.

## Install

```bash
hermes plugins install jaksoncompany888-stack/klava-mind
hermes config set memory.provider klava-mind
```

Restart Hermes. The first start downloads the search model, about 490 MB, from huggingface.co and checks it against a fixed checksum. Until it is ready the agent answers as usual, and turns are already being saved.

Needs Hermes 0.23 or newer. Tested on 0.23.3 and 1.1.1.

## How well does it find things

[LongMemEval](https://arxiv.org/abs/2410.10813) hides the answer to a question in about 48 past conversations. This table asks one thing: are the conversations with the answer among the first five found? 470 questions, no language model involved.

| | at least one of them | every one of them |
|---|---:|---:|
| **Klava Mind** | **98.9%** | **91.7%** |
| Uteke 0.24.0 | 98.3% | 87.9% |
| MemPalace, raw | 96.6% | 85.7% |
| agentmemory, BM25 part | 96.2% | 84.7% |
| gbrain 0.48.2, OpenAI embeddings | 98.7% | 93.4% |
| gbrain 0.48.2, plus a hosted reranker | 99.8% | 95.5% |

Uteke, agentmemory and gbrain are scored from the per-question results those projects published. MemPalace is a recount [published by Uteke](https://github.com/codecoradev/uteke#benchmarks).

@@QA@@

**Read these numbers with care**

- Two settings were chosen on 100 of the 470 questions. On the 370 it had not seen, the result is 98.6% and 90.8%
- LongMemEval is in English and synthetic. Your conversations are neither
- A difference of two or three points between systems can be chance

The rankings are in [`benchmarks/`](benchmarks). `python benchmarks/longmemeval.py score` recomputes our row in a second, `run` does the whole search again.

## How it works

Every turn, your message with the reply, is saved at once as plain text. A background thread then gives it two vectors, one for its opening and one for the whole.

A question is compared with each turn in four ways: opening and whole, by meaning and by words. The four scores are put on one scale and added up. If the question names a time, turns from those days move up. Several turns of the same conversation count less and less, so one long chat cannot fill the answer.

At most three turns are offered on their own. For more, the agent calls `klava_mind_recall`.

## Tools

| Tool | What it does |
|---|---|
| `klava_mind_recall` | searches this person's past conversations |
| `klava_mind_forget` | deletes turns by id, when you ask to forget something |

## Your data

- Everything is in `klava-mind/` inside your Hermes home. `memory.sqlite` is readable only by you, but it is not encrypted
- Network: only the one model download. What memory finds goes to the model you talk to, like the rest of the prompt
- Conversations are saved in full. If you paste a password into a chat, it is in that file until you forget it
- To share one memory between your accounts, list them in `klava-mind/people.json`: `{"telegram:user:123456": "owner"}`. The command line is `owner` already
- To start over, stop Hermes and delete the folder

## Limits

- It starts empty and does not import old sessions yet
- It returns what was said, not what is true now. When a decision changed, both turns can come back, with their dates
- The model takes about 500 MB of memory while Hermes runs
- Word forms are handled for English and Russian. Search by meaning covers more languages, but we did not measure them

## Tests

```bash
PYTHONPATH=/path/to/hermes-agent python -m unittest discover -s tests
```

MIT. Built by Yakov Koshelev with two AI agents, Klava and Claude.
