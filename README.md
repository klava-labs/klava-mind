<img src="assets/banner.jpg" alt="Klava Mind: a red rocket flying past a blue planet, its yellow trail tied in a loop" width="100%">

# Klava Mind

Long-term memory for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that stays on your machine.

Your agent forgets you between sessions. Klava Mind keeps your conversations, finds the right one by meaning, by words and by date, and puts it in front of the agent when it matters.

```
you, in May       The accountant is Marta, she only answers before noon.
you, in August    who do I call about the tax letter?
Klava Mind        [2026-05-14] The accountant is Marta, she only answers before noon. …
```

- **Local.** One SQLite file and one small model on your CPU. No server, no API key, no telemetry
- **No extra model calls.** Remembering and searching cost no tokens. Only the text it finds goes into the prompt
- **Understands time.** "Ten days ago", "last month", "in August", in English and Russian
- **Keeps people apart.** Everyone who writes to your agent has their own memory. A group chat has a separate one, so nothing said in private surfaces there. You are one person in the terminal and in the desktop app
- **Quiet.** It offers a memory only when it is close enough, and says nothing on "ok" and "thanks"
- **Forgets when you ask.** The turn is out of sight at once and stays on disk until you erase it for good or bring it back, in a terminal

It is the first part of Klava, a personal agent that has been running every day since spring 2026. The memory grew there, on real conversations in Russian and English.

## Install

Paste this to your agent, and it does the rest:

```text
Set up Klava Mind for me. Read https://raw.githubusercontent.com/klava-labs/klava-mind/main/docs/agent-install.md and follow it.
```

It tells you what will be saved and downloaded, waits for your yes, and offers to bring your old conversations. You only restart Hermes at the end. Works from Hermes itself or from any agent with a terminal on the same machine.

Or do it by hand:

```bash
hermes plugins install klava-labs/klava-mind
hermes config set memory.provider klava-mind
```

Restart Hermes. The first start downloads the search model, about 475 MB, from huggingface.co and checks it against a fixed checksum. Until it is ready the agent answers as usual, turns are already being saved, and `klava_mind_recall` finds them by words. Memories are offered on their own once the model is there.

Needs Hermes 1.1.0 or newer. For Hermes 0.23, take the [v0.1.0](https://github.com/klava-labs/klava-mind/tree/v0.1.0) tag: same memory, older plugin interface.

## Bring your old conversations

```bash
hermes klava-mind import
```

It never starts by itself: it counts what it found and asks first, unless you add `--yes`. Everyone who wrote to your agent gets only their own conversations back, group chats stay with their group, and when it is unclear who was writing, the conversation does not go into anyone's personal memory. Scheduled jobs and subagents are skipped.

You can stop and go on later, and running it again adds nothing twice. Search by words works at once. Preparing search by meaning takes up to two minutes per thousand turns on an M4 Mac, longer on a small server.

## With a model, if you like

Klava Mind works without a language model, and nothing below is needed. If you have one at hand, it can also write down facts: short dated statements like "Spent 320 dollars on tyres". They help with questions that span many conversations, "how much did I spend in all".

```bash
hermes klava-mind model http://localhost:11434/v1 qwen3:14b   # Ollama here, any OpenAI-compatible address works
hermes klava-mind learn                                       # reads what is new, writes down facts and rules
```

Run `learn` whenever you like, or every night from cron. It reads each turn once. `klava_mind_recall` then shows up to 20 facts next to the turns.

- The first command warns you that everyone's conversations will be sent to that address, and only works in a terminal. The address must be on your machine or start with `https`. Models that need a key are not supported yet
- Every fact points at the turn it came from. Forget a turn and the facts written down in the same reading are deleted at once, the next `learn` reads the other turns again
- Common shapes of keys and passwords are masked before anything is sent
- A model can get things wrong. The turns stay as they were, and the agent is told that they count more
- Give the model room for about 8,000 tokens: Ollama's default context can be too short

### Rules from your corrections

Search answers "what did we say about this". It does not help with "I have told you this three times": when you ask how tides work, nothing in the question points at the day you asked for shorter answers.

The same `learn` therefore also reads for corrections. What you had to say in more than one conversation, or clearly meant for good, becomes one line that the agent sees in every new conversation:

```
Answer in at most two sentences.
When giving any time, state it in UTC, never in local time.
When writing a changelog, one line per change, the ticket last in brackets, like (#12).
```

```bash
hermes klava-mind rules            # what it learned about you
hermes klava-mind rules --drop 3   # throw one away, it will not be written again
```

- At most 15 rules per person, each one short. The list is made again when there are new corrections, so it does not grow.
- Everyone who writes to the agent has their own rules.
- A rule rests on your messages. Forget one of them and the rule goes with it.
- A rule never stands in for a confirmation that Hermes would ask you for.

Twelve invented people correct an assistant in old conversations, among 60 unrelated turns each. Then they ask for something new on another subject, and a script checks the answers:

| Before the question the agent gets | Tasks done as this person likes |
| --- | --- |
| nothing | 14 of 48 |
| what Klava Mind offers by itself | 15 of 48 |
| the nine best turns its search finds, every time | 29 of 48 |
| **what it offers by itself, and the rules** | **43 of 48** |

What Klava Mind offered by itself contained the right correction for 1 question of 24. We wrote these tasks ourselves, so take them as a check that rules work, not as a comparison with others. The rules were written by Claude Sonnet, the answers by Claude Haiku. Now and then a rule is too general or a one-off wish becomes one, which is what `--drop` is for. Small local models have not been tried. To repeat it: `benchmarks/rules.py`.

## How well does it find things

[LongMemEval](https://arxiv.org/abs/2410.10813) hides the answer to a question in about 48 past conversations. This table asks one thing: are the conversations with the answer among the first five found? 470 questions, no language model involved.

| | at least one of them | every one of them |
|---|---:|---:|
| **Klava Mind** | **98.9%** | **91.7%** |
| Uteke 0.24.0 | 98.3% | 87.9% |
| MemPalace, raw | 96.6% | 85.7% |
| Mnemosyne 4.2.5, by words and meaning | 96.6% | 85.5% |
| Mnemosyne 4.2.5, by words | 95.3% | 81.1% |
| agentmemory, BM25 part | 96.2% | 84.7% |
| gbrain 0.48.2, OpenAI embeddings | 98.7% | 93.4% |
| gbrain 0.48.2, plus a hosted reranker | 99.8% | 95.5% |

Uteke, agentmemory and gbrain are scored from the per-question results those projects published. MemPalace is a recount [published by Uteke](https://github.com/codecoradev/uteke#benchmarks).

We ran Mnemosyne ourselves, with its own code and search model. It got every message of both sides in full and searched all conversations at once, which is more than its Hermes plugin does by default. Its nightly summaries need a language model and were not part of this. You can [repeat the run](benchmarks/versus_mnemosyne.py).

### How much has to be read to reach the answer

[LoCoMo](https://github.com/snap-research/locomo) is ten long conversations between two people. We took the 481 questions whose answer stands word for word in the conversation, cut what each memory returned after the first N tokens and looked whether the answer was already there. No language model involved, and nothing in Klava Mind was tuned on this set.

| the first | 500 | 1,000 | 2,000 | 8,000 tokens | everything it returns |
|---|---:|---:|---:|---:|---:|
| **Klava Mind** | **79%** | **86%** | **89%** | 89% | 89% in 1,500 tokens |
| Word search over the same turns, like grep | 67% | 74% | 78% | 89% | 96% in 19,900 |
| Hybrid search | 42% | 61% | 74% | 91% | 98% in 19,100 |
| Hindsight | 16% | 26% | 38% | 88% | 100% in 31,400 |
| Hindsight, its facts alone | 48% | 57% | 62% | 63% | 63% in 2,700 |
| the same turns in random order | 7% | 12% | 20% | 50% | |

Hindsight and hybrid search are the runs Hindsight's authors published in their [Agent Memory Benchmark](https://github.com/hindsightai/agent-memory-benchmark). You can [repeat this](benchmarks/versus_hindsight.py).

- Plain word search is a strong rival. Ours finds more in little space, because it looks for meaning as well as words. By 8,000 tokens the two are even
- The published runs were set up to return a lot, and the cut is ours. Asked for less, Hindsight would pack it differently
- With no limit it finds more than we do: 100% against 89%. A whole conversation here is about 20,000 tokens
- Its facts are retold in other words, so a word for word check is hard on them
- This says the answer was there, not that a model used it. On 150 questions about a person's tastes (PersonaMem, GigaChat 4 Ultra answering) we were behind: 101 right with our turns, 108 with Hindsight's. That gap can be chance. Ours were 8,000 tokens a question, theirs 18,500

### And do the answers come out right

100 random questions from LongMemEval. One model (gpt-5.6-luna) answered from what each memory had found, and the same model marked every answer against the right one, with the wording of [OmniMemEval](https://github.com/MemTensor/OmniMemEval).

| | right answers | tokens read per question |
|---|---:|---:|
| Maasv | 96 | 3,900 |
| **Klava Mind, 20 turns** | **94** | 8,200 |
| **Klava Mind, 9 turns and facts** (needs a model) | **94** | 4,700 |
| Hindsight | 94 | 43,300 |
| CPersona | 93 | 4,300 |
| ThreadAtlas | 91 | 4,200 |
| **Klava Mind, 9 turns** | **90** | 4,000 |

Two rows work without a model. For the third, gpt-5.6-luna had written down facts from the conversations first, as `learn` does. Facts give the answers of 20 turns for about half the reading. They helped most where something has to be added up across conversations (25 of 29 instead of 21), and with 20 turns they add almost nothing (95). A smaller model will write poorer facts, we have not measured that.

The other systems are represented by the search results they published for this benchmark. Mem0 published answers instead, written by GPT-5: our judge gave them 94. On 100 questions these differences are within chance. Read it as "on par", not as a ranking.

### Does an old answer come without the new one

72 of the questions are about something that changed later. This is what the agent is shown on its own, before it replies:

| | the old answer and the new one | only the old one |
|---|---:|---:|
| Klava Mind 0.2.4 | 24 | 21 |
| **Klava Mind 0.2.5** | **60** | **1** |

In 10 of the 72 it stays silent, before and now, and the agent has to look with `klava_mind_recall`.

**Read these numbers with care**

- The weight of dates was chosen on 100 of the 470 questions. On the other 370 the result is 98.6% and 90.8%. The rest of the ranking was tuned earlier on our own conversations
- LongMemEval is in English and synthetic. Your conversations are neither
- A difference of two or three points between systems can be chance

The rankings and our 100 answers are in [`benchmarks/`](benchmarks). `python benchmarks/longmemeval.py score` recomputes our row and the table about old answers in a second, `run` does the whole search again. `python benchmarks/answers.py run` asks the 100 questions again with any model you have. A model never answers twice in the same words, so expect a few points of difference either way.

## How it works

Every turn, your message with the reply, is saved at once as plain text. Only very short and trivial ones, like "ok", are skipped. A background thread then gives it two vectors, one for its opening and one for the whole.

A question is compared with each turn in four ways: opening and whole, by meaning and by words. The four scores are put on one scale and added up. If the question names a time, turns from those days move up.

When at least one turn is close enough, up to five are offered on their own, oldest first, so an old answer rarely comes without the newer one. For more, the agent calls `klava_mind_recall`.

## Tools

| Tool | What it does |
|---|---|
| `klava_mind_recall` | searches this person's past conversations |
| `klava_mind_forget` | puts turns out of sight by id, when you ask to forget something. Nothing is deleted |

The agent has no tool that deletes memories. You delete them yourself, in a terminal:

```bash
hermes klava-mind erase        # shows what was forgotten, asks, deletes it for good
hermes klava-mind restore 12   # brings turn 12 back
```

Both refuse to run without a terminal, so an ordinary command from an agent does not get through. This is not a security boundary: an agent that can open a terminal of its own could still run them, and `import` too. Hermes hides the commands of memory plugins while `plugins.isolation` is `host`. Memory itself works in both modes.

## Your data

- Everything is in `klava-mind/` inside your Hermes home. On Linux and macOS the folder is readable only by you. On Windows it relies on the permissions of your user profile. It is not encrypted
- `import` reads Hermes's own history file, `state.db`, and never writes to it. Hermes offers plugins like this one no other way to old conversations, so if the format changes, the command stops and says so
- Network: only the one model download, unless you connect a model for facts yourself. What memory finds goes to the model you talk to, like the rest of the prompt
- `hermes klava-mind erase` removes the text and its search entries from the file. Only the time and the session stay, without a word of the text, so that `import` does not bring it back. Your backups and Hermes's own session history are separate. In a group chat the memory belongs to the chat, so anyone there can ask to forget something said in it, and you can restore it
- Conversations are saved in full. Common shapes of keys, links with a password in them and `password: …` are masked during import, but a password in plain prose is not recognized and stays until you erase it
- To share one memory between your accounts, list them in `klava-mind/people.json`: `{"telegram:user:123456": "owner"}`. The command line is `owner` already
- To start over, stop Hermes and delete the folder

## Limits

- It returns what was said, not what is true now. When a decision changed, both turns can come back, with their dates
- A message you take back with `/undo` stays in memory until you forget it
- The search model takes about 300 MB of memory while Hermes runs
- Word forms are handled for English and Russian. Search by meaning covers more languages, but we did not measure them

## Tests

```bash
PYTHONPATH=/path/to/hermes-agent python -m unittest discover -s tests
```

MIT. Built by Jacob Koshelev.
