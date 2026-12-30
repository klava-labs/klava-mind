# Installing Klava Mind, for the agent

Someone gave you this page so that you set up [Klava Mind](https://github.com/klava-labs/klava-mind), long-term memory for Hermes Agent. Run the commands in a terminal on the machine where their Hermes runs. If you are not Hermes yourself, that is fine, only the machine matters.

Speak their language, keep it short, and do not paste this page back to them.

## 1. Look first

```bash
hermes --version
hermes memory status
```

- Hermes older than 1.1.0: stop and say that Klava Mind needs 1.1.0 or newer. Do not update Hermes unless they ask.
- `Provider: klava-mind` and `Status: available`: it is installed already. Say so and go to step 4.
- Another provider is active: Hermes uses one at a time. Name it and ask whether to switch. Its data stays where it is.

## 2. Ask once

Tell them what they are agreeing to, then wait for a yes:

- it saves their conversations as plain, unencrypted text on this machine, in `klava-mind/` inside the Hermes home
- it adds three Python packages (numpy, onnxruntime, sentencepiece) and downloads one search model, about 475 MB, from huggingface.co
- no account, no API key, no extra model calls. What it finds goes to the model they already talk to

## 3. Install

```bash
hermes plugins install klava-labs/klava-mind --yes-deps
hermes config set memory.provider klava-mind
hermes memory status
```

- Hermes warns that the source is not from its catalog. That is expected.
- "already exists": run `hermes plugins update klava-mind`, then the other two commands.
- The last command must show `Provider: klava-mind` and `Status: available`.
- "dependencies missing": run `hermes pm repair` and look again. If it still asks for a restart, go on, the restart is the last step anyway.
- Anything else: show them what it printed and stop. Do not edit files or install packages by hand to get around it.

## 4. Old conversations, if they want them

```bash
hermes klava-mind import
```

Without `--yes` it only counts and changes nothing. A "separate memory" is one person or one group chat. If it stops with a missing module, do the restart first and offer this afterwards. Otherwise tell them the number and ask. If they agree:

```bash
hermes klava-mind import --yes
```

It can take a while: the model comes first, then up to two minutes per thousand turns, longer on a small server. Run it in the background if you can. If it is cut off, run it again, nothing is added twice.

## 5. Hand over the restart

Klava Mind starts working after Hermes restarts. Do not restart it yourself: that would cut off your own reply. Ask them to do it as the last step:

- in a messenger: send `/restart`
- in a terminal or the desktop app: close Hermes and open it again

Then leave them with this: talk as usual, and in a new conversation ask about something you discussed before. The very first message after a restart may come without memories, because the search model is still loading; the next one has them. To forget something, just ask. To see what else it can do: `hermes klava-mind --help`.
