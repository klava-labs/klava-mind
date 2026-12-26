"""Word forms for the keyword indexes: light suffix stripping for Russian and English, no dependencies."""
from __future__ import annotations

import re
from functools import lru_cache

_TOKEN = re.compile(r"[0-9a-zа-яё][0-9a-zа-яё_\-\.]*", re.I)
_VERB = ("ившись", "ывшись", "авшись", "ившийся", "ующий", "ывала", "ивала", "овала", "ывать", "ивать", "овать", "ешься",
         "ившие", "ается", "аются", "ились", "ались", "ывани", "ивани", "овани", "ыван", "иван", "ован", "ить", "ыть", "ать",
         "ять", "еть", "оть", "уть", "ла", "ло", "ли", "ть", "ет", "ут", "ют", "ат", "ят", "ал", "ил", "ул")
_NOUN = ("ание", "ение", "ками", "ках", "кам", "ями", "ами", "ого", "ему", "ому", "ыми", "ими", "ней", "ing", "ей", "ой", "ый",
         "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ам", "ям", "ах", "ях", "ов", "ев", "ью", "ия", "ии", "ом", "ем", "es", "ed",
         "а", "я", "о", "е", "у", "ю", "ы", "и", "й", "ь", "s")
_SUFFIXES = (*((s, 5) for s in _VERB), *((s, 6) for s in ("ка", "ки", "ке", "ку", "ко")), *((s, 3) for s in _NOUN))
STOP = frozenset(
    "а и в во не что он на я с со как то все она так его но да ты к у же вы за бы по только ее мне было вот от меня еще нет о из "
    "ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может "
    "они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто этот того потому "
    "этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были куда зачем всех никогда можно при наконец два об "
    "другой хоть после над больше тот через эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед "
    "иногда лучше чуть том нельзя такой им более всегда конечно всю между это скажи расскажи напомни помнишь какие какое какую "
    "каким который которая которые что-то вообще короче давай просто ещё нам наш наша наше наши твой твоя тобой "
    "the a an of to in is are what how".split())


@lru_cache(maxsize=200_000)
def stem(token: str) -> str:
    for suffix, floor in _SUFFIXES:
        if len(token) - len(suffix) >= floor and token.endswith(suffix):
            return token[:-len(suffix)]
    return token


def stems(text: str) -> str:
    return " ".join(stem(t.lower().replace("ё", "е")) for t in _TOKEN.findall(text or "") if len(t) > 1)


def match_query(text: str) -> str:
    """FTS5 query: any of the meaningful words, quoted so that user text can never be query syntax."""
    return " OR ".join(dict.fromkeys(f'"{t}"' for t in stems(text).split() if t not in STOP and len(t) > 1))
