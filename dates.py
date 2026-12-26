"""When a question names a time ("two weeks ago", "в августе"), the days it points at."""
from __future__ import annotations

import re
from datetime import date, timedelta

_NUM = {w: n for n, ws in enumerate((
    (), ("a", "an", "one", "один", "одну", "одна"), ("two", "couple", "два", "две", "пару"), ("three", "few", "три"), ("four", "четыре"),
    ("five", "пять"), ("six", "шесть"), ("seven", "семь"), ("eight", "восемь"), ("nine", "девять"), ("ten", "десять"))) for w in ws}
_N = r"(\d{1,3}|" + "|".join(_NUM) + r")"
_UNIT = {"day": 1, "дн": 1, "ден": 1, "week": 7, "недел": 7, "month": 30, "месяц": 30, "year": 365, "год": 365, "лет": 365}
_U = r"(day|week|month|year|дн|ден|недел|месяц|год|лет)\w*"
_AGO = re.compile(rf"\b(?:{_N}\s+(?:of\s+)?{_U}|()(недел|месяц|год)[юь]?)\s+(?:ago|назад)\b")
_PAST = re.compile(rf"\b(?:past|last|последни\w+)\s+{_N}\s+{_U}")
_DAYS = (("day before yesterday", 2), ("позавчера", 2), ("yesterday", 1), ("вчера", 1), ("today", 0), ("сегодня", 0))
_WEEKDAYS = (("monday", "понедельник"), ("tuesday", "вторник"), ("wednesday", "сред[уы]"), ("thursday", "четверг"), ("friday", "пятниц"),
             ("saturday", "суббот"), ("sunday", "воскресень"))
_MONTHS = (("january", "январ"), ("february", "феврал"), ("march", "март"), ("april", "апрел"), ("may", "ма[йея]"), ("june", "июн"),
           ("july", "июл"), ("august", "август"), ("september", "сентябр"), ("october", "октябр"), ("november", "ноябр"), ("december", "декабр"))


def _month(y: int, m: int) -> tuple[date, date]:
    return date(y, m, 1), date(y + m // 12, m % 12 + 1, 1) - timedelta(1)


def window(text: str, today: date) -> tuple[date, date] | None:
    """(first day, last day) the text refers to, or None. A little slack: people count roughly."""
    t = text.lower().replace("ё", "е")
    back = lambda n: today - timedelta(n)  # noqa: E731
    if m := re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", t):
        try:
            d = date(*map(int, m.groups()))
            return d, d
        except ValueError:
            pass
    if m := _AGO.search(t):
        n, size = int(m[1]) if (m[1] or "").isdigit() else _NUM.get(m[1] or "", 1), _UNIT[m[2] or m[4]]
        slack = {1: 1, 7: 3, 30: 10, 365: 60}[size]
        return (back(n * size + slack), back(max(0, n * size - slack))) if n * size < 36500 else None
    if m := _PAST.search(t):
        n = int(m[1]) if m[1].isdigit() else _NUM[m[1]]
        return back(min(n * _UNIT[m[2]], 36500)), today
    for word, n in _DAYS:
        if re.search(rf"\b{word}", t):
            return back(n), back(n)
    if re.search(r"\blast week\b|\bпрошл\w+ недел", t):
        return back(today.weekday() + 7), back(today.weekday() + 1)
    if re.search(r"\blast month\b|\bпрошл\w+ месяц", t):
        return _month(today.year - (today.month == 1), (today.month - 2) % 12 + 1)
    for n, (en, ru) in enumerate(_WEEKDAYS):
        if re.search(rf"\b(?:last|on|past|this)\s+{en}\b|\b(?:в|во)\s+(?:прошл\w+\s+|эт\w+\s+)?{ru}", t):
            d = back((today.weekday() - n) % 7 or 7)
            return d, d
    for n, (en, ru) in enumerate(_MONTHS, 1):
        if m := re.search(rf"\b(?:in|since|during|on|early|late|mid-?)\s+{en}\b(?:\s+(\d{{1,2}})(?:st|nd|rd|th)?\b)?|\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{en}\b"
                          rf"|\bв\s+{ru}\w*|\b(\d{{1,2}})\s+{ru}\w*", t):
            y = re.search(r"\b(20\d\d)\b", t)
            year = int(y[1]) if y else today.year - ((n, 1) > (today.month, today.day))
            day = next((int(g) for g in m.groups() if g), 0)
            try:
                return (date(year, n, day), date(year, n, day)) if day else _month(year, n)
            except ValueError:
                return _month(year, n)
    return None
