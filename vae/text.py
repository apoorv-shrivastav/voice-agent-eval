"""Text normalization, word error rate, entity extraction and fact matching.

Speech transcripts write the same thing many ways ("48213", "4-8-2-1-3",
"four eight two one three"). Everything is normalized to one form before it is
scored, so the metrics measure recognition errors, not formatting.
"""

from __future__ import annotations

import re

import jiwer

_ONES = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90,
}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11,
    "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19,
    "twentieth": 20, "thirtieth": 30,
}
_CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "n't": " not", "'re": " are",
    "'ve": " have", "'ll": " will", "'d": " would", "'m": " am", "it's": "it is",
    "that's": "that is", "what's": "what is", "there's": "there is",
    "here's": "here is", "let's": "let us",
}
# "oh" only counts as zero next to other digits ("four oh two"), never alone.
_DIGIT_WORD = re.compile(r"\b(" + "|".join(sorted(_ONES, key=len, reverse=True)) + r")\b")


def _words_to_numbers(text: str) -> str:
    """Turn spelled-out numbers into digits: 'twenty one' -> '21', 'fourth' -> '4'."""
    tokens = text.split()
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _TENS:
            value = _TENS[tok]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            if nxt in _ONES and 0 < _ONES[nxt] < 10 and nxt != "oh":
                value += _ONES[nxt]
                i += 1
            elif nxt in _ORDINALS and _ORDINALS[nxt] < 10:
                value += _ORDINALS[nxt]
                i += 1
            out.append(str(value))
        elif tok in _ORDINALS:
            out.append(str(_ORDINALS[tok]))
        elif tok == "oh":
            prev_digit = bool(out) and out[-1].isdigit()
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            out.append("0" if prev_digit or nxt in _ONES else tok)
        elif tok in _ONES:
            out.append(str(_ONES[tok]))
        else:
            out.append(tok)
        i += 1
    return " ".join(out)


def normalize(text: str, split_digits: bool = True) -> str:
    """Lowercase, expand contractions, map number words to digits, drop punctuation.

    With split_digits=True every digit becomes its own token, so an order number
    scores the same whether the recognizer wrote "48213" or "4 8 2 1 3".
    """
    t = text.lower().replace("’", "'")
    for k, v in _CONTRACTIONS.items():
        t = t.replace(k, v)
    t = re.sub(r"(\d)\s*-\s*(\d)", r"\1 to \2", t) if not split_digits else t
    t = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", t)
    t = t.replace("&", " and ").replace("%", " percent ")
    t = re.sub(r"[$]", " ", t)
    t = re.sub(r"(\d)[.:](\d)", r"\1 \2", t)        # 9:30 -> 9 30
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = t.replace("'", "")
    t = re.sub(r"\s+", " ", t).strip()
    t = _words_to_numbers(t)
    t = re.sub(r"\b(a m|a\.m)\b", "am", t)
    t = re.sub(r"\b(p m|p\.m)\b", "pm", t)
    if split_digits:
        t = re.sub(r"(?<=\d)(?=\d)", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate on normalized text: (substitutions + deletions + insertions) / N."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp if hyp else "<empty>"))


# Words recognizers write for spoken digits ("order for 8 2 1 3" = "4 8 2 1 3").
DIGIT_HOMOPHONES = {"for": "4", "fore": "4", "to": "2", "too": "2", "won": "1", "ate": "8",
                    "o": "0", "oh": "0", "free": "3", "sex": "6", "nein": "9"}


def extract_order_id(text: str, length: int = 5, homophones: bool = False) -> str | None:
    """Find a spoken order number: the first run of exactly `length` digits.

    Falls back to the first `length` digits of a longer run (an ASR insertion),
    and returns None when no run is long enough. With homophones=True, words like
    "for" or "to" count as digits when they sit next to other digits.
    """
    tokens = normalize(text).split()
    if homophones:
        tokens = [
            DIGIT_HOMOPHONES[t] if t in DIGIT_HOMOPHONES and (
                (i > 0 and tokens[i - 1].isdigit()) or (i + 1 < len(tokens) and tokens[i + 1].isdigit()))
            else t
            for i, t in enumerate(tokens)
        ]
    runs: list[list[str]] = []
    current: list[str] = []
    for tok in tokens:
        if tok.isdigit():
            current.append(tok)
        else:
            if current:
                runs.append(current)
            current = []
    if current:
        runs.append(current)
    for run in runs:
        if len(run) == length:
            return "".join(run)
    for run in runs:
        if len(run) > length:
            return "".join(run[:length])
    return None


def _match_form(text: str) -> str:
    t = normalize(text, split_digits=False)
    t = re.sub(r"\b(\d+) (\d+)\b", r"\1 to \2", t)   # "1 2 business days" from "1-2"
    return f" {t} "


def fact_present(fact: str, response: str) -> bool:
    """True if any '|'-separated wording of the fact appears in the response."""
    hay = _match_form(response)
    for alt in fact.split("|"):
        needle = _match_form(alt).strip()
        if not needle:
            continue
        # Short words and numbers must match whole tokens ("us" must not hit
        # "business"); longer words may match as a prefix ("cancel" -> "cancelled").
        whole = len(needle) <= 4 or needle[-1].isdigit()
        pattern = r"(?<![a-z0-9])" + re.escape(needle) + (r"(?![a-z0-9])" if whole else "")
        if re.search(pattern, hay):
            return True
    return False


def numbers_in(text: str) -> set[str]:
    """Numbers mentioned in a text, after normalization (used for groundedness)."""
    return set(re.findall(r"\b\d+\b", normalize(text, split_digits=False)))


def first_sentence(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)
    return parts[0] if parts else text
