"""Checks that support accuracy and language handling.

- ``ungrounded_numbers``: numbers in an answer that do not appear in any tool result,
  the dataset summary, or the question. These are shown to the user as unverified.
- ``reply_language``: which language the answer should use.
"""

from __future__ import annotations

import json
import re

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ARABIC_WORD = re.compile(r"[ء-ي٠-٩]+")
_LATIN_WORD = re.compile(r"[A-Za-z]+")

# Arabic question and function words (MSA and Saudi dialect). If a question uses any
# of them, its sentence structure is Arabic even when it contains English terms.
_ARABIC_STRUCTURE = {
    "وش", "ايش", "إيش", "شو", "شنو", "كم", "هل", "ما", "ماذا", "ماهو", "ماهي", "متى", "وين",
    "أين", "اين", "كيف", "ليش", "لماذا", "أي", "اي", "ابي", "أبي", "ابغى", "أبغى", "ابغا",
    "ودي", "وريني", "ورني", "عطني", "اعطني", "أعطني", "اعرض", "ارسم", "اظهر", "أظهر", "احسب",
    "في", "من", "على", "حسب", "لكل", "مع", "او", "أو", "اللي", "الي", "التي", "الذي", "عن",
    "لي", "هو", "هي", "اكثر", "أكثر", "اعلى", "أعلى", "اقل", "أقل", "مجموع", "متوسط", "عدد",
    # Short follow-up commands (Saudi dialect): "خليها line chart", "حولها pie", "سوها bar".
    "خلي", "خليها", "خله", "خلها", "خليه", "سوي", "سويها", "سوها", "سو", "حول", "حولها", "حوله",
    "غير", "غيرها", "بدل", "بدلها", "اعرضها", "ارسمها", "رجعها", "اعطيني", "عطيني", "طيب",
    "زين", "يعني", "بس", "نفس", "الحين", "مره", "كذا",
}


def reply_language(question: str) -> str:
    """'Arabic' if the question is built like an Arabic sentence, otherwise 'English'.

    Arabic structure wins even with English technical terms ("كم مجموع revenue؟",
    "خليها line chart"). An English sentence with one Arabic term stays English
    ("show المبيعات by region").
    """
    arabic_words = _ARABIC_WORD.findall(question or "")
    latin_words = _LATIN_WORD.findall(question or "")
    if not arabic_words:
        return "English"
    if any(word in _ARABIC_STRUCTURE for word in arabic_words):
        return "Arabic"
    first = re.search(r"[A-Za-zء-ي]", question or "")
    if first and "ء" <= first.group() <= "ي":
        return "Arabic"  # the sentence starts in Arabic
    return "Arabic" if len(arabic_words) >= len(latin_words) else "English"


def ungrounded_numbers(answer: str, sources: list) -> list[str]:
    """Numbers (10 or more) in ``answer`` that match no number in ``sources``.

    Small numbers (0-9) are ignored because they are usually ranks or counts of
    bullet points. Rounding to 0-2 decimals and percentages are tolerated.
    """
    known = set()
    for source in sources:
        text = source if isinstance(source, str) else json.dumps(source, ensure_ascii=False, default=str)
        known.update(_numbers(text))
    unverified = []
    for raw, value in _numbers_with_text(answer):
        if abs(value) < 10:
            continue
        if not any(_close(value, k) for k in known):
            unverified.append(raw)
    return list(dict.fromkeys(unverified))


def _numbers(text: str) -> list[float]:
    return [value for _, value in _numbers_with_text(text)]


def _numbers_with_text(text: str) -> list[tuple[str, float]]:
    found = []
    for match in _NUMBER.finditer((text or "").translate(_ARABIC_DIGITS)):
        raw = match.group().rstrip(",")
        try:
            found.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            continue
    return found


def _close(value: float, known: float) -> bool:
    if value == known:
        return True
    for scale in (1, 100):  # 0.25 in a result may appear as 25 (%) in the answer
        candidate = known * scale
        if abs(value - candidate) <= max(0.006, abs(candidate) * 0.0005):
            return True
        if round(candidate) == value or round(candidate, 1) == value:
            return True
    return False
