"""Mask personal data in transcripts before they leave the service.

Meeting recordings of an internal product contain personal data (phone numbers,
e-mails, ID / account numbers read out loud).  The API applies `redact` to every
transcript line by default; the raw text is never logged.

ASR output can contain numbers as digits ("0912 345 678") or spelled out
("không chín một hai ba bốn năm sáu bảy tám"), so both forms are handled.
"""

from __future__ import annotations

import re

DIGIT_WORDS = ("không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín", "linh", "lẻ")
_DW = "|".join(DIGIT_WORDS)

PATTERNS = [
    # e-mail
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    # Vietnamese phone numbers: 0xxxxxxxxx or +84 / 84 prefix, with optional spaces / dots / dashes
    ("SĐT", re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){9}(?!\d)")),
    # 9 or 12 digit ID numbers (CMND / CCCD) and 8-16 digit account numbers, with optional separators
    ("SỐ_ĐỊNH_DANH", re.compile(r"(?<!\d)\d(?:[\s.\-]?\d){7,15}(?!\d)")),
    # 8 or more digits read out as words: "không chín một hai ..."
    ("SỐ_ĐỌC", re.compile(rf"\b(?:(?:{_DW})\s+){{7,}}(?:{_DW})\b", re.IGNORECASE)),
    # spelled e-mail: "... a còng gmail chấm com"
    ("EMAIL", re.compile(r"\b\S+\s+(?:a còng|a móc|@)\s+\S+\s+chấm\s+\S+\b", re.IGNORECASE)),
]


_DATE = re.compile(r"\d{1,2}[\s./\-]\d{1,2}[\s./\-](?:\d{2}|\d{4})")


def redact(text: str) -> tuple[str, dict[str, int]]:
    """Return the masked text and how many items of each kind were masked."""
    counts: dict[str, int] = {}
    for name, pat in PATTERNS:
        def sub(m, name=name):
            if name == "SỐ_ĐỊNH_DANH" and _DATE.fullmatch(m.group(0)):
                return m.group(0)  # a date such as "26 12 2026", not an ID
            counts[name] = counts.get(name, 0) + 1
            return f"[{name}]"

        text = pat.sub(sub, text)
    return text, counts


def redact_segments(segments: list[dict], key: str = "words") -> tuple[list[dict], dict[str, int]]:
    total: dict[str, int] = {}
    out = []
    for s in segments:
        t, c = redact(s.get(key, ""))
        for k, v in c.items():
            total[k] = total.get(k, 0) + v
        out.append({**s, key: t})
    return out, total
