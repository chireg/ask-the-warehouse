"""Parse numbers from answer text (en/pt) and match them against reference values.

Stdlib only. Used by citations.py to flag numbers that SQL evidence does not support.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Grouped form first so "44.379" (pt) / "44,379" (en) is read as one number.
_EN = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_PT = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+|\.\d+)?"
_SCALE = r"thousand|millions?|milhões|milhão|mil|mi|k"


def _pattern(num: str) -> re.Pattern[str]:
    return re.compile(
        rf"(?<![\w.,])(?P<num>{num})(?P<tail>(?:\s*(?P<scale>{_SCALE})\b)?(?:\s?(?P<pct>%))?)",
        re.IGNORECASE,
    )


_EN_RE = _pattern(_EN)
_PT_RE = _pattern(_PT)

_SCALES = {
    "thousand": 1e3, "mil": 1e3, "k": 1e3,
    "million": 1e6, "millions": 1e6, "milhão": 1e6, "milhões": 1e6, "mi": 1e6,
}  # fmt: skip


@dataclass(frozen=True)
class Number:
    raw: str
    value: float  # as written, scale applied; "6.8%" -> 6.8
    tol: float  # 0.5 * 10**-decimals * scale + 1e-9
    percent: bool


def parse_numbers(text: str, language: str = "en") -> list[Number]:
    pt = language.lower().startswith("pt")
    rx = _PT_RE if pt else _EN_RE
    out: list[Number] = []
    for m in rx.finditer(_ISO_DATE.sub(" ", text)):
        s = m.group("num")
        if pt:
            s = s.replace(",", "|")  # decimal comma -> marker, then drop thousands dots
            # "1.5" (dot, not 3 digits) is a decimal; grouped "44.379" is thousands
            if "|" in s or re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
                s = s.replace(".", "").replace("|", ".")
        else:
            s = s.replace(",", "")
        decimals = len(s.split(".")[1]) if "." in s else 0
        scale = _SCALES.get((m.group("scale") or "").lower(), 1.0)
        out.append(
            Number(
                raw=m.group(0).strip(),
                value=float(s) * scale,
                tol=0.5 * 10**-decimals * scale + 1e-9,
                percent=m.group("pct") is not None,
            )
        )
    return out


def matches(n: Number, reference: float) -> bool:
    return abs(n.value - reference) <= n.tol or abs(n.value - reference * 100) <= n.tol
