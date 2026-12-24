"""Outcome-word masking. Every narrative passes through mask() before any model sees it."""
import re

MASK_PATTERNS = [
    r"ADMIT\w*", r"TRANSF\w*", r"XFER\w*", r"T/F", r"TX TO", r"OBS", r"OBSERVATION",
    r"DOA", r"DIED", r"EXPIRED", r"DECEASED", r"PRONOUNCED\w*", r"RELEASED",
    r"DISCHARG\w*", r"D/C", r"LWBS", r"AMA", r"LEFT WITHOUT BEING SEEN",
    # Added after a residual-leakage check on masked text
    # (Fatality rows: DEAD/DEATH 14.1%, PASSED AWAY 4.6%).
    r"DEAD", r"DEATH", r"PASSED AWAY",
]

# Word-bounded, case-insensitive. Patterns with '/' or spaces need lookarounds instead of \b
# on the non-word side, so we use (?<![A-Za-z0-9]) ... (?![A-Za-z0-9]).
_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:" + "|".join(sorted(MASK_PATTERNS, key=len, reverse=True)) + r")(?![A-Za-z0-9])",
    re.IGNORECASE,
)


def mask(text) -> str:
    if not isinstance(text, str):
        return ""
    return _RE.sub("[MASK]", text)


def pattern_hits(text: str) -> dict:
    """For the leakage table: which individual patterns occur in the text."""
    out = {}
    for p in MASK_PATTERNS:
        out[p] = bool(re.search(r"(?<![A-Za-z0-9])" + p + r"(?![A-Za-z0-9])", text or "", re.IGNORECASE))
    return out
