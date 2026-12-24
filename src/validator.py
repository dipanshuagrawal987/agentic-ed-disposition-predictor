"""Validator agent, rule part. Deterministic checks; failures go back to the Extractor."""
import re

from src.products import is_known
from src.schemas import ALLOWED, FALLBACK

FIRE_WORDS = re.compile(r"FIRE|FLAME|BURN|SMOKE|BLAZE|ARSON|EXPLO", re.I)
LEAD = re.compile(r"^\s*(\d{1,3})\s*(YO|YR|Y/O|MO|WK|DO|D)\s*([MFX])", re.I)


def lead_token(narr: str):
    """Age code and gender from the leading token ("34YOF", "8MOM"), or (None, None)."""
    m = LEAD.match(narr or "")
    if not m:
        return None, None
    n, unit, sex = int(m.group(1)), m.group(2).upper(), m.group(3).upper()
    if unit in ("YO", "YR", "Y/O"):
        age = n if n >= 2 else 200 + 12 * n
    elif unit == "MO":
        age = 200 + n if n < 24 else n // 12
        age = 201 if n == 0 else age
    else:  # weeks or days
        age = 201 if (unit == "WK" and n < 8) or unit in ("DO", "D") else 200 + max(1, n // 4)
    return age, {"M": 1, "F": 2}.get(sex, 0)


def check(fields: dict, narrative: str) -> list[str]:
    """fields: the 14 NEISS fields (codes). Returns a list of human-readable errors."""
    errs = []
    for f, allowed in ALLOWED.items():
        if int(fields.get(f, -1)) not in allowed:
            errs.append(f"{f}={fields.get(f)} is not a valid code (allowed: {sorted(allowed)})")
    age = int(fields.get("Age", -1))
    if not (0 <= age <= 120 or 201 <= age <= 223):
        errs.append(f"age={age} invalid: use years 0-120, or 201-223 (200 + months) for under 2 years")
    b2, d2 = int(fields.get("Body_Part_2", 0)), int(fields.get("Diagnosis_2", 0))
    if (b2 != 0) != (d2 != 0):
        errs.append("body_part_2 and diagnosis_2 must both be \"none\" (no second injury) or both be filled")
    if int(fields.get("Fire_Involvement", 0)) > 0 and not FIRE_WORDS.search(narrative or ""):
        errs.append("fire is set but the narrative mentions no fire, flame, burn or smoke: use \"no fire\"")
    for p in ("Product_1", "Product_2", "Product_3"):
        if p in fields and not is_known(fields[p]):
            errs.append(f"{p}={fields[p]} is not in the NEISS product list")
    t_age, t_sex = lead_token(narrative)
    if t_age is not None and age != t_age:
        errs.append(f"age={age} disagrees with the leading age token of the narrative (expected {t_age})")
    if t_sex and int(fields.get("Gender", -1)) != t_sex:
        errs.append(f"sex disagrees with the leading token (expected {'male' if t_sex == 1 else 'female'})")
    return errs


def coerce(fields: dict) -> dict:
    """After the retry budget is used up: replace any still-invalid value with its not-recorded code."""
    out = dict(fields)
    for f, allowed in ALLOWED.items():
        if int(out.get(f, -1)) not in allowed:
            out[f] = FALLBACK[f]
    age = int(out.get("Age", 0))
    if not (0 <= age <= 120 or 201 <= age <= 223):
        out["Age"] = 0
    if (out["Body_Part_2"] != 0) != (out["Diagnosis_2"] != 0):
        out["Body_Part_2"], out["Diagnosis_2"] = 0, 0
    for p in ("Product_1", "Product_2", "Product_3"):
        if not is_known(out.get(p, 0)):
            out[p] = 0
    return out
