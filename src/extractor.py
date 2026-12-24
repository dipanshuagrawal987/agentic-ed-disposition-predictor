"""Extractor agent: masked narrative -> 14 NEISS fields.
The LLM picks NAMED options (JSON-schema enums, so only valid choices can be produced); Python maps names
to NEISS codes. Products come back as short phrases; the Validator's RAG step turns them into codes."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import PROCESSED, SEED
from src.llm import chat_json
from src.products import title_of
from src.schemas import Extraction, fields_to_llm

SYSTEM = """You are a NEISS injury coder. Read ONE emergency-department injury narrative and fill in the fields.
Words that reveal the patient's outcome were replaced by [MASK]; ignore them. Use ONLY what the narrative says.
If something is not stated, choose "not stated"/"none"/false. Never guess.

FIELD RULES
- age: from the leading token, e.g. "34YOF" = 34-year-old female, "8MOM" = 8-month-old male.
  2 years or older: age in years (34YOF -> 34). Under 2 years: 200 + months (8MOM -> 208, 18MOF -> 218,
  newborn or under 8 weeks -> 201). 0 if unknown.
- sex: from the leading token (M = male, F = female).
- hispanic: almost never stated -> "not stated".
- body_part / diagnosis: the PRIMARY injury, usually written after "DX". Pick the closest named option.
  "closed head injury"/"head injury"/"CHI" -> body_part head, diagnosis internal organ injury.
  "pain" or no clear injury -> diagnosis "other or not stated (incl. pain only)".
- body_part_2 / diagnosis_2: a SECOND, different injury listed in DX; otherwise both "none".
  They must be both "none" or both filled.
- products: up to 3 short phrases naming the consumer products, furniture, structures, vehicles or sports
  involved (e.g. "stairs", "floor", "bicycle", "basketball", "bed", "kitchen knife"). Most important first. [] if none.
- location: only if the narrative states or clearly implies the place ("AT HOME" -> home, "AT SCHOOL" -> school,
  playing a sport at a field/park/gym -> place of recreation or sports, car crash/road -> street or highway).
  Otherwise "not stated".
- fire: only if fire, flames or smoke are involved. If fire dept attendance is not mentioned use
  "fire, fire dept attendance not stated". Hot-surface or scald burns without fire are "no fire".
- alcohol: true only if alcohol use or intoxication (ETOH, drunk, drinking, beer) is mentioned.
- drug: true only if drug use (marijuana, opioids, cocaine, heroin, meth, illicit drugs, drug overdose) is mentioned.

Return only JSON matching the schema."""


@lru_cache(maxsize=1)
def fewshot() -> list[dict]:
    """4 worked examples from TRAIN only (seed 42), cached to data/processed/fewshot.json."""
    path = PROCESSED / "fewshot.json"
    if path.exists():
        return json.loads(path.read_text())
    df = pd.read_parquet(PROCESSED / "neiss_masked.parquet")
    tr = df[(df["split"] == "train") & (df["Narrative_masked"].str.len().between(70, 200))]
    rng = np.random.RandomState(SEED)
    picks = [
        tr[(tr["Body_Part_2"] != 0) & (tr["Product_2"] != 0) & (tr["Location"] == 1)],
        tr[(tr["Age"] > 200)],
        tr[(tr["Alcohol"] == 1) & (tr["Location"] != 0)],
        tr[(tr["Location"] == 9) & (tr["Product_1"] != 0)],
    ]
    out = []
    for sub in picks:
        r = sub.iloc[rng.randint(len(sub))]
        prods = [title_of(p).split(" (")[0].lower() for p in (r.Product_1, r.Product_2, r.Product_3) if p]
        out.append({"case_id": str(r.CPSC_Case_Number), "narrative": r.Narrative_masked,
                    "answer": fields_to_llm(r.to_dict(), prods)})
    path.write_text(json.dumps(out, indent=1))
    return out


def build_user_prompt(narrative: str, errors: list[str] | None = None, previous: dict | None = None) -> str:
    parts = ["EXAMPLES"]
    for ex in fewshot():
        parts.append(f"Narrative: {ex['narrative']}\nJSON: {json.dumps(ex['answer'])}")
    parts.append(f"\nNOW CODE THIS NARRATIVE\nNarrative: {narrative}")
    if errors:
        parts.append("\nYour previous answer was:\n" + json.dumps(previous) +
                     "\nIt failed these checks. Fix them:\n- " + "\n- ".join(errors))
    parts.append("JSON:")
    return "\n\n".join(parts)


def extract(narrative: str, case_id: str = "", errors=None, previous=None):
    """Returns (Extraction | None, info)."""
    parsed, raw, info = chat_json(SYSTEM, build_user_prompt(narrative, errors, previous), Extraction,
                                  case_id=case_id, agent="extractor", max_tokens=220, log_gpu=True)
    info["valid_json"] = parsed is not None
    return parsed, info
