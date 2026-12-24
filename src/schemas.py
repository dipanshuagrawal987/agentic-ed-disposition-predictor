"""Pydantic schemas + NEISS code tables (2019 coding manual, Appendices B, C, E, F)."""
from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

BODY_PART = {
    0: "internal", 30: "shoulder", 31: "upper trunk", 32: "elbow", 33: "lower arm", 34: "wrist",
    35: "knee", 36: "lower leg", 37: "ankle", 38: "pubic region", 75: "head", 76: "face",
    77: "eyeball", 79: "lower trunk", 80: "upper arm", 81: "upper leg", 82: "hand", 83: "foot",
    84: "25-50% of body", 85: "all parts of body (>50%)", 87: "not stated/unknown", 88: "mouth",
    89: "neck", 92: "finger", 93: "toe", 94: "ear",
}
DIAGNOSIS = {
    41: "ingested foreign object", 42: "aspirated foreign object", 46: "burn, electrical",
    47: "burn, not specified", 48: "burn, scald", 49: "burn, chemical", 50: "amputation",
    51: "burn, thermal", 52: "concussion", 53: "contusion/abrasion", 54: "crushing",
    55: "dislocation", 56: "foreign body", 57: "fracture", 58: "hematoma", 59: "laceration",
    60: "dental injury", 61: "nerve damage", 62: "internal organ injury", 63: "puncture",
    64: "strain or sprain", 65: "anoxia", 66: "hemorrhage", 67: "electric shock", 68: "poisoning",
    69: "submersion/drowning", 71: "other/not stated", 72: "avulsion", 73: "burn, radiation",
    74: "dermatitis/conjunctivitis",
}
LOCATION = {0: "not recorded", 1: "home", 2: "farm/ranch", 4: "street or highway",
            5: "other public property", 6: "manufactured (mobile) home", 7: "industrial place",
            8: "school/daycare", 9: "place of recreation or sports"}
FIRE = {0: "no fire / not recorded", 1: "fire, fire dept attended", 2: "fire, fire dept did not attend",
        3: "fire, fire dept attendance not recorded"}
GENDER = {0: "not recorded", 1: "male", 2: "female", 3: "non-binary/other"}
HISPANIC = {0: "not stated", 1: "yes", 2: "no"}
YESNO = {0: "no/not recorded", 1: "yes"}

ALLOWED = {
    "Gender": set(GENDER), "Hispanic": set(HISPANIC), "Body_Part": set(BODY_PART),
    "Diagnosis": set(DIAGNOSIS), "Body_Part_2": set(BODY_PART) | {0},
    "Diagnosis_2": set(DIAGNOSIS) | {0}, "Location": set(LOCATION), "Fire_Involvement": set(FIRE),
    "Alcohol": {0, 1}, "Drug": {0, 1},
}
# "Not recorded / none" fallback per field
FALLBACK = {"Age": 0, "Gender": 0, "Hispanic": 0, "Body_Part": 87, "Diagnosis": 71, "Body_Part_2": 0,
            "Diagnosis_2": 0, "Location": 0, "Fire_Involvement": 0, "Alcohol": 0, "Drug": 0,
            "Product_1": 0, "Product_2": 0, "Product_3": 0}


# ---- What the LLM sees: descriptive NAMES (small models choose names far better than numeric codes).
# JSON-schema enums constrain decoding to valid names; Python maps names -> NEISS codes.
BP_NAMES = {
    0: "internal (ingestion, poisoning, no external body part)", 30: "shoulder (incl. clavicle/collarbone)",
    31: "upper trunk (chest, ribs, upper/mid back)", 32: "elbow", 33: "lower arm (forearm; arm not specified)",
    34: "wrist", 35: "knee", 36: "lower leg (shin, calf, achilles)", 37: "ankle",
    38: "pubic region (genitals, groin)", 75: "head (scalp, skull, brain, head injury)",
    76: "face (forehead, nose, cheek, chin, jaw, eyelid, eye area)", 77: "eyeball",
    79: "lower trunk (hip, pelvis, lower back, buttocks, abdomen)", 80: "upper arm", 81: "upper leg (thigh, femur)",
    82: "hand", 83: "foot", 84: "25-50% of body", 85: "all parts of body (>50%)", 87: "not stated",
    88: "mouth (lip, tongue, teeth)", 89: "neck (cervical spine)", 92: "finger (incl. thumb)", 93: "toe", 94: "ear",
}
DX_NAMES = {
    41: "ingested foreign object", 42: "aspirated foreign object", 46: "burn, electrical",
    47: "burn, not specified", 48: "burn, scald (hot liquid/steam)", 49: "burn, chemical", 50: "amputation",
    51: "burn, thermal (flame/hot surface)", 52: "concussion", 53: "contusion or abrasion (bruise, scrape)",
    54: "crushing", 55: "dislocation", 56: "foreign body", 57: "fracture", 58: "hematoma", 59: "laceration (cut)",
    60: "dental injury", 61: "nerve damage", 62: "internal organ injury (incl. closed head injury, head injury)",
    63: "puncture", 64: "strain or sprain", 65: "anoxia (asphyxia, choking, CO)", 66: "hemorrhage",
    67: "electric shock", 68: "poisoning (incl. overdose, ingestion of drugs/chemicals)", 69: "submersion (drowning)",
    71: "other or not stated (incl. pain only)", 72: "avulsion", 73: "burn, radiation (incl. sunburn)",
    74: "dermatitis or conjunctivitis",
}
LOC_NAMES = {0: "not stated", 1: "home (incl. yard, driveway, someone else's home)", 2: "farm/ranch",
             4: "street or highway", 5: "other public property (store, restaurant, church, nursing home, parking lot)",
             6: "mobile/manufactured home", 7: "industrial place (factory, construction site, warehouse)",
             8: "school or daycare", 9: "place of recreation or sports (field, park, gym, pool, beach)"}
FIRE_NAMES = {0: "no fire", 1: "fire, fire dept attended", 2: "fire, fire dept did not attend",
              3: "fire, fire dept attendance not stated"}
SEX_NAMES = {1: "male", 2: "female", 3: "non-binary/other", 0: "not recorded"}
HISP_NAMES = {0: "not stated", 1: "yes", 2: "no"}


def _inv(d):
    return {v: k for k, v in d.items()}


BP_T = Literal[tuple(BP_NAMES.values())]
BP2_T = Literal[("none",) + tuple(BP_NAMES.values())]
DX_T = Literal[tuple(DX_NAMES.values())]
DX2_T = Literal[("none",) + tuple(DX_NAMES.values())]
LOC_T = Literal[tuple(LOC_NAMES.values())]
FIRE_T = Literal[tuple(FIRE_NAMES.values())]
SEX_T = Literal[tuple(SEX_NAMES.values())]
HISP_T = Literal[tuple(HISP_NAMES.values())]


class Extraction(BaseModel):
    """What the Extractor LLM returns. Products come back as short phrases; RAG turns them into codes."""
    age: int
    sex: SEX_T
    hispanic: HISP_T
    body_part: BP_T
    diagnosis: DX_T
    body_part_2: BP2_T
    diagnosis_2: DX2_T
    products: List[str]
    location: LOC_T
    fire: FIRE_T
    alcohol: bool
    drug: bool

    @field_validator("products")
    @classmethod
    def _max3(cls, v):
        return [p for p in v if isinstance(p, str) and p.strip()][:3]

    def to_fields(self) -> dict:
        return {"Age": self.age, "Gender": _inv(SEX_NAMES)[self.sex], "Hispanic": _inv(HISP_NAMES)[self.hispanic],
                "Body_Part": _inv(BP_NAMES)[self.body_part], "Diagnosis": _inv(DX_NAMES)[self.diagnosis],
                "Body_Part_2": 0 if self.body_part_2 == "none" else _inv(BP_NAMES)[self.body_part_2],
                "Diagnosis_2": 0 if self.diagnosis_2 == "none" else _inv(DX_NAMES)[self.diagnosis_2],
                "Location": _inv(LOC_NAMES)[self.location], "Fire_Involvement": _inv(FIRE_NAMES)[self.fire],
                "Alcohol": int(self.alcohol), "Drug": int(self.drug)}


def fields_to_llm(f: dict, products: list[str]) -> dict:
    """Inverse of to_fields: true NEISS codes -> the LLM's answer format (for few-shot examples)."""
    return {"age": int(f["Age"]), "sex": SEX_NAMES.get(int(f["Gender"]), "not recorded"),
            "hispanic": "not stated", "body_part": BP_NAMES[int(f["Body_Part"])],
            "diagnosis": DX_NAMES[int(f["Diagnosis"])],
            "body_part_2": "none" if not f["Body_Part_2"] else BP_NAMES[int(f["Body_Part_2"])],
            "diagnosis_2": "none" if not f["Diagnosis_2"] else DX_NAMES[int(f["Diagnosis_2"])],
            "products": products, "location": LOC_NAMES[int(f["Location"])],
            "fire": FIRE_NAMES[int(f["Fire_Involvement"])], "alcohol": bool(f["Alcohol"]), "drug": bool(f["Drug"])}


class ProductPick(BaseModel):
    codes: List[int] = Field(description="one chosen product code per phrase, in the same order; 0 if none fits")


def label(field: str, value: int) -> str:
    tables = {"Gender": GENDER, "Hispanic": HISPANIC, "Body_Part": BODY_PART, "Diagnosis": DIAGNOSIS,
              "Body_Part_2": {0: "none", **BODY_PART}, "Diagnosis_2": {0: "none", **DIAGNOSIS},
              "Location": LOCATION, "Fire_Involvement": FIRE, "Alcohol": YESNO, "Drug": YESNO}
    if field == "Age":
        v = int(value)
        if v == 0:
            return "age not recorded"
        return f"{v - 200} months" if v > 200 else f"{v} years"
    if field in tables:
        return tables[field].get(int(value), f"code {value}")
    return str(value)
