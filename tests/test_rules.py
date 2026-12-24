"""Unit tests for masking and the Validator rule checks. Run: .venv/Scripts/python.exe -m pytest -q tests"""
from src.masking import mask
from src.validator import check, coerce, lead_token

GOOD = {"Age": 34, "Gender": 2, "Hispanic": 0, "Body_Part": 82, "Diagnosis": 59, "Body_Part_2": 0,
        "Diagnosis_2": 0, "Product_1": 478, "Product_2": 0, "Product_3": 0, "Location": 1,
        "Fire_Involvement": 0, "Alcohol": 0, "Drug": 0}
NARR = "34YOF WAS WASHING A GLASS THAT BROKE. DX: LACERATION TO RIGHT HAND"


def test_mask_outcome_words():
    t = mask("PT ADMITTED, LATER TRANSFERRED; DOA. HELD FOR OBS. T/F TO OSH. D/C HOME. LWBS AMA")
    for w in ("ADMITTED", "TRANSFERRED", "DOA", "OBS", "T/F", "D/C", "LWBS", "AMA"):
        assert w not in t
    assert mask("OBSTRUCTION AND DRAMA") == "OBSTRUCTION AND DRAMA"  # word-bounded


def test_lead_token():
    assert lead_token("34YOF FELL") == (34, 2)
    assert lead_token("8MOM ROLLED OFF BED") == (208, 1)
    assert lead_token("18MOF") == (218, 2)
    assert lead_token("3WKM") == (201, 1)
    assert lead_token("PT FELL") == (None, None)


def test_valid_case_passes():
    assert check(GOOD, NARR) == []


def test_invalid_code():
    assert any("Body_Part" in e for e in check({**GOOD, "Body_Part": 99}, NARR))


def test_second_injury_pairing():
    assert any("body_part_2" in e for e in check({**GOOD, "Body_Part_2": 75}, NARR))


def test_fire_needs_fire_words():
    assert any("fire" in e for e in check({**GOOD, "Fire_Involvement": 1}, NARR))
    assert not any("fire" in e for e in check({**GOOD, "Fire_Involvement": 3}, NARR + " HOUSE FIRE"))


def test_age_and_sex_vs_token():
    errs = check({**GOOD, "Age": 43, "Gender": 1}, NARR)
    assert any("age=" in e for e in errs) and any("sex" in e for e in errs)


def test_unknown_product():
    assert any("Product_1" in e for e in check({**GOOD, "Product_1": 9999}, NARR))


def test_coerce_fixes_everything():
    bad = {**GOOD, "Body_Part": 99, "Body_Part_2": 75, "Product_1": 9999, "Age": 500}
    fixed = coerce(bad)
    assert fixed["Body_Part"] == 87 and fixed["Body_Part_2"] == 0 and fixed["Product_1"] == 0 and fixed["Age"] == 0
