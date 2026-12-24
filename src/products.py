"""Product code -> title / 14-category lookup (product_category_map.csv + coding manual Appendix H)."""
import importlib.util
import json
from functools import lru_cache

import pandas as pd

from src.config import REF

_spec = importlib.util.spec_from_file_location("categorize_products", REF / "categorize_products.py")
_cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cp)
CATEGORIES = _cp.CATEGORIES


@lru_cache(maxsize=1)
def _tables():
    manual = {int(k): v for k, v in json.load(open(REF / "product_codes_appendixH.json", encoding="utf-8")).items()}
    cmap = pd.read_csv(REF / "product_category_map.csv")
    cat = dict(zip(cmap["code"].astype(int), cmap["category_code"].astype(int)))
    titles = dict(manual)
    for c, t in zip(cmap["code"].astype(int), cmap["title"]):
        titles.setdefault(c, t)
    return manual, cat, titles


def category_of(code) -> int:
    code = int(code or 0)
    _, cat, _ = _tables()
    if code in cat:
        return cat[code]
    manual, _, _ = _tables()
    return _cp.CAT2CODE[_cp.classify(code, manual.get(code, ""))]


def title_of(code) -> str:
    code = int(code or 0)
    if code == 0:
        return "none"
    return _tables()[2].get(code, f"unknown product {code}")


def is_known(code) -> bool:
    code = int(code or 0)
    manual, cat, _ = _tables()
    return code == 0 or code in manual or code in cat


def catalog() -> dict:
    """code -> title for every known product (RAG index source), excluding 0."""
    return {c: t for c, t in _tables()[2].items() if c != 0}
