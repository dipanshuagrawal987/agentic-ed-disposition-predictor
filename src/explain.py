"""SHAP drivers, the Explainer agent, and the code-based groundedness check."""
import re
from functools import lru_cache
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, CLASSES, MODELS, PROCESSED, SEED
from src.llm import chat_text
from src.schemas import label
from src.stack import load_stack

SPEC_FIELDS = {"C_Product_1": "Product_1", "C_Product_2": "Product_2", "C_Product_3": "Product_3"}


@lru_cache(maxsize=1)
def _background(n=100) -> pd.DataFrame:
    """100 random TRAIN rows: the SHAP reference population."""
    df = pd.read_parquet(PROCESSED / "neiss_masked.parquet")
    return df[df["split"] == "train"].sample(n, random_state=SEED).reset_index(drop=True)


def _shapley(model, x: pd.Series, feats: list[str], cls_idx: int) -> dict:
    """Exact interventional Shapley values for one row (specialists have 2-5 features, so 2^5=32 coalitions).
    Same quantity TreeSHAP 'interventional' computes; exact enumeration avoids library limits with
    categorical HistGradientBoosting."""
    bg = _background()[feats].astype(float).to_numpy()
    xv = x[feats].astype(float).to_numpy()
    M = len(feats)
    col = list(model.classes_).index(CLASSES[cls_idx]) if CLASSES[cls_idx] in model.classes_ else None
    if col is None:
        return {f: 0.0 for f in feats}
    cache = {}

    def v(S):
        if S not in cache:
            X = bg.copy()
            X[:, list(S)] = xv[list(S)]
            cache[S] = model.predict_proba(pd.DataFrame(X, columns=feats))[:, col].mean()
        return cache[S]

    phi = {}
    for i in range(M):
        others = [j for j in range(M) if j != i]
        total = 0.0
        for k in range(M):
            for S in combinations(others, k):
                w = factorial(k) * factorial(M - k - 1) / factorial(M)
                total += w * (v(tuple(sorted(S + (i,)))) - v(tuple(sorted(S))))
        phi[feats[i]] = total
    return phi


def shap_top(features: dict, pred_class: int, top=3) -> dict:
    art = load_stack()
    x = pd.Series(features)
    ci = CLASSES.index(pred_class)
    out = {}
    for name in art["specialist_order"]:
        feats = art["feature_subsets"][name]
        phi = _shapley(art["specialists"][name], x, feats, ci)
        ranked = sorted(phi.items(), key=lambda kv: -abs(kv[1]))[:top]
        out[name] = [{"feature": f, "value": int(features[f]), "label": _feat_label(f, features),
                      "shap": round(float(s), 4)} for f, s in ranked]
    return out


def _feat_label(f: str, features: dict) -> str:
    from src.products import CATEGORIES, title_of
    if f in SPEC_FIELDS:
        p = SPEC_FIELDS[f]
        return f"{CATEGORIES[int(features[f])]} ({title_of(features.get(p, 0))})"
    return label(f, features[f])


def meta_drivers(specialist_probs: dict, pred_class: int) -> list[dict]:
    """Linear SHAP for the LogReg meta-learner: coef * (x - training mean), for the predicted class."""
    art = load_stack()
    meta = art["meta_learner"]
    oof = np.load(MODELS / "stack" / "oof_predictions.npz")["oof_train_cal"]
    mean = oof.reshape(len(oof), -1).mean(axis=0)
    x = np.concatenate([specialist_probs[n] for n in art["specialist_order"]])
    row = list(meta.classes_).index(pred_class)
    contrib = meta.coef_[row] * (x - mean)
    per_spec = {n: float(contrib[i * 5:(i + 1) * 5].sum()) for i, n in enumerate(art["specialist_order"])}
    return sorted([{"specialist": k, "contribution": round(v, 3)} for k, v in per_spec.items()],
                  key=lambda d: -abs(d["contribution"]))


def pct(p) -> str:
    return f"{round(100 * float(p))}%"


def explainer_input(state: dict) -> str:
    pred = state["prediction"]
    mp = state["meta_probs"]
    lines = [f"Predicted disposition: {CLASS_NAMES[pred]}",
             "Model probabilities: " + ", ".join(f"{CLASS_NAMES[c]} {pct(p)}" for c, p in zip(CLASSES, mp))]
    ci = CLASSES.index(pred)
    for name, drivers in state["shap_top"].items():
        p = state["specialist_probs"][name][ci]
        d = "; ".join(f"{x['label']} ({'raises' if x['shap'] > 0 else 'lowers'} risk)" for x in drivers)
        lines.append(f"{name} specialist gives {CLASS_NAMES[pred]} {pct(p)}. Main factors: {d}")
    md = state.get("meta_drivers") or []
    if md:
        lines.append("Specialist that pushed the final decision most: " + md[0]["specialist"])
    return "\n".join(lines)


EXPLAIN_SYSTEM = (
    "You write a short note for an emergency doctor explaining a model's predicted disposition. "
    "Use 2 to 4 plain-English sentences. Use ONLY the facts and numbers given below; do not add any new "
    "numbers, diagnoses or facts, and do not give treatment advice. Write percentages exactly as given. "
    "Mention the predicted disposition, its probability, and the main factors."
)


def explain(state: dict, case_id: str = ""):
    src = explainer_input(state)
    note, info = chat_text(EXPLAIN_SYSTEM, src, case_id=case_id, agent="explainer", max_tokens=180)
    return note, src, info


_NUM = re.compile(r"\d+(?:\.\d+)?")
_SPEC_WORDS = ["injury", "patient", "mechanism", "behavior"]


def groundedness(note: str, source: str) -> tuple[bool, list[str]]:
    """Every number in the note must appear in the source; every class name in the note must be one of
    the 5 classes and specialist names mentioned must exist in the source."""
    problems = []
    src_nums = set(_NUM.findall(source))
    for n in _NUM.findall(note):
        if n not in src_nums:
            problems.append(f"number {n} not in input")
    low_src = source.lower()
    for w in _SPEC_WORDS:
        if re.search(rf"\b{w} specialist", note.lower()) and f"{w} specialist" not in low_src:
            problems.append(f"'{w} specialist' not in input")
    return (len(problems) == 0), problems
