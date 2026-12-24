"""LangGraph StateGraph wiring the whole pipeline.

mask -> extract -> validate -(retry)-> extract ... -> route_features -> specialists_meta -> shap -> explain -> gate
"""
import json
import time
from typing import TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

from src.config import LOGS
from src.explain import explain, groundedness, meta_drivers, shap_top
from src.extractor import extract
from src.gate import gate
from src.masking import mask
from src.products import category_of
from src.rag import pick_products
from src.schemas import FALLBACK
from src.stack import predict
from src.validator import check, coerce

MAX_RETRIES = 2
NODE_LOG = LOGS / "nodes.jsonl"


class CaseState(TypedDict, total=False):
    case_id: str
    narrative_raw: str
    narrative_masked: str
    extracted: dict | None          # 14 raw fields
    first_extracted: dict | None    # first attempt, before any validator retry
    first_errors: list
    llm_answer: dict | None         # the Extractor's raw answer (named options), fed back on retry
    rag_candidates: list
    product_phrases: list
    features: dict | None           # after product -> category mapping
    validation_errors: list
    retries: int
    needs_human: bool
    valid_json: bool
    specialist_probs: dict | None
    meta_probs: list | None
    prediction: int | None
    shap_top: dict | None
    meta_drivers: list | None
    explanation: str | None
    explain_source: str | None
    grounded: bool
    grounded_problems: list
    route: str | None
    gate_reasons: list
    timings: dict


def _timed(name):
    def deco(fn):
        def wrapper(state):
            t0 = time.time()
            out = fn(state) or {}
            dt = round(time.time() - t0, 3)
            timings = dict(state.get("timings") or {})
            timings[name] = round(timings.get(name, 0) + dt, 3)
            out["timings"] = timings
            with open(NODE_LOG, "a") as f:
                f.write(json.dumps({"case_id": state.get("case_id"), "node": name, "seconds": dt,
                                    "retries": state.get("retries", 0)}) + "\n")
            return out
        return wrapper
    return deco


@_timed("mask")
def n_mask(s):
    return {"narrative_masked": mask(s.get("narrative_raw") or s.get("narrative_masked", "")),
            "retries": 0, "validation_errors": [], "needs_human": False}


@_timed("extract")
def n_extract(s):
    prev = s.get("llm_answer")
    errs = s.get("validation_errors") or None
    parsed, info = extract(s["narrative_masked"], s.get("case_id", ""), errs, prev if errs else None)
    if parsed is None:  # invalid JSON -> everything not-recorded, let validator/gate handle it
        fields = {k: v for k, v in FALLBACK.items() if not k.startswith("Product")}
        out = {"extracted": fields, "product_phrases": [], "valid_json": False}
        if not s.get("retries"):
            out["first_extracted"] = dict(fields)
        return out
    out = {"extracted": parsed.to_fields(), "product_phrases": parsed.products,
           "valid_json": s.get("valid_json", True), "llm_answer": parsed.model_dump()}
    if not s.get("retries"):
        out["first_extracted"] = dict(out["extracted"])
    return out


@_timed("validate")
def n_validate(s):
    fields = dict(s["extracted"])
    phrases = s.get("product_phrases") or []
    if s.get("_phr") != phrases:  # RAG only when the phrases changed
        codes, cands = pick_products(s["narrative_masked"], phrases, s.get("case_id", ""))
        cand_codes = [[c for c, _ in cs] for cs in cands]
    else:
        codes, cand_codes = s["_codes"], s.get("rag_candidates", [])
    fields.update({"Product_1": codes[0], "Product_2": codes[1], "Product_3": codes[2]})
    errs = check(fields, s["narrative_masked"])
    out = {"extracted": fields, "validation_errors": errs, "_phr": phrases, "_codes": codes,
           "rag_candidates": cand_codes}
    if not s.get("retries"):
        out["first_extracted"] = {**s.get("first_extracted", fields), "Product_1": codes[0],
                                  "Product_2": codes[1], "Product_3": codes[2]}
        out["first_errors"] = errs
    if errs and s.get("retries", 0) >= MAX_RETRIES:
        out["needs_human"] = True
    return out


def after_validate(s):
    if not s["validation_errors"]:
        return "ok"
    if s.get("retries", 0) < MAX_RETRIES:
        return "retry"
    return "give_up"


@_timed("retry")
def n_retry(s):
    return {"retries": s.get("retries", 0) + 1}


@_timed("route_features")
def n_route(s):
    f = coerce(s["extracted"]) if s["validation_errors"] else dict(s["extracted"])
    for i in (1, 2, 3):
        f[f"C_Product_{i}"] = category_of(f[f"Product_{i}"])
    return {"features": f}


@_timed("specialists_meta")
def n_stack(s):
    pred, meta, spec = predict(pd.DataFrame([s["features"]]))
    return {"prediction": int(pred[0]), "meta_probs": [float(x) for x in meta[0]],
            "specialist_probs": {k: [float(x) for x in v[0]] for k, v in spec.items()}}


@_timed("shap")
def n_shap(s):
    return {"shap_top": shap_top(s["features"], s["prediction"]),
            "meta_drivers": meta_drivers({k: np.array(v) for k, v in s["specialist_probs"].items()},
                                         s["prediction"])}


@_timed("explain")
def n_explain(s):
    note, src, _ = explain(s, s.get("case_id", ""))
    ok, problems = groundedness(note, src)
    return {"explanation": note, "explain_source": src, "grounded": ok, "grounded_problems": problems}


@_timed("gate")
def n_gate(s):
    route, reasons = gate(s.get("needs_human", False), s["meta_probs"], s["prediction"])
    return {"route": route, "gate_reasons": reasons}


class _State(CaseState, total=False):  # private scratch keys for RAG caching
    _phr: list
    _codes: list


def build_graph(with_explainer: bool = True):
    g = StateGraph(_State)
    g.add_node("mask", n_mask)
    g.add_node("extract", n_extract)
    g.add_node("validate", n_validate)
    g.add_node("retry", n_retry)
    g.add_node("route_features", n_route)
    g.add_node("specialists_meta", n_stack)
    g.add_node("shap", n_shap)
    g.add_node("explain", n_explain)
    g.add_node("gate", n_gate)
    g.set_entry_point("mask")
    g.add_edge("mask", "extract")
    g.add_edge("extract", "validate")
    g.add_conditional_edges("validate", after_validate,
                            {"retry": "retry", "ok": "route_features", "give_up": "route_features"})
    g.add_edge("retry", "extract")
    g.add_edge("route_features", "specialists_meta")
    g.add_edge("specialists_meta", "shap")
    if with_explainer:
        g.add_edge("shap", "explain")
        g.add_edge("explain", "gate")
    else:
        g.add_edge("shap", "gate")
    g.add_edge("gate", END)
    return g.compile()


_APP = None


def run_case(narrative: str, case_id: str = "demo") -> dict:
    global _APP
    if _APP is None:
        _APP = build_graph()
    return _APP.invoke({"case_id": case_id, "narrative_raw": narrative})
