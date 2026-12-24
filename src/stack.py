"""The already-trained ML stack: 4 specialists + isotonic calibrators + LogReg meta-learner.
It is loaded as it is. Nothing is retrained here."""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.config import CLASSES, MODELS


@lru_cache(maxsize=1)
def load_stack() -> dict:
    return joblib.load(MODELS / "stack" / "stacked_pipeline.joblib")


def _align(model, proba, classes):
    out = np.zeros((len(proba), len(classes)))
    for j, cls in enumerate(model.classes_):
        if cls in classes:
            out[:, list(classes).index(cls)] = proba[:, j]
    return out


def predict(df_rows: pd.DataFrame):
    """Returns (pred_classes, meta_probs [n,5], specialist_probs {name: [n,5]})."""
    art = load_stack()
    classes = list(art["classes"])
    spec_out = {}
    for name in art["specialist_order"]:
        X = df_rows[art["feature_subsets"][name]].astype(float)
        m = art["specialists"][name]
        p = _align(m, m.predict_proba(X), classes)
        for c in range(len(classes)):
            p[:, c] = art["calibrators"][name][c].transform(p[:, c])
        s = p.sum(axis=1, keepdims=True)
        p /= np.where(s > 0, s, 1)
        spec_out[name] = p
    meta_in = np.concatenate([spec_out[n] for n in art["specialist_order"]], axis=1)
    meta = _align(art["meta_learner"], art["meta_learner"].predict_proba(meta_in), classes)
    preds = np.array([classes[i] for i in meta.argmax(axis=1)])
    return preds, meta, spec_out


def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
    out = {
        "macro_F1": f1_score(y_true, y_pred, average="macro", labels=CLASSES, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
    }
    rec = recall_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    prec = precision_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    for c, r, p in zip(CLASSES, rec, prec):
        out[f"recall_{c}"] = r
        out[f"precision_{c}"] = p
    return out
