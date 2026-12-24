"""Metrics against generated ground truth."""
from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .data import load_truth_attrs
from .schema import ATTRIBUTES, level1, level2
from .units import close


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 4), round(r, 4), round(f, 4)


def extraction_scores(enriched: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Per-attribute precision/recall of final values vs observable ground truth.
    A wrong value counts as both a false positive and a false negative."""
    t = truth.set_index("sku")
    rows = []
    for a in ATTRIBUTES:
        tp = fp = fn = 0
        for r in enriched.itertuples():
            gt = load_truth_attrs(t.at[r.sku, "observable_attrs"]).get(a)
            pv = getattr(r, a)
            if isinstance(pv, list):
                pv = tuple(pv)
            if pv is not None and pv == pv and gt is not None and close(pv, gt):
                tp += 1
            else:
                if pv is not None and pv == pv:
                    fp += 1
                if gt is not None:
                    fn += 1
        p, rcl, f = _prf(tp, fp, fn)
        rows.append({"attribute": a, "support": tp + fn, "precision": p, "recall": rcl, "f1": f})
    df = pd.DataFrame(rows)
    return df


def micro_extraction(enriched, truth) -> dict:
    t = truth.set_index("sku")
    tp = fp = fn = 0
    for r in enriched.itertuples():
        gt_all = load_truth_attrs(t.at[r.sku, "observable_attrs"])
        for a in ATTRIBUTES:
            gt, pv = gt_all.get(a), getattr(r, a)
            pv = tuple(pv) if isinstance(pv, list) else pv
            has = pv is not None and pv == pv
            if has and gt is not None and close(pv, gt):
                tp += 1
            else:
                fp += has
                fn += gt is not None
    p, r, f = _prf(tp, fp, fn)
    return {"precision": p, "recall": r, "f1": f}


def taxonomy_scores(pred_leaves: list[str], true_leaves: list[str]) -> dict:
    return {
        "leaf_accuracy": round(accuracy_score(true_leaves, pred_leaves), 4),
        "leaf_macro_f1": round(f1_score(true_leaves, pred_leaves, average="macro"), 4),
        "l1_macro_f1": round(f1_score([level1(x) for x in true_leaves], [level1(x) for x in pred_leaves], average="macro"), 4),
        "l2_macro_f1": round(f1_score([level2(x) for x in true_leaves], [level2(x) for x in pred_leaves], average="macro"), 4),
    }


def conflict_scores(enriched: pd.DataFrame, truth: pd.DataFrame) -> dict:
    t = truth.set_index("sku")
    tp = fp = fn = 0
    for r in enriched.itertuples():
        pred = {c["attr"] for c in json.loads(r.conflicts)}
        gt = set(json.loads(t.at[r.sku, "conflicts"]))
        tp += len(pred & gt); fp += len(pred - gt); fn += len(gt - pred)
    p, rc, f = _prf(tp, fp, fn)
    return {"precision": p, "recall": rc, "f1": f, "true_conflicts": tp + fn}


def missing_scores(enriched: pd.DataFrame, truth: pd.DataFrame) -> dict:
    t = truth.set_index("sku")
    tp = fp = fn = 0
    for r in enriched.itertuples():
        pred = set(filter(None, r.missing_required.split(",")))
        gt = set(json.loads(t.at[r.sku, "missing_required"]))
        tp += len(pred & gt); fp += len(pred - gt); fn += len(gt - pred)
    p, rc, f = _prf(tp, fp, fn)
    return {"precision": p, "recall": rc, "f1": f, "true_missing": tp + fn}
