"""3-level taxonomy classifier: TF-IDF (word + char n-grams) + logistic regression,
decoded top-down so the predicted path is always a valid taxonomy path."""
from __future__ import annotations

import re
import warnings

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .gazetteer import PROMO_WORDS
from .schema import TAXONOMY, level1, level2

# scikit-learn >= 1.10 renames C -> alpha; keep C for compatibility with older releases
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def clean_text(title: str, description: str = "") -> str:
    t = f"{title} {title} {description}".lower()  # title counted twice: stronger signal
    for w in PROMO_WORDS:
        t = t.replace(w, " ")
    return re.sub(r"\s+", " ", t)


class TaxonomyClassifier:
    def __init__(self, C: float = 8.0, seed: int = 0):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(C=C, max_iter=3000, random_state=seed)

    def _X(self, texts, fit=False):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts: list[str], leaves: list[str]) -> "TaxonomyClassifier":
        unknown = set(leaves) - set(TAXONOMY)
        if unknown:
            raise ValueError(f"labels not in taxonomy: {unknown}")
        self.clf.fit(self._X(texts, fit=True), leaves)
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.clf.predict_proba(self._X(texts))

    def predict(self, texts: list[str]) -> list[dict]:
        """Top-down decode: pick L1 by summed leaf mass, then L2 within it, then leaf."""
        P = self.predict_proba(texts)
        classes = list(self.clf.classes_)
        out = []
        for row in P:
            by_l1: dict[str, float] = {}
            for c, p in zip(classes, row):
                by_l1[level1(c)] = by_l1.get(level1(c), 0) + p
            l1 = max(by_l1, key=by_l1.get)
            by_l2: dict[str, float] = {}
            for c, p in zip(classes, row):
                if level1(c) == l1:
                    by_l2[level2(c)] = by_l2.get(level2(c), 0) + p
            l2 = max(by_l2, key=by_l2.get)
            cands = [(p, c) for c, p in zip(classes, row) if level2(c) == l2]
            p_leaf, leaf = max(cands)
            out.append({"leaf": leaf, "l1": l1, "l2": l2, "confidence": float(p_leaf),
                        "l1_confidence": float(by_l1[l1])})
        return out


class FlatPerLevel:
    """Baseline: three independent classifiers (one per level). Can produce invalid paths."""

    def __init__(self):
        self.models = {}

    def fit(self, texts, leaves):
        for name, fn in (("l1", level1), ("l2", level2), ("leaf", lambda x: x)):
            m = TaxonomyClassifier()
            m.word.fit(texts)
            m.char.fit(texts)
            m.clf.fit(m._X(texts), [fn(x) for x in leaves])
            self.models[name] = m
        return self

    def predict(self, texts):
        preds = {k: m.clf.predict(m._X(texts)) for k, m in self.models.items()}
        return [{"l1": a, "l2": b, "leaf": c} for a, b, c in zip(preds["l1"], preds["l2"], preds["leaf"])]


def is_consistent(pred: dict) -> bool:
    leaf = pred["leaf"]
    return leaf in TAXONOMY and level1(leaf) == pred["l1"] and level2(leaf) == pred["l2"]
