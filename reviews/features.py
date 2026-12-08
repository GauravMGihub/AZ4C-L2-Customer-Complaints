"""Shared text normalization, feature extraction, and model training helpers."""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .rules import classify_rules

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
PROBLEMS = THEMES[:-1]
SENTIMENTS = ("positive", "negative", "neutral")

TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"
_PUNCT_NOISE_RE = re.compile(r"[!?\.]{2,}")
_STRETCHED_CHAR_RE = re.compile(r"([a-zA-Z])\1{2,}")


def clean_text(text: str) -> str:
    """Normalize repeated punctuation and stretched letters (e.g. 'sooo' -> 'so') while keeping emojis."""
    text = _PUNCT_NOISE_RE.sub(" ", text)
    text = _STRETCHED_CHAR_RE.sub(r"\1", text)
    return text.strip()


class FirstClauseExtractor(BaseEstimator, TransformerMixin):
    """Extract the opening clause of each review to emphasize the primary complaint."""

    _SPLIT_RE = re.compile(r"(?:\.\s+|\s+and\s+|\s*,\s*plus\s+|\s*\.?\s*also\s+)", re.IGNORECASE)

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        out: list[str] = []
        for text in X:
            parts = self._SPLIT_RE.split(text.strip(), maxsplit=1)
            out.append(parts[0] if parts else text)
        return out


class RuleSignalFeats(BaseEstimator, TransformerMixin):
    """Encode deterministic problem-theme and sentiment rule signals as indicator features."""

    _PROBLEM_INDEX = {t: i for i, t in enumerate(PROBLEMS)}
    _SENT_INDEX = {s: i for i, s in enumerate(SENTIMENTS)}

    def fit(self, X: Iterable[str], y=None):
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        preds = classify_rules(list(X))
        mat = np.zeros((len(preds), len(PROBLEMS) + len(SENTIMENTS)), dtype=float)
        offset = len(PROBLEMS)
        for idx, pred in enumerate(preds):
            if pred["theme"] in self._PROBLEM_INDEX:
                mat[idx, self._PROBLEM_INDEX[pred["theme"]]] = 1.0
            mat[idx, offset + self._SENT_INDEX[pred["sentiment"]]] = 1.0
        return mat


def build_feature_union(include_rules: bool = True) -> FeatureUnion:
    """Build the multi-view TF-IDF (+ optional rule signal) feature extractor."""
    transformers: list[tuple[str, BaseEstimator]] = [
        ("word", TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        (
            "first_clause",
            Pipeline([
                ("extract", FirstClauseExtractor()),
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, min_df=2, sublinear_tf=True)),
            ]),
        ),
    ]
    weights = {"word": 1.0, "char": 1.2, "first_clause": 0.7}
    if include_rules:
        transformers.append(("rules", RuleSignalFeats()))
        weights["rules"] = 0.55
    return FeatureUnion(transformers, transformer_weights=weights)


def _filter_noisy_indices(X_vec, labels: list[str], threshold: float = 0.08) -> list[int]:
    """Identify training indices whose labels strongly disagree with 5-fold out-of-fold predictions."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probe = OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear", max_iter=500))
    oof = cross_val_predict(probe, X_vec, labels, cv=cv, method="predict_proba")
    classes = sorted(set(labels))
    class_idx = {c: i for i, c in enumerate(classes)}
    return [i for i, lbl in enumerate(labels) if oof[i, class_idx[lbl]] >= threshold]


def train_hybrid_models(labelled_rows: list[dict], unlabelled_texts: list[str] | None = None):
    """Train theme (LinearSVC) and sentiment (OvR LogisticRegression) models with noise filtering."""
    raw_train = [r["text"] for r in labelled_rows]
    clean_train = [clean_text(t) for t in raw_train]
    y_theme = [r["theme"] for r in labelled_rows]
    y_sent = [r["sentiment"] for r in labelled_rows]

    vocab_corpus = list(clean_train)
    if unlabelled_texts:
        vocab_corpus.extend(clean_text(t) for t in unlabelled_texts)

    vectorizer = build_feature_union(include_rules=True).fit(vocab_corpus)
    X_train = vectorizer.transform(clean_train)

    clean_t_idx = _filter_noisy_indices(X_train, y_theme, threshold=0.08)
    clean_s_idx = _filter_noisy_indices(X_train, y_sent, threshold=0.08)

    theme_clf = LinearSVC(C=0.5, max_iter=2000).fit(
        X_train[clean_t_idx],
        [y_theme[i] for i in clean_t_idx],
    )
    sentiment_clf = OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear", max_iter=500)).fit(
        X_train[clean_s_idx],
        [y_sent[i] for i in clean_s_idx],
    )

    stats = {
        "dropped_theme": len(clean_train) - len(clean_t_idx),
        "dropped_sentiment": len(clean_train) - len(clean_s_idx),
    }
    return vectorizer, theme_clf, sentiment_clf, stats
