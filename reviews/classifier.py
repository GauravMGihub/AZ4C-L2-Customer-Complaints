"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say. `load_reviews` is done for you.
Use any approach you like (rules, a trained model, an AI model through llm.py, or a mix): RESEARCH.md says why.
You may add files, modules and packages (list them in requirements.txt), but keep these two functions importable
as `from reviews import classify, weekly_report`.
"""
from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from .features import clean_text, train_hybrid_models
from .rules import classify_rules

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

_MODEL_CACHE: tuple | None = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _get_models():
    """Lazily train and cache the hybrid TF-IDF + rule-signal classifiers from reviews.csv."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None:
        return _MODEL_CACHE
    if not DATA.exists():
        return None
    rows = load_reviews(DATA)
    labelled = [r for r in rows if r["theme"] and r["sentiment"]]
    unlabelled = [r["text"] for r in rows if not r["theme"] or not r["sentiment"]]
    vectorizer, theme_clf, sentiment_clf, _ = train_hybrid_models(labelled, unlabelled)
    _MODEL_CACHE = (vectorizer, theme_clf, sentiment_clf)
    return _MODEL_CACHE


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []
    models = _get_models()
    if models is None:
        return classify_rules(texts)

    vectorizer, theme_clf, sentiment_clf = models
    X = vectorizer.transform([clean_text(t) for t in texts])
    pred_themes = theme_clf.predict(X)
    pred_sents = sentiment_clf.predict(X)
    return [{"theme": str(t), "sentiment": str(s)} for t, s in zip(pred_themes, pred_sents)]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    start = date.fromisoformat(week_start)
    end = start + timedelta(days=6)

    in_week: list[tuple[int, dict]] = []
    for idx, rev in enumerate(reviews):
        rev_date = date.fromisoformat(rev["date"])
        if start <= rev_date <= end:
            in_week.append((idx, rev))

    if not in_week:
        return []

    to_classify_pos: list[int] = []
    to_classify_texts: list[str] = []
    labels: list[tuple[str, str] | None] = [None] * len(in_week)

    for pos, (_, rev) in enumerate(in_week):
        theme = str(rev.get("theme") or "").strip()
        sentiment = str(rev.get("sentiment") or "").strip()
        if theme and sentiment:
            labels[pos] = (theme, sentiment)
        else:
            to_classify_pos.append(pos)
            to_classify_texts.append(rev["text"])

    if to_classify_texts:
        predicted = classify(to_classify_texts)
        for pos, pred in zip(to_classify_pos, predicted):
            labels[pos] = (pred["theme"], pred["sentiment"])

    counts: dict[str, int] = defaultdict(int)
    earliest: dict[str, tuple[str, int, str]] = {}

    for pos, (orig_idx, rev) in enumerate(in_week):
        theme, sentiment = labels[pos]  # type: ignore[misc]
        if sentiment != "negative" or theme == "other":
            continue
        counts[theme] += 1
        candidate = (rev["date"], orig_idx, rev["text"])
        if theme not in earliest or candidate[:2] < earliest[theme][:2]:
            earliest[theme] = candidate

    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:3]
    return [
        {"theme": theme, "count": count, "example": earliest[theme][2]}
        for theme, count in ranked
    ]
