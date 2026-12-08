"""Reproducible benchmark comparing Rules, Trained ML models, Hybrid, and Local LLM on data/reviews.csv.

Usage:
    python benchmark.py
    python benchmark.py --with-llm
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from reviews.features import (
    SENTIMENTS,
    THEMES,
    TOKEN_PATTERN,
    build_feature_union,
    clean_text,
    train_hybrid_models,
)
from reviews.llm import ask
from reviews.rules import classify_rules

DATA_PATH = Path(__file__).resolve().parent / "data" / "reviews.csv"


def load_split(path: Path = DATA_PATH):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    labelled = [r for r in rows if r["theme"] and r["sentiment"]]
    unlabelled = [r for r in rows if not r["theme"] or not r["sentiment"]]

    train_rows, test_rows = train_test_split(
        labelled,
        test_size=150,
        random_state=42,
        stratify=[r["theme"] for r in labelled],
    )
    return train_rows, test_rows, unlabelled


def eval_predictions(y_theme, y_sent, pred_themes, pred_sents):
    return accuracy_score(y_theme, pred_themes), accuracy_score(y_sent, pred_sents)


def time_per_1000(fn, texts, repeats=3) -> float:
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(texts)
        best = min(best, time.perf_counter() - t0)
    return best * (1000.0 / len(texts))


def benchmark_models(train_rows, test_rows, unlabelled_rows):
    X_train_raw = [r["text"] for r in train_rows]
    X_train = [clean_text(t) for t in X_train_raw]
    y_train_t = [r["theme"] for r in train_rows]
    y_train_s = [r["sentiment"] for r in train_rows]

    X_test_raw = [r["text"] for r in test_rows]
    X_test = [clean_text(t) for t in X_test_raw]
    y_test_t = [r["theme"] for r in test_rows]
    y_test_s = [r["sentiment"] for r in test_rows]

    unlabelled_texts = [r["text"] for r in unlabelled_rows]
    results = []

    # 1. MultinomialNB baseline (word 1-2 n-grams)
    word_vec = lambda: TfidfVectorizer(ngram_range=(1, 2), token_pattern=TOKEN_PATTERN, min_df=2, sublinear_tf=True)
    nb_t = Pipeline([("vec", word_vec()), ("clf", MultinomialNB(alpha=0.5))]).fit(X_train, y_train_t)
    nb_s = Pipeline([("vec", word_vec()), ("clf", MultinomialNB(alpha=0.5))]).fit(X_train, y_train_s)
    t_acc, s_acc = eval_predictions(y_test_t, y_test_s, nb_t.predict(X_test), nb_s.predict(X_test))
    sec_1k = time_per_1000(lambda x: (nb_t.predict(x), nb_s.predict(x)), X_test)
    results.append(("TF-IDF + MultinomialNB", t_acc, s_acc, sec_1k, "Word 1-2 n-grams only"))

    # 2. Pure Rich TF-IDF + OvR LogisticRegression (no rule features)
    lr_t = Pipeline([
        ("vec", build_feature_union(include_rules=False)),
        ("clf", OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear", max_iter=500))),
    ]).fit(X_train, y_train_t)
    lr_s = Pipeline([
        ("vec", build_feature_union(include_rules=False)),
        ("clf", OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear", max_iter=500))),
    ]).fit(X_train, y_train_s)
    t_acc, s_acc = eval_predictions(y_test_t, y_test_s, lr_t.predict(X_test), lr_s.predict(X_test))
    sec_1k = time_per_1000(lambda x: (lr_t.predict(x), lr_s.predict(x)), X_test)
    results.append(("Rich TF-IDF + OvR LogReg", t_acc, s_acc, sec_1k, "Word+Char+FirstClause"))

    # 3. Pure Rich TF-IDF + LinearSVC (no rule features)
    svc_t = Pipeline([
        ("vec", build_feature_union(include_rules=False)),
        ("clf", LinearSVC(C=0.5, max_iter=2000)),
    ]).fit(X_train, y_train_t)
    svc_s = Pipeline([
        ("vec", build_feature_union(include_rules=False)),
        ("clf", LinearSVC(C=0.5, max_iter=2000)),
    ]).fit(X_train, y_train_s)
    t_acc, s_acc = eval_predictions(y_test_t, y_test_s, svc_t.predict(X_test), svc_s.predict(X_test))
    sec_1k = time_per_1000(lambda x: (svc_t.predict(x), svc_s.predict(x)), X_test)
    results.append(("Rich TF-IDF + LinearSVC", t_acc, s_acc, sec_1k, "Word+Char+FirstClause"))

    # 4. Chosen Hybrid: Rich TF-IDF + Rule Signals + Unlabelled Vocab + OOF Noise Filter
    vec, hyb_t, hyb_s, stats = train_hybrid_models(train_rows, unlabelled_texts)
    X_test_vec = vec.transform(X_test)
    pred_t = hyb_t.predict(X_test_vec)
    pred_s = hyb_s.predict(X_test_vec)
    t_acc, s_acc = eval_predictions(y_test_t, y_test_s, pred_t, pred_s)
    sec_1k = time_per_1000(lambda x: (hyb_t.predict(vec.transform(x)), hyb_s.predict(vec.transform(x))), X_test)
    results.append((
        "Hybrid (TF-IDF+Rules+NoiseFilter)",
        t_acc, s_acc, sec_1k,
        f"unlabelled vocab; dropped {stats['dropped_theme']}t/{stats['dropped_sentiment']}s noisy train rows",
    ))

    print("\n--- Misclassifications on 150 held-out reviews (Hybrid) ---")
    for row, pt, ps in zip(test_rows, pred_t, pred_s):
        if pt != row["theme"] or ps != row["sentiment"]:
            print(f"TEXT: {row['text']!r}")
            print(f"  TRUE: ({row['theme']}, {row['sentiment']})  PRED: ({pt}, {ps})")

    return results


def benchmark_llm(test_rows, model_name: str = "qwen2.5-coder:3b"):
    os.environ["LLM_MODEL"] = model_name
    system = (
        "Classify food delivery reviews. Reply ONLY with JSON: "
        '{"theme": "<one of: late_delivery, cold_food, wrong_item, rude_staff, price, app_issue, other>", '
        '"sentiment": "<one of: positive, negative, neutral>"}. '
        "Sarcasm counts as negative. If two problems appear, pick the main/first one. Praise or taste complaints are other."
    )
    pred_t, pred_s = [], []
    parse_failures = 0
    t0 = time.perf_counter()
    for row in test_rows:
        reply = ask(f"Review: {row['text']}", system=system, temperature=0.0, timeout=30)
        theme, sentiment = "other", "negative"
        m = re.search(r"\{.*\}", reply, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if obj.get("theme") in THEMES:
                    theme = obj["theme"]
                else:
                    parse_failures += 1
                if obj.get("sentiment") in SENTIMENTS:
                    sentiment = obj["sentiment"]
                else:
                    parse_failures += 1
            except json.JSONDecodeError:
                parse_failures += 1
        else:
            parse_failures += 1
        pred_t.append(theme)
        pred_s.append(sentiment)
    elapsed = time.perf_counter() - t0
    t_acc = accuracy_score([r["theme"] for r in test_rows], pred_t)
    s_acc = accuracy_score([r["sentiment"] for r in test_rows], pred_s)
    sec_per_1k = elapsed * (1000.0 / len(test_rows))
    return (f"LLM ({model_name})", t_acc, s_acc, sec_per_1k, f"parse_failures={parse_failures}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-llm", action="store_true", help="Also benchmark local Ollama LLM on the 150 test rows")
    ap.add_argument("--llm-model", default="qwen2.5-coder:3b")
    args = ap.parse_args()

    train_rows, test_rows, unlabelled_rows = load_split()
    print(f"Split: {len(train_rows)} train, {len(test_rows)} held-out test, {len(unlabelled_rows)} unlabelled")
    print("Test theme counts:", Counter(r["theme"] for r in test_rows))

    X_test_raw = [r["text"] for r in test_rows]
    y_test_t = [r["theme"] for r in test_rows]
    y_test_s = [r["sentiment"] for r in test_rows]

    rules_pred = classify_rules(X_test_raw)
    r_t_acc, r_s_acc = eval_predictions(
        y_test_t, y_test_s,
        [p["theme"] for p in rules_pred],
        [p["sentiment"] for p in rules_pred],
    )
    r_sec_1k = time_per_1000(classify_rules, X_test_raw)

    rows = [("Keywords & Rules", r_t_acc, r_s_acc, r_sec_1k, "Regex + clause order + sarcasm rules")]
    rows.extend(benchmark_models(train_rows, test_rows, unlabelled_rows))

    if args.with_llm:
        rows.append(benchmark_llm(test_rows, args.llm_model))

    print("\n=== Benchmark Results (150 held-out reviews) ===")
    print(f"{'Approach':<35} | {'Theme Acc':>9} | {'Sent Acc':>8} | {'Sec / 1k':>9} | Notes")
    print("-" * 105)
    for name, ta, sa, sec, note in rows:
        print(f"{name:<35} | {ta:>9.4f} | {sa:>8.4f} | {sec:>9.4f} | {note}")


if __name__ == "__main__":
    main()
