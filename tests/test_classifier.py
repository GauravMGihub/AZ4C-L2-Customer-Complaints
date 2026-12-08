"""Tests for tricky classification cases and weekly_report edge cases."""
from __future__ import annotations

from reviews import classify, weekly_report


def test_classify_sarcasm_counts_as_negative():
    texts = [
        "great, only 90 minutes late 👏",
        "thanks for the surprise, i ordered momos and got fries 🙄",
        "love how the app crashes every time i pay 🙃",
        "wow so cheap, only rs 450 for a burger",
    ]
    got = classify(texts)
    assert [g["theme"] for g in got] == ["late_delivery", "wrong_item", "app_issue", "price"]
    assert all(g["sentiment"] == "negative" for g in got)


def test_classify_hinglish_reviews():
    texts = [
        "khana bilkul thanda tha",
        "kitna late aaya yaar, 60 min",
        "galat order aaya",
        "rider ne badtameezi ki",
        "bahut mehenga hai",
        "app hang ho gaya",
    ]
    got = classify(texts)
    assert [g["theme"] for g in got] == [
        "cold_food",
        "late_delivery",
        "wrong_item",
        "rude_staff",
        "price",
        "app_issue",
    ]
    assert all(g["sentiment"] == "negative" for g in got)


def test_classify_typos_and_case_variations():
    texts = [
        "DELIVERY TOOK FOREVR",
        "biiiryani was ice colddd",
        "paymnt deductd but order not placed",
    ]
    got = classify(texts)
    assert [g["theme"] for g in got] == ["late_delivery", "cold_food", "app_issue"]
    assert all(g["sentiment"] == "negative" for g in got)


def test_classify_two_problems_prefers_first():
    got = classify([
        "food was cold and also came a bit late",
        "order came 60 minutes late and food was cold",
    ])
    assert got[0]["theme"] == "cold_food"
    assert got[1]["theme"] == "late_delivery"


def test_classify_praise_before_complaint_and_other_category():
    got = classify([
        "taste was great but biryani was ice cold",
        "loved the masala dosa 😋",
        "average taste, nothing special",
        "paneer tikka was too spicy for me",
    ])
    assert got[0] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[1] == {"theme": "other", "sentiment": "positive"}
    assert got[2]["theme"] == "other"
    assert got[3] == {"theme": "other", "sentiment": "negative"}


def test_weekly_report_ties_boundaries_and_earliest_example():
    reviews = [
        # Outside week (before and after)
        {"date": "2026-09-06", "text": "before week", "theme": "price", "sentiment": "negative"},
        {"date": "2026-09-14", "text": "after week", "theme": "price", "sentiment": "negative"},
        # Boundary days included: 2026-09-07 and 2026-09-13
        {"date": "2026-09-13", "text": "late day 6", "theme": "late_delivery", "sentiment": "negative"},
        {"date": "2026-09-07", "text": "late day 0", "theme": "late_delivery", "sentiment": "negative"},
        # Tie on count=2 between app_issue and cold_food -> alphabetical: app_issue before cold_food
        {"date": "2026-09-08", "text": "cold first in list", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-09-08", "text": "cold second in list", "theme": "cold_food", "sentiment": "negative"},
        {"date": "2026-09-09", "text": "app issue 1", "theme": "app_issue", "sentiment": "negative"},
        {"date": "2026-09-10", "text": "app issue 2", "theme": "app_issue", "sentiment": "negative"},
        # Partially labelled review (empty sentiment) must still be classified
        {"date": "2026-09-11", "text": "wrong order delivered", "theme": "wrong_item", "sentiment": ""},
    ]
    report = weekly_report(reviews, "2026-09-07")
    assert report == [
        {"theme": "app_issue", "count": 2, "example": "app issue 1"},
        {"theme": "cold_food", "count": 2, "example": "cold first in list"},
        {"theme": "late_delivery", "count": 2, "example": "late day 0"},
    ]


def test_weekly_report_empty_and_fewer_than_three():
    assert weekly_report([], "2026-09-07") == []
    only_positive = [
        {"date": "2026-09-07", "text": "loved the dosa", "theme": "other", "sentiment": "positive"},
        {"date": "2026-09-08", "text": "good deal", "theme": "price", "sentiment": "positive"},
    ]
    assert weekly_report(only_positive, "2026-09-07") == []
