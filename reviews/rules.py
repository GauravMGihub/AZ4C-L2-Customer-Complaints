"""Rule-based baseline classifier for TiffinRocket reviews."""
from __future__ import annotations

import difflib
import re

# Ordered problem themes; "other" is the fallback when no specific problem matches.
PROBLEM_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "late_delivery": [
        re.compile(r"\b(late|delay(?:ed)?|slow(?:er)?|forever|waiting|waited|stuck|roaming)\b"),
        re.compile(r"\b(kitna\s+late|bahut\s+time|abhi\s+tak\s+nahi|reach(?:ed)?\s+after)\b"),
        re.compile(r"\b\d+\s*(?:mins?|minutes?|hrs?|hours?)\b"),
        re.compile(r"\b(?:estimated|actual)\s+\d+"),
    ],
    "cold_food": [
        re.compile(r"\b(cold|thanda|lukewarm|microwave|reheat(?:ed)?|soggy|freezing|fridge|chilled)\b"),
        re.compile(r"\b(not\s+even\s+warm|warm-ish|gone\s+hard)\b"),
    ],
    "wrong_item": [
        re.compile(r"\b(wrong|missing|galat|mixup|instead|someone\s+else)\b"),
        re.compile(r"\b(not\s+in\s+(?:the\s+)?bag|bag\s+mein\s+nahi|kahan\s+hai|never\s+ordered|no\s+(?:cheese|spoon|onion))\b"),
        re.compile(r"\bordered\s+\d*\s*\w+.*?\bgot\b"),
    ],
    "rude_staff": [
        re.compile(r"\b(rude|shout(?:ed)?|yell(?:ed)?|argued|hung\s+up|badtameez\w*|attitude|impatient)\b"),
        re.compile(r"\b(bad\s+language|bad\s+behaviour|threw\s+the|not\s+very\s+friendly|manners)\b"),
    ],
    "price": [
        re.compile(r"\b(expensive|costly|overpriced|pricey?|prices?|mehenga|paisa|surge|hidden\s+charges?)\b"),
        re.compile(r"\b(delivery\s+(?:charge|fee)|packing\s+charge|taxes\s+and\s+fees|value\s+for\s+money|cheap|combo\s+offer|deal)\b"),
        re.compile(r"\brs\.?\s*\d+\b"),
    ],
    "app_issue": [
        re.compile(r"\b(app|crash(?:ed|es)?|hang|froze|error\s*500|otp|login|logging\s+me\s+out|update)\b"),
        re.compile(r"\b(payment|deducted|refund|coupon|promo|checkout|map\s+is\s+stuck|nothing\s+loads)\b"),
    ],
}

POSITIVE_RE = re.compile(
    r"\b(love(?:d)?|amazing|best|superb?|great|mast|badhiya|yummy|tasty|fresh|perfect|polite|easy|"
    r"recommended|worth\s+it|good\s+value|good\s+deal|maza\s+aa\s+gaya|thank(?:s|\s+you)|keep\s+it\s+up|10/10)\b"
)
NEGATIVE_RE = re.compile(
    r"\b(worst|pathetic|bekaar|bakwas|disappointed|uninstalling|never\s+ordering|not\s+worth|"
    r"ridiculous|bad|stale|undercooked|leaked|hair\s+in|too\s+spicy|too\s+much\s+oil|1\s+star|"
    r"hate|terrible|horrible|broken|failed|missing|wrong|rude|shouted|yelled|cold|thanda|late|delayed)\b"
)
NEUTRAL_RE = re.compile(
    r"\b(ok|okay|fine|average|theek|chalega|decent|normal|nothing\s+special|not\s+bad|"
    r"not\s+a\s+big\s+(?:deal|thing)|no\s+(?:issue|problem)|could\s+be\s+better|slightly|a\s+bit|a\s+little|bit\s+of)\b"
)
SARCASM_SURFACE_RE = re.compile(r"\b(great|love(?:d)?|thanks|amazing|super|nice|wow|lovely|polite|cheap|good\s+job)\b")

POS_EMOJI = set("😋❤️👍🔥😍🙏")
NEG_EMOJI = set("😡😤👎🤬😞")
SARCASM_EMOJI = set("🙄👏🙃😂🤡🥶")
NEU_EMOJI = set("😐🤷")


# Unambiguous >=5-char keywords used only as a fuzzy fallback when exact patterns find nothing.
_FUZZY_THEME_WORDS: dict[str, str] = {
    word: theme
    for theme, words in {
        "late_delivery": ("delayed", "forever", "waiting", "waited"),
        "cold_food": ("thanda", "lukewarm", "microwave", "freezing", "chilled"),
        "wrong_item": ("missing", "instead", "mixup"),
        "rude_staff": ("shouted", "yelled", "argued", "badtameezi", "impatient"),
        "price": ("expensive", "costly", "overpriced", "mehenga"),
        "app_issue": ("crashed", "payment", "deducted", "coupon", "checkout"),
    }.items()
    for word in words
}


def _classify_theme(lower_text: str) -> str:
    """Pick the main complaint theme, preferring earlier and more frequent matches."""
    scores: dict[str, tuple[int, int]] = {}
    for theme, patterns in PROBLEM_PATTERNS.items():
        hits = 0
        earliest = len(lower_text) + 1
        for pat in patterns:
            for m in pat.finditer(lower_text):
                hits += 1
                earliest = min(earliest, m.start())
        if hits > 0:
            scores[theme] = (hits, earliest)

    if not scores:
        for m in re.finditer(r"[a-z]{5,}", lower_text):
            match = difflib.get_close_matches(m.group(0), _FUZZY_THEME_WORDS.keys(), n=1, cutoff=0.82)
            if match:
                return _FUZZY_THEME_WORDS[match[0]]
        return "other"

    # Praise-only mentions like "great app, easy to use" or "rider was very polite" are "other"
    if (
        len(scores) == 1
        and POSITIVE_RE.search(lower_text)
        and not NEGATIVE_RE.search(lower_text)
        and not any(ch in lower_text for ch in NEG_EMOJI | SARCASM_EMOJI)
    ):
        only_theme = next(iter(scores))
        if only_theme in ("app_issue", "rude_staff", "late_delivery"):
            # "always on time" / "super fast delivery" / "great app" / "rider was very polite"
            if re.search(r"\b(always\s+on\s+time|fast\s+delivery|great\s+app|very\s+polite)\b", lower_text):
                return "other"

    # Prefer the theme mentioned earliest in the main clause, breaking ties by hit count
    return min(scores.items(), key=lambda item: (item[1][1], -item[1][0], item[0]))[0]


def _classify_sentiment(lower_text: str, raw_text: str, theme: str) -> str:
    """Classify sentiment, catching sarcasm and mild neutral qualifiers."""
    has_pos_emoji = any(ch in raw_text for ch in POS_EMOJI)
    has_neg_emoji = any(ch in raw_text for ch in NEG_EMOJI)
    has_sarcasm_emoji = any(ch in raw_text for ch in SARCASM_EMOJI)
    has_neu_emoji = any(ch in raw_text for ch in NEU_EMOJI)

    pos_hits = len(POSITIVE_RE.findall(lower_text)) + (2 if has_pos_emoji else 0)
    neg_hits = len(NEGATIVE_RE.findall(lower_text)) + (2 if has_neg_emoji else 0)
    neu_hits = len(NEUTRAL_RE.findall(lower_text)) + (2 if has_neu_emoji else 0)

    # Sarcasm: positive surface language or sarcasm emoji alongside a real problem or negative cue
    if has_sarcasm_emoji or (theme != "other" and SARCASM_SURFACE_RE.search(lower_text) and neg_hits > 0):
        return "negative"

    # Neutral qualifiers on mild complaints ("a little late but ok", "bit cold but taste was fine")
    if neu_hits > 0 and not has_neg_emoji and not re.search(r"\b(worst|pathetic|bekaar|never\s+ordering|1\s+star|uninstalling)\b", lower_text):
        if theme == "other" and pos_hits > neu_hits and "but" not in lower_text:
            return "positive"
        if theme != "other" and pos_hits == 0 and neg_hits <= 2:
            return "neutral"
        if theme == "other" and neg_hits == 0:
            return "neutral"

    # "tasty but food was cold" -> problem after "but" makes it negative
    if "but" in lower_text and theme != "other" and neg_hits > 0:
        return "negative"

    if theme != "other" and pos_hits > 0 and neg_hits == 0 and not has_sarcasm_emoji:
        return "positive"

    if neg_hits > pos_hits:
        return "negative"
    if pos_hits > neg_hits:
        return "positive"
    if theme != "other":
        return "negative"
    return "neutral"


def classify_rules(texts: list[str]) -> list[dict[str, str]]:
    """Classify a list of review texts using deterministic keyword and regex rules."""
    results: list[dict[str, str]] = []
    for raw in texts:
        lower = raw.lower()
        theme = _classify_theme(lower)
        sentiment = _classify_sentiment(lower, raw, theme)
        results.append({"theme": theme, "sentiment": sentiment})
    return results
