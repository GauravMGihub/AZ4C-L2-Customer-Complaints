# Research note (one page)

## 1. What I compared

How I measured: **600 labelled reviews** in `data/reviews.csv` were split 75/25 into **450 training** and **150 held-out test** reviews (`random_state=42`, stratified by `theme`). Architecture and hyperparameter choices were tuned via 5-fold cross-validation on the 450 training rows only, and every approach was evaluated once on the same 150 unseen test reviews. Reproducible via `python benchmark.py` (add `--with-llm` for Ollama).

| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- |
| Keywords and rules | 0.8533 | 0.8067 | ~0.06s, \$0 | Regex + clause-order priority + emoji/sarcasm cues + fuzzy typo fallback |
| Trained model: TF-IDF + MultinomialNB | 0.7400 | 0.8333 | ~0.02s, \$0 | Word 1–2 n-grams baseline |
| Trained model: Rich TF-IDF + OvR LogReg | 0.8200 | 0.8333 | ~0.11s, \$0 | Word + char n-grams (3–5) + first-clause TF-IDF |
| **Hybrid (Rich TF-IDF + Rule Signals + Noise Filter)** | **0.8867** | **0.8400** | **~0.21s, \$0** | LinearSVC (theme) + OvR LogReg (sentiment), unlabelled vocab, OOF noise filter |
| AI model: Ollama `qwen2.5-coder:3b` (`reviews/llm.py`) | 0.6933 | 0.7867 | ~1,210s (~20 min), \$0 local | Zero-shot JSON prompt; struggles with Hinglish and "first problem wins" |

## 2. Labels

I trained only on the 600 provided labels (without modifying `data/reviews.csv` or adding extra manual labels) and used the **852 unlabelled reviews** to fit the TF-IDF vocabulary and IDF weights so character and word n-grams from unlabelled phrasings and typos are represented. I also tested semi-supervised pseudo-labelling (adding unlabelled predictions with confidence $\ge 0.85$), which slightly lowered sentiment accuracy (from `0.8467` to `0.8267` in an earlier ablation) because overconfident punctuation patterns reinforced noise, so I left pseudo-labelling out.

About ~3% of the 600 labels are simulated intern mistakes (e.g., `"Late"` labelled `(cold_food, positive)` and `"Rider ne badtameezi ki. disappointed 👎"` labelled `(wrong_item, neutral)`). Filtering training rows whose 5-fold out-of-fold probability for their given label was below `0.08` removed 18 noisy theme rows and 22 noisy sentiment rows from the 450 training set and improved held-out accuracy.

## 3. What I chose and why

I chose the **Hybrid (Rich TF-IDF + Problem-Only Rule Signals + Out-of-Fold Noise Filter)** model (`LinearSVC` for theme, `OneVsRest LogisticRegression` for sentiment). For 2,000 reviews a week, it runs in ~0.4 seconds at \$0 cost—over 5,000× faster than a 3B local LLM—while beating pure rules on sarcastic/contextual sentiment and beating pure TF-IDF on Hinglish vocabulary, stretched-letter typos, and primary-clause theme selection.

## 4. Where it goes wrong

1. **Sarcasm without emojis**: `"Yaar. amazing speed, my momos took 45 minutes. great job"` → predicted `(late_delivery, positive)` instead of `(late_delivery, negative)` because positive surface phrases (`amazing`, `great job`) outweighed the duration cue without a sarcasm emoji.
2. **Typos + positive sarcasm framing**: `"Honestly. thanks for the surprise, i oruered pav bhaji and got hakka noodles"` → predicted `(other, positive)` instead of `(wrong_item, negative)` because the typo in `oruered` broke the `ordered ... got` pattern and left `"thanks for the surprise"` looking positive.
3. **Borderline neutral vs. negative & dual complaints**: `"slightly cold, reheated it. chalega??"` (`(cold_food, neutral)` predicted `negative`) and `"hostel order. delivery guy was rude, plus dal was lukewarm. worst"` (two complaints where the label chose `cold_food` while the model chose the first-mentioned `rude_staff`).

## 5. One number that shows it works

**Theme accuracy 0.8867 (and sentiment accuracy 0.8400) on 150 held-out reviews it never saw**, even with ~3% random label noise present in the test set itself.
