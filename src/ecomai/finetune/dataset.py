"""Datasets for fine-tuning, built from the customer reviews.

* classification : review text -> {negative, neutral, positive} (classes without enough distinct
                   texts are left out - see classification_splits)
* instruction    : review text -> JSON insight (for causal-LM SFT). Labels come from
                   weak rules by default, or from Gemini as a *teacher* (distillation),
                   cached to JSONL so the free API is called only once per review.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ecomai.core.config import get_settings
from ecomai.data.loader import get_repository

LABELS = ["negative", "neutral", "positive"]
ISSUE_RULES = {
    "late_delivery": r"late|delay|atras|took longer|deadline",
    "not_received": r"not received|never arrived|still have not|n[aã]o recebi",
    "damaged": r"damag|crushed|broke|quebrad",
    "wrong_item": r"wrong|different product|errad",
    "poor_quality": r"poor quality|quality|qualidade ruim",
    "price_freight": r"freight|expensive|frete|caro",
}


def review_text(df: pd.DataFrame) -> pd.Series:
    title = df.review_comment_title.fillna("").astype(str)
    msg = df.review_comment_message.fillna("").astype(str)
    return (title + ". " + msg).str.strip(". ").str.strip()


MIN_UNIQUE_PER_CLASS = 30


def classification_splits(max_rows: int | None = 20000, seed: int = 42, dedupe: bool = True,
                          min_per_class: int = MIN_UNIQUE_PER_CLASS):
    """Train / val / test splits plus a report of what was used.

    Returns (train, val, test, info). ``label`` is re-numbered 0..k-1 over ``info["labels"]``.
    * dedupe: one row per distinct text (label = its most common score class), so the same
      sentence can never be in both train and test - templated data would otherwise give a
      fake ~100 % accuracy.
    * a class with fewer than ``min_per_class`` distinct texts cannot be learned or evaluated
      honestly, so it is left out and listed in ``info["dropped"]`` with the reason.
    """
    rev = get_repository().load("order_reviews").dropna(subset=["review_comment_message"])
    df = pd.DataFrame({"text": review_text(rev),
                       "label": pd.cut(rev.review_score, [0, 2, 3, 5], labels=[0, 1, 2]).astype(int)})
    rows_with_text = len(df)
    if dedupe:
        df = df.groupby("text", as_index=False).label.agg(lambda x: x.mode().iat[0])
    counts = df.label.value_counts()
    need = min_per_class if dedupe else 2
    kept = [i for i in range(len(LABELS)) if counts.get(i, 0) >= need]
    dropped = {LABELS[i]: f"only {int(counts.get(i, 0))} distinct text(s) (need {need})"
               for i in range(len(LABELS)) if i not in kept}
    if len(kept) < 2:
        raise ValueError(f"Not enough distinct review texts to fine-tune a classifier: {dropped}")
    df = df[df.label.isin(kept)].copy()
    df["label"] = df.label.map({old: new for new, old in enumerate(kept)})
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=seed)
    train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=seed)
    train, val = train_test_split(train, test_size=0.1, stratify=train.label, random_state=seed)
    info = {"labels": [LABELS[i] for i in kept], "dropped": dropped, "rows_with_text": rows_with_text,
            "distinct_texts": {LABELS[i]: int(counts.get(i, 0)) for i in range(len(LABELS))},
            "deduplicated": dedupe}
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True), info


def weak_label(text: str, score: int) -> dict:
    issues = [k for k, rx in ISSUE_RULES.items() if re.search(rx, text, re.I)] or ["none"]
    sentiment = LABELS[0 if score <= 2 else 1 if score == 3 else 2]
    reply = {"negative": "We're sorry about this experience. We'll review your order and contact you "
                         "with a solution according to our policy.",
             "neutral": "Thanks for the feedback! We'll share it with the seller to improve.",
             "positive": "Thank you for your review - we're glad you liked it!"}[sentiment]
    return {"sentiment": sentiment, "issues": issues[:2], "reply": reply}


def instruction_dataset(max_rows: int = 2000, teacher: str = "rules") -> list[dict]:
    """[{prompt, response}] pairs. teacher='gemini' distils the LLM into the small model."""
    rev = get_repository().load("order_reviews").dropna(subset=["review_comment_message"])
    rev = rev.assign(text=review_text(rev)).drop_duplicates("text").head(max_rows)
    cache_path: Path = get_settings().artifacts_dir / "teacher_labels.jsonl"
    cache = {}
    if cache_path.exists():
        cache = {r["text"]: r["label"] for r in map(json.loads, cache_path.read_text("utf-8").splitlines())}
    rows = []
    with cache_path.open("a", encoding="utf-8") as fh:
        for text, score in zip(rev.text, rev.review_score):
            if teacher == "gemini":
                if text not in cache:
                    from ecomai.llm.client import get_gemini
                    from ecomai.llm.prompts import ReviewInsight, structured

                    ins = get_gemini().structured(structured(text), ReviewInsight, temperature=0)
                    cache[text] = {"sentiment": ins.sentiment, "issues": ins.issues, "reply": ins.suggested_reply}
                    fh.write(json.dumps({"text": text, "label": cache[text]}) + "\n")
                label = cache[text]
            else:
                label = weak_label(text, int(score))
            rows.append({"prompt": format_prompt(text), "response": json.dumps(label, ensure_ascii=False)})
    return rows


def format_prompt(text: str) -> str:
    return f"### Instruction: Analyse the customer review and answer in JSON.\n### Review: {text}\n### Response: "
