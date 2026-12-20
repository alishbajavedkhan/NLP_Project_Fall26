"""Data preparation for both tasks.

Produces fixed, disjoint train/val/test splits (70/10/20, seed 42) in data/processed/
and a stats.json summary. Every later script (baselines, few-shot, fine-tuning) reads
these same files, so all methods are compared on identical test sets.

Sentiment (multi-class): SAU-18 Urdu review corpus (5 domains, 3 annotators).
    Gold label = majority vote of the three annotators; items with no majority are dropped.
Emotion (multi-label): EmoThreat/FIRE-2022 Task A Urdu emotion corpus (labelled part).
    Six emotion labels; 'neutral' rows become the empty label set; rows with no
    annotation at all are dropped; only tweet-length texts (<=280 chars) are kept
    (see load_emotion for why).

Usage:  python src/data.py
"""
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
SEED = 42

SENT_LABELS = ["positive", "negative", "neutral"]
EMOTIONS = ["anger", "disgust", "fear", "sadness", "surprise", "happiness"]
MAX_CHARS_EMO = 280
_MAP = {"pos": "positive", "neg": "negative", "neu": "neutral"}


def clean(text: str) -> str:
    """Light normalisation only: unicode NFKC, drop zero-width chars, squash spaces."""
    t = unicodedata.normalize("NFKC", str(text))
    t = re.sub(r"[​-‏‪-‮﻿]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def load_sentiment() -> pd.DataFrame:
    xl = pd.ExcelFile(RAW / "sau18_urdu_annotated.xlsx")
    rows = []
    for sheet in xl.sheet_names:
        d = xl.parse(sheet)
        text_col = d.columns[3]            # text is always the 4th column
        ann_cols = d.columns[5:8]          # three annotator columns
        for _, r in d.iterrows():
            text = r[text_col]
            if pd.isna(text) or not str(text).strip():
                continue
            votes = [_MAP.get(str(r[c]).strip().lower()) for c in ann_cols]
            votes = [v for v in votes if v]
            if not votes:
                continue
            lab, n = Counter(votes).most_common(1)[0]
            if n < 2:                      # no majority -> ambiguous, drop
                continue
            rows.append({"text": clean(text), "label": lab, "domain": sheet,
                         "agreement": n / 3})
    df = pd.DataFrame(rows)
    df = df[df.text.str.len() > 1].drop_duplicates("text").reset_index(drop=True)
    return df


def load_emotion() -> pd.DataFrame:
    d = pd.read_csv(RAW / "emothreat_taskA_train.csv")
    d = d[d[EMOTIONS + ["neutral"]].sum(axis=1) > 0]       # drop unannotated rows
    d = d.rename(columns={"Sentences": "text"})
    d["text"] = d.text.map(clean)
    d = d[d.text.str.len() > 1].drop_duplicates("text")
    # The FIRE-2022 release appends long 'neutral' passages (median ~980 chars) to the
    # original tweets (all <=139 chars). Length alone then separates 'no emotion' from
    # the rest, which is a shortcut. We keep tweet-length texts only, matching the
    # original six-emotion tweet corpus of Ashraf et al. (2022).
    d = d[d.text.str.len() <= MAX_CHARS_EMO].reset_index(drop=True)
    return d[["text"] + EMOTIONS]


def split(df: pd.DataFrame, strat: pd.Series):
    tr, te = train_test_split(df, test_size=0.20, random_state=SEED, stratify=strat)
    tr, va = train_test_split(tr, test_size=0.125, random_state=SEED,
                              stratify=strat.loc[tr.index])        # 0.125*0.8 = 0.10
    return tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)


def fixed_test_subset(test: pd.DataFrame, n: int = 500) -> pd.DataFrame:
    """The fixed test subset shared by ALL methods for direct comparison with the LLMs."""
    return test.sample(n, random_state=0) if n < len(test) else test


def emo_strat_key(df: pd.DataFrame) -> pd.Series:
    """Stratify multi-label data on its label combination; rare combos pooled."""
    key = df[EMOTIONS].astype(str).agg("".join, axis=1)
    counts = key.value_counts()
    return key.where(key.map(counts) >= 10, "rare")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}

    s = load_sentiment()
    s_tr, s_va, s_te = split(s, s.label)
    for name, part in [("train", s_tr), ("val", s_va), ("test", s_te)]:
        part.to_csv(OUT / f"sent_{name}.csv", index=False)
    stats["sentiment"] = {
        "n_total": len(s),
        "split_sizes": {"train": len(s_tr), "val": len(s_va), "test": len(s_te)},
        "class_counts": s.label.value_counts().to_dict(),
        "domain_counts": s.domain.value_counts().to_dict(),
        "unanimous_share": round(float((s.agreement == 1).mean()), 3),
        "median_chars": int(s.text.str.len().median()),
    }

    e = load_emotion()
    e_tr, e_va, e_te = split(e, emo_strat_key(e))
    for name, part in [("train", e_tr), ("val", e_va), ("test", e_te)]:
        part.to_csv(OUT / f"emo_{name}.csv", index=False)
    n_lab = e[EMOTIONS].sum(axis=1)
    stats["emotion"] = {
        "n_total": len(e),
        "split_sizes": {"train": len(e_tr), "val": len(e_va), "test": len(e_te)},
        "label_counts": {k: int(v) for k, v in e[EMOTIONS].sum().items()},
        "labels_per_text": {int(k): int(v) for k, v in n_lab.value_counts().sort_index().items()},
        "mean_labels_per_text": round(float(n_lab.mean()), 3),
        "median_chars": int(e.text.str.len().median()),
    }

    # leakage check: no text may appear in more than one split
    for task, parts in [("sent", (s_tr, s_va, s_te)), ("emo", (e_tr, e_va, e_te))]:
        a, b, c = (set(p.text) for p in parts)
        assert not (a & b or a & c or b & c), f"split overlap in {task}"

    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
