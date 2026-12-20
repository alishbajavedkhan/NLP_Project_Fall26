"""Non-LLM baselines for both tasks (CPU only, runs in a few minutes).

1. Majority baseline (most frequent class / most frequent label set).
2. TF-IDF (word 1-2 grams + character 2-5 grams) with
   - Logistic Regression (sentiment: multinomial; emotion: one-vs-rest)
   - Linear SVM (sentiment only)
   Regularisation C and, for emotion, a per-label decision threshold are chosen on the
   validation split only. The test split is touched once per final model.
3. Learning curve: the tuned TF-IDF+LR model retrained on 100 / 500 / 1,000 / 5,000
   training examples, 5 random subsamples each, to preview the Part 2 data-size axis.
4. Simple error analysis: negation, domain, and number of gold emotions.

Usage:  python src/baselines.py      -> results/baselines.json (+ printed tables)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from data import EMOTIONS, SENT_LABELS, fixed_test_subset
from metrics import emotion_metrics, sentiment_metrics

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
RES = ROOT / "results"
SEED = 42
C_GRID = [0.25, 1.0, 4.0, 16.0]
SIZES = [100, 500, 1000, 2000, 5000]   # sizes >= the training set are skipped
REPEATS = 5
NEGATION = ["نہیں", "نہ", "مت", "بغیر"]   # common Urdu negators


class Featurizer:
    """Word + char TF-IDF, fitted on training text only."""

    def __init__(self):
        self.w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                                 sublinear_tf=True, max_features=100_000)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 sublinear_tf=True, max_features=200_000)

    def fit_transform(self, texts):
        return hstack([self.w.fit_transform(texts), self.c.fit_transform(texts)]).tocsr()

    def transform(self, texts):
        return hstack([self.w.transform(texts), self.c.transform(texts)]).tocsr()


def has_negation(t: str) -> bool:
    toks = t.split()
    return any(n in toks for n in NEGATION)


# ----------------------------------------------------------------- sentiment
def run_sentiment(out: dict):
    tr, va, te = (pd.read_csv(P / f"sent_{s}.csv") for s in ("train", "val", "test"))
    res = {}

    maj = tr.label.mode()[0]
    res["majority"] = sentiment_metrics(te.label, [maj] * len(te))

    fz = Featurizer()
    Xtr, Xva, Xte = fz.fit_transform(tr.text), fz.transform(va.text), fz.transform(te.text)

    sub_idx = fixed_test_subset(te).index.values      # same 500 items the LLMs see
    res["majority"]["test500"] = sentiment_metrics(te.label.values[sub_idx], [maj] * len(sub_idx))
    best = {}
    for name, make in [("tfidf_lr", lambda C: LogisticRegression(C=C, max_iter=3000)),
                       ("tfidf_svm", lambda C: LinearSVC(C=C / 8))]:
        scores = {}
        for C in C_GRID:
            m = make(C).fit(Xtr, tr.label)
            scores[C] = f1_score(va.label, m.predict(Xva), average="macro")
        C = max(scores, key=scores.get)
        t0 = time.time()
        m = make(C).fit(Xtr, tr.label)
        fit_s = time.time() - t0
        pred = m.predict(Xte)
        res[name] = {**sentiment_metrics(te.label, pred), "chosen_C": C,
                     "val_macro_f1": round(scores[C], 4), "fit_seconds": round(fit_s, 2),
                     "test500": sentiment_metrics(te.label.values[sub_idx], pred[sub_idx])}
        best[name] = (C, pred)

    # error analysis on the LR model
    C, pred = best["tfidf_lr"]
    te = te.assign(pred=pred, correct=pred == te.label, neg=te.text.map(has_negation))
    res["tfidf_lr"]["confusion_matrix"] = {
        "labels": SENT_LABELS,
        "matrix": confusion_matrix(te.label, pred, labels=SENT_LABELS).tolist()}
    res["tfidf_lr"]["per_class_f1"] = dict(zip(
        SENT_LABELS, np.round(f1_score(te.label, pred, labels=SENT_LABELS, average=None), 4).tolist()))
    res["tfidf_lr"]["acc_by_domain"] = te.groupby("domain").correct.mean().round(4).to_dict()
    res["tfidf_lr"]["negation"] = {
        "share_of_test": round(float(te.neg.mean()), 3),
        "acc_with_negation": round(float(te[te.neg].correct.mean()), 4),
        "acc_without_negation": round(float(te[~te.neg].correct.mean()), 4)}

    # learning curve
    curve = {}
    rng = np.random.default_rng(SEED)
    for n in [x for x in SIZES if x < len(tr)]:
        f1s, accs = [], []
        for _ in range(REPEATS):
            idx = rng.choice(len(tr), size=n, replace=False)
            sub = tr.iloc[idx]
            fz_n = Featurizer()
            m = LogisticRegression(C=C, max_iter=3000).fit(fz_n.fit_transform(sub.text), sub.label)
            p = m.predict(fz_n.transform(te.text))
            met = sentiment_metrics(te.label, p)
            f1s.append(met["macro_f1"]); accs.append(met["accuracy"])
        curve[n] = {"macro_f1_mean": round(float(np.mean(f1s)), 4),
                    "macro_f1_std": round(float(np.std(f1s)), 4),
                    "accuracy_mean": round(float(np.mean(accs)), 4)}
    curve[len(tr)] = {"macro_f1_mean": res["tfidf_lr"]["macro_f1"], "macro_f1_std": 0.0,
                      "accuracy_mean": res["tfidf_lr"]["accuracy"]}
    res["learning_curve_tfidf_lr"] = curve
    out["sentiment"] = res


# ------------------------------------------------------------------- emotion
def tune_thresholds(P_val, Y_val):
    grid = np.arange(0.1, 0.71, 0.05)
    th = []
    for j in range(Y_val.shape[1]):
        f = [f1_score(Y_val[:, j], P_val[:, j] >= t, zero_division=0) for t in grid]
        th.append(float(grid[int(np.argmax(f))]))
    return np.array(th)


def run_emotion(out: dict):
    tr, va, te = (pd.read_csv(P / f"emo_{s}.csv") for s in ("train", "val", "test"))
    Ytr, Yva, Yte = (d[EMOTIONS].values for d in (tr, va, te))
    res = {}

    # majority = most frequent label set (here: no emotion)
    combos = pd.Series(map(tuple, Ytr)).value_counts()
    maj = np.array(combos.index[0])
    sub_idx = fixed_test_subset(te).index.values
    res["majority_labelset"] = {**emotion_metrics(Yte, np.tile(maj, (len(te), 1))),
                                "test500": emotion_metrics(Yte[sub_idx], np.tile(maj, (len(sub_idx), 1))),
                                "labelset": [e for e, v in zip(EMOTIONS, maj) if v] or "none"}

    fz = Featurizer()
    Xtr, Xva, Xte = fz.fit_transform(tr.text), fz.transform(va.text), fz.transform(te.text)

    def model(C):
        return OneVsRestClassifier(LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))

    scores, ths = {}, {}
    for C in C_GRID:
        m = model(C).fit(Xtr, Ytr)
        pv = m.predict_proba(Xva)
        ths[C] = tune_thresholds(pv, Yva)
        scores[C] = f1_score(Yva, pv >= ths[C], average="macro", zero_division=0)
    C = max(scores, key=scores.get)
    t0 = time.time()
    m = model(C).fit(Xtr, Ytr)
    fit_s = time.time() - t0
    Pte = m.predict_proba(Xte) >= ths[C]
    res["tfidf_lr_ovr"] = {**emotion_metrics(Yte, Pte), "chosen_C": C,
                           "thresholds": dict(zip(EMOTIONS, np.round(ths[C], 2).tolist())),
                           "val_macro_f1": round(float(scores[C]), 4),
                           "fit_seconds": round(fit_s, 2),
                           "test500": emotion_metrics(Yte[sub_idx], Pte[sub_idx])}
    res["tfidf_lr_ovr"]["per_label_f1"] = dict(zip(
        EMOTIONS, np.round(f1_score(Yte, Pte, average=None, zero_division=0), 4).tolist()))

    # exact match by number of gold emotions (mixed-emotion difficulty)
    k = Yte.sum(axis=1)
    em = (Yte == Pte).all(axis=1)
    res["tfidf_lr_ovr"]["exact_match_by_n_gold"] = {
        str(int(n)): {"n": int((k == n).sum()), "exact_match": round(float(em[k == n].mean()), 4)}
        for n in sorted(set(k)) if (k == n).sum() >= 10}

    # learning curve (thresholds fixed at 0.5 for comparability across sizes)
    curve = {}
    rng = np.random.default_rng(SEED)
    for n in [x for x in SIZES if x < len(tr)] + [len(tr)]:
        mi, ma = [], []
        for _ in range(REPEATS if n < len(tr) else 1):
            idx = rng.choice(len(tr), size=n, replace=False)
            sub, Ysub = tr.iloc[idx], Ytr[idx]
            keep = Ysub.sum(axis=0) > 0          # a label may be absent in tiny samples
            fz_n = Featurizer()
            Xs = fz_n.fit_transform(sub.text)
            Xt = fz_n.transform(te.text)
            pred = np.zeros_like(Yte)
            mm = model(C).fit(Xs, Ysub[:, keep])
            pred[:, keep] = mm.predict_proba(Xt) >= 0.5
            met = emotion_metrics(Yte, pred)
            mi.append(met["micro_f1"]); ma.append(met["macro_f1"])
        curve[n] = {"micro_f1_mean": round(float(np.mean(mi)), 4),
                    "macro_f1_mean": round(float(np.mean(ma)), 4),
                    "macro_f1_std": round(float(np.std(ma)), 4)}
    res["learning_curve_tfidf_lr"] = curve
    out["emotion"] = res


def main():
    RES.mkdir(exist_ok=True)
    out = {}
    t = time.time(); run_sentiment(out); print(f"sentiment done {time.time()-t:.0f}s")
    t = time.time(); run_emotion(out); print(f"emotion done {time.time()-t:.0f}s")
    (RES / "baselines.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
