"""Final analysis: collects Part 1 (few-shot) and Part 2 (fine-tuning) results, compares them
with the baselines on the same fixed 500-item test subset, and repeats the error analysis
(negation, domain, mixed emotions) for the best model of each family.

Inputs : results/baselines.json, results/fewshot/*, results/finetune/*.jsonl, results/finetune/preds/*
Outputs: results/analysis.json, results/fig_fewshot.pdf, results/fig_datasize.pdf

Usage:  python src/analysis.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier

from baselines import Featurizer, has_negation
from data import EMOTIONS, SENT_LABELS, fixed_test_subset
from fewshot import parse
from metrics import emotion_metrics, sentiment_metrics

ROOT = Path(__file__).resolve().parents[1]
P, RES = ROOT / "data" / "processed", ROOT / "results"
FS, FT = RES / "fewshot", RES / "finetune"
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "lines.markersize": 3.2})
SHORT = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Meta-Llama-3.1-8B-Instruct": "Llama-3.1-8B"}
PREF = {"sentiment": "sent", "emotion": "emo"}
rng = np.random.default_rng(0)


def load_split(task, s):
    return pd.read_csv(P / f"{PREF[task]}_{s}.csv")


def score(task, gold, pred):
    return sentiment_metrics(gold, pred) if task == "sentiment" else emotion_metrics(gold, pred)


def gold_of(task, df):
    return df.label.values if task == "sentiment" else df[EMOTIONS].values


# ---------------------------------------------------------------- baselines
def tfidf_preds(task, base):
    """Refit the tuned TF-IDF+LR baseline (same C / thresholds) to get per-item predictions."""
    tr, te = load_split(task, "train"), load_split(task, "test")
    fz = Featurizer()
    Xtr, Xte = fz.fit_transform(tr.text), fz.transform(te.text)
    if task == "sentiment":
        m = LogisticRegression(C=base["sentiment"]["tfidf_lr"]["chosen_C"], max_iter=3000).fit(Xtr, tr.label)
        return m.predict(Xte)
    b = base["emotion"]["tfidf_lr_ovr"]
    m = OneVsRestClassifier(LogisticRegression(C=b["chosen_C"], max_iter=3000,
                                               class_weight="balanced")).fit(Xtr, tr[EMOTIONS].values)
    th = np.array([b["thresholds"][e] for e in EMOTIONS])
    return (m.predict_proba(Xte) >= th).astype(int)


# ----------------------------------------------------------------- few-shot
def fewshot_table():
    runs = [pd.read_csv(f) for f in FS.glob("*_runs.csv") if "smoke" not in f.name]
    if not runs:
        return pd.DataFrame()
    df = pd.concat(runs, ignore_index=True)
    df["model"] = df.model.map(lambda m: SHORT.get(m, m))
    return df


def fewshot_item_preds(task, model_tag, k, seed):
    f = FS / f"{task}_{model_tag}_k{k}_s{seed}_outputs.csv"
    out = pd.read_csv(f, keep_default_na=False)
    preds = [parse(o, task)[0] for o in out.raw_output]
    return np.array(preds) if task == "sentiment" else np.array(preds, dtype=int)


# --------------------------------------------------------------- fine-tuning
def finetune_table(include_diverged=False):
    rows = []
    for f in FT.glob("*.jsonl"):
        if "smoke" in f.name:
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            t5 = r.pop("test500")
            rows.append({**r, **{f"t500_{k}": v for k, v in t5.items()}})
    df = pd.DataFrame(rows)
    if len(df):
        df["model"] = df.model.str.split("/").str[-1]
        # the same (task, model, size, rank, seed) can be logged by two GPU jobs; keep one
        df = df.drop_duplicates(["task", "arch", "model", "train_size", "rank", "seed"])
        # a run whose best VALIDATION macro-F1 stays at majority-class level has diverged
        # (seen once: XLM-R, sentiment, full data, seed 0); it is reported but not averaged
        df["diverged"] = df.val_macro_f1 < 0.25
        if include_diverged:
            return df
        df = df[~df.diverged]
    return df


def finetune_item_preds(task, arch, n, rank, model_hint):
    cands = sorted((FT / "preds").glob(f"{task}_{arch}_{model_hint}_n{n}_r{rank}.npz"))
    if not cands:
        return None
    z = np.load(cands[0])
    probs, th = z["probs"], z["th"]
    if task == "sentiment":
        return np.array([SENT_LABELS[i] for i in probs.argmax(1)])
    return (probs >= (th if th.size else 0.5)).astype(int)


# ------------------------------------------------------------------- helpers
def boot_diff(task, gold, a, b, n=2000):
    """Paired bootstrap of macro-F1(a) - macro-F1(b); returns 95% interval."""
    idx = np.arange(len(gold))
    d = []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        d.append(score(task, gold[s], a[s])["macro_f1"] - score(task, gold[s], b[s])["macro_f1"])
    return [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]


def error_profile(task, te, pred):
    gold = gold_of(task, te)
    if task == "sentiment":
        ok = pred == gold
        neg = te.text.map(has_negation).values
        conf = pd.crosstab(pd.Series(gold, name="gold"), pd.Series(pred, name="pred"))
        return {"acc_neg": round(float(ok[neg].mean()), 4), "acc_noneg": round(float(ok[~neg].mean()), 4),
                "acc_by_domain": te.assign(ok=ok).groupby("domain").ok.mean().round(4).to_dict(),
                "pred_dist": {l: round(float((pred == l).mean()), 3) for l in SENT_LABELS},
                "neg_to_neu": round(float(((gold == "negative") & (pred == "neutral")).sum()
                                          / (gold == "negative").sum()), 4),
                "pos_neg_swaps": int((((gold == "positive") & (pred == "negative")) |
                                      ((gold == "negative") & (pred == "positive"))).sum()),
                "confusion": conf.to_dict()}
    k = gold.sum(1)
    em = (gold == pred).all(1)
    return {"per_label_f1": dict(zip(EMOTIONS, np.round(f1_score(gold, pred, average=None,
                                                                 zero_division=0), 4).tolist())),
            "em_by_n_gold": {int(n): round(float(em[k == n].mean()), 4) for n in (1, 2, 3)
                             if (k == n).sum() >= 10},
            "mean_pred_labels": round(float(pred.sum(1).mean()), 3),
            "mean_gold_labels": round(float(gold.sum(1).mean()), 3)}


# ---------------------------------------------------------------------- main
def main():
    base = json.loads((RES / "baselines.json").read_text())
    fs, ft = fewshot_table(), finetune_table()
    out = {}

    for task in ["sentiment", "emotion"]:
        te_full = load_split(task, "test")
        sub = fixed_test_subset(te_full)
        si = te_full.index.get_indexer(sub.index)
        te = sub.reset_index(drop=True)
        gold = gold_of(task, te)
        res = {}

        # few-shot summary per model and k
        f = fs[fs.task == task] if len(fs) else fs
        res["fewshot"] = {}
        cols = ["accuracy", "macro_f1"] if task == "sentiment" else ["micro_f1", "macro_f1", "exact_match", "hamming_loss"]
        for model, g in (f.groupby("model") if len(f) else []):
            agg = g.groupby("k").agg({**{c: ["mean", "std"] for c in cols}, "invalid_rate": "mean",
                                      "prompt_tokens_mean": "mean", "seconds": "mean", "seed": "count"})
            agg.columns = ["_".join(c) for c in agg.columns]
            res["fewshot"][model] = agg.round(4).reset_index().to_dict(orient="records")

        # fine-tuning summary
        d = ft[ft.task == task] if len(ft) else ft
        res["finetune"] = {}
        if len(d):
            d = d.assign(rank=d["rank"].fillna(0).astype(int))
            g = d.groupby(["arch", "model", "train_size", "rank"])
            agg = g.agg(t500_f1=("t500_macro_f1", "mean"), t500_f1_std=("t500_macro_f1", "std"),
                        test_f1=("macro_f1", "mean"), test_f1_std=("macro_f1", "std"),
                        **({"t500_acc": ("t500_accuracy", "mean")} if task == "sentiment" else
                           {"t500_micro": ("t500_micro_f1", "mean"), "t500_exact": ("t500_exact_match", "mean"),
                            "t500_hl": ("t500_hamming_loss", "mean")}),
                        secs=("train_seconds", "mean"), params=("trainable_params", "first"),
                        gpu=("peak_gpu_gb", "max"), seeds=("seed", "count"), epoch=("best_epoch", "mean"))
            res["finetune"] = agg.round(4).reset_index().to_dict(orient="records")

        # head-to-head on the 500-item subset, with per-item predictions
        preds = {"TF-IDF+LR": tfidf_preds(task, base)[si]}
        best_fs = None
        if len(f):
            m = f.groupby(["model", "k"]).macro_f1.mean()
            (bm, bk) = m.idxmax()
            tag = [t for t, s in SHORT.items() if s == bm][0] if bm in SHORT.values() else bm
            seeds = f[(f.model == bm) & (f.k == bk)].sort_values("macro_f1")
            mid_seed = int(seeds.iloc[len(seeds) // 2].seed)           # median demo set
            preds[f"{bm} k={bk}"] = fewshot_item_preds(task, tag, bk, mid_seed)
            best_fs = {"model": bm, "k": int(bk), "mean_macro_f1": round(float(m.max()), 4),
                       "median_seed": mid_seed}
            for mm in f.model.unique():                              # zero-shot of each model
                tg = [t for t, s in SHORT.items() if s == mm][0] if mm in SHORT.values() else mm
                if (FS / f"{task}_{tg}_k0_s0_outputs.csv").exists():
                    preds[f"{mm} k=0"] = fewshot_item_preds(task, tg, 0, 0)
        if len(d):
            for (arch, model), da in d.groupby(["arch", "model"]):
                mx = da.train_size.max()
                rk = da[da.train_size == mx].groupby("rank").t500_macro_f1.mean().idxmax()
                p = finetune_item_preds(task, arch, mx, rk if arch == "lora" else None, model)
                if p is not None:
                    preds[f"{model} ({arch}, n={mx}{', r=' + str(rk) if arch == 'lora' else ''})"] = p[si]
        res["best_fewshot"] = best_fs
        res["head2head"] = {n: {**score(task, gold, p), **error_profile(task, te, p)} for n, p in preds.items()}
        names = list(preds)
        res["bootstrap_vs_tfidf"] = {n: boot_diff(task, gold, preds[n], preds["TF-IDF+LR"])
                                     for n in names[1:]}
        out[task] = res

    (RES / "analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    figures(fs, ft, base, out)
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str)[:20000])


def figures(fs, ft, base, out):
    if len(fs):
        KS = [0, 1, 5, 10, 50]
        fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.9))
        for ax, task in zip(axes, ["sentiment", "emotion"]):
            for (model, g), st in zip(fs[fs.task == task].groupby("model"), ["o-", "s--"]):
                a = g.groupby("k").macro_f1.agg(["mean", "std"]).fillna(0).reindex(KS)
                ax.errorbar(range(len(KS)), a["mean"] * 100, yerr=a["std"] * 100, fmt=st, color="black",
                            mfc="white" if "Llama" in model else "black", capsize=1.5, label=model)
            key = "tfidf_lr" if task == "sentiment" else "tfidf_lr_ovr"
            ax.axhline(base[task][key]["test500"]["macro_f1"] * 100, color="0.5", lw=0.8, ls=":",
                       label="TF-IDF+LR (6.7k / 3.2k train)")
            ax.set_xticks(range(len(KS))); ax.set_xticklabels([str(k) for k in KS])
            ax.set_xlim(-0.3, len(KS) - 0.7)
            ax.set_xlabel("Demonstrations $k$"); ax.set_title(task.capitalize(), fontsize=7)
            ax.grid(True, lw=0.3, color="0.85")
        axes[0].set_ylabel("Macro-F1 (\\%, 500-item test)")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=5.8, loc="lower center", ncol=3)
        fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.1, 1, 1))
        fig.savefig(RES / "fig_fewshot.pdf"); fig.savefig(RES / "fig_fewshot.png", dpi=200)
        plt.close(fig)

    if len(ft):
        fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.85))
        for ax, task in zip(axes, ["sentiment", "emotion"]):
            c = base[task]["learning_curve_tfidf_lr"]
            ax.plot([int(k) for k in c], [v["macro_f1_mean"] * 100 for v in c.values()], "x:",
                    color="0.45", label="TF-IDF+LR")
            d = ft[ft.task == task]
            styles = {"bert-base-multilingual-cased": ("o-", "black", "mBERT (full FT)"),
                      "xlm-roberta-base": ("^-.", "0.35", "XLM-R (full FT)"),
                      "Qwen2.5-1.5B": ("s--", "black", "QLoRA Qwen-1.5B, r=16")}
            for model, g in d.groupby("model"):
                if "lora" in set(g.arch):
                    g = g[g["rank"] == 16]
                a = g.groupby("train_size").macro_f1.agg(["mean", "std"]).fillna(0)
                st, col, lab = styles.get(model, ("d-", "black", model))
                ax.errorbar(a.index, a["mean"] * 100, yerr=a["std"] * 100, fmt=st, color=col,
                            mfc="white" if "Qwen" in model else col, capsize=1.5, label=lab)
            bf = out[task].get("best_fewshot")
            if bf:
                ax.axhline(bf["mean_macro_f1"] * 100, color="0.3", lw=0.8, ls=(0, (4, 2)),
                           label="best few-shot (500 items)")
            ax.set_xscale("log"); ax.set_xlabel("Training examples"); ax.set_title(task.capitalize(), fontsize=7)
            ax.grid(True, lw=0.3, color="0.85")
        axes[0].set_ylabel("Test macro-F1")
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=5.3, loc="lower center", ncol=3)
        fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.17, 1, 1))
        fig.savefig(RES / "fig_datasize.pdf"); fig.savefig(RES / "fig_datasize.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
