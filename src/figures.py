"""Figures for the report (greyscale, IEEE column width).

fig_learning_curve.pdf : TF-IDF+LR macro-F1 vs number of training examples (both tasks)
fig_fewshot.pdf        : few-shot macro-F1 mean and spread vs k (once Part 1 runs exist)

Usage:  python src/figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
                     "lines.linewidth": 1.0, "lines.markersize": 3.5})


def learning_curve():
    b = json.loads((RES / "baselines.json").read_text())
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for task, style, label in [("sentiment", "o-", "Sentiment (3-class)"),
                               ("emotion", "s--", "Emotion (multi-label)")]:
        c = b[task]["learning_curve_tfidf_lr"]
        n = [int(k) for k in c]
        m = [v["macro_f1_mean"] for v in c.values()]
        s = [v["macro_f1_std"] for v in c.values()]
        ax.errorbar(n, m, yerr=s, fmt=style, color="black", capsize=2, label=label,
                    mfc="white" if task == "emotion" else "black")
    ax.set_xscale("log")
    ax.set_xlabel("Labelled training examples (log scale)")
    ax.set_ylabel("Test macro-F1")
    ax.grid(True, which="major", lw=0.3, color="0.8")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(RES / "fig_learning_curve.pdf")
    fig.savefig(RES / "fig_learning_curve.png", dpi=200)


def fewshot():
    files = list((RES / "fewshot").glob("*_runs.csv"))
    files = [f for f in files if "smoke" not in f.name]
    if not files:
        return
    df = pd.concat(pd.read_csv(f) for f in files)
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    styles = iter(["o-", "s--", "^-.", "d:"])
    for (task, model), g in df.groupby(["task", "model"]):
        a = g.groupby("k").macro_f1.agg(["mean", "std"]).fillna(0)
        ax.errorbar(a.index, a["mean"], yerr=a["std"], fmt=next(styles), color="black",
                    capsize=2, label=f"{task} / {model}")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("Shots (k)"); ax.set_ylabel("Test macro-F1")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(RES / "fig_fewshot.pdf")


if __name__ == "__main__":
    learning_curve()
    fewshot()
    print("figures written to", RES)
