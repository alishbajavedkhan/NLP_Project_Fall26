"""Build the final report: fill the table placeholders of report/final_report.tex with rows
computed from the result files (no number in the tables is typed by hand), and write a single
self-contained LaTeX file plus its figures to report/final/ (ready for Overleaf).

Usage:  python src/tables.py
"""
import json
import shutil

import numpy as np
import pandas as pd

from analysis import RES, ROOT, fewshot_table, finetune_table

NAMES = {"bert-base-multilingual-cased": "mBERT (full FT)", "xlm-roberta-base": "XLM-R (full FT)",
         "Qwen2.5-1.5B": "QLoRA Qwen2.5-1.5B, $r$=16"}


def fs_rows(fs):
    agg = fs.groupby(["task", "model", "k"]).agg(
        f1=("macro_f1", "mean"), sd=("macro_f1", "std"), tok=("prompt_tokens_mean", "mean"),
        sec=("seconds", "mean"))
    best = agg.groupby(["task", "model"]).f1.max()
    lines = []
    for k in [0, 1, 5, 10, 50]:
        cells = []
        for task in ["sentiment", "emotion"]:
            for model in ["Qwen2.5-7B", "Llama-3.1-8B"]:
                r = agg.loc[(task, model, k)]
                c = f"{100 * r.f1:.1f}"
                if r.f1 == best[(task, model)]:
                    c = f"\\textbf{{{c}}}"
                if not pd.isna(r.sd):
                    c += f"$\\pm${100 * r.sd:.1f}"
                cells.append(c)
        x = agg.xs(k, level="k")
        lines.append(f"{k} & " + " & ".join(cells) + f" & {x.tok.mean():,.0f} & {x.sec.mean():.0f} \\\\")
    return "\n".join(lines)


def main_rows(fs, ft, base):
    rows = []        # (label, n, params, [acc, f1, mi, ma, em, hl], group)
    sb, eb = base["sentiment"], base["emotion"]

    def vec(s, e):
        return [s["accuracy"], s["macro_f1"], e["micro_f1"], e["macro_f1"], e["exact_match"],
                e["hamming_loss"]]
    rows.append(("Majority class / label set", "--", "--",
                 vec(sb["majority"]["test500"], eb["majority_labelset"]["test500"]), 0))
    rows.append(("TF-IDF + LR", "6,742/3,216", "--",
                 vec(sb["tfidf_lr"]["test500"], eb["tfidf_lr_ovr"]["test500"]), 0))
    for model in ["Qwen2.5-7B", "Llama-3.1-8B"]:
        for k in [0, 50]:
            s = fs[(fs.task == "sentiment") & (fs.model == model) & (fs.k == k)].mean(numeric_only=True)
            e = fs[(fs.task == "emotion") & (fs.model == model) & (fs.k == k)].mean(numeric_only=True)
            rows.append((f"{model}, $k$={k}", f"{k}", "0", vec(s, e), 1))
    for model in ["bert-base-multilingual-cased", "xlm-roberta-base", "Qwen2.5-1.5B"]:
        d = ft[ft.model == model]
        if model == "Qwen2.5-1.5B":
            d = d[d["rank"] == 16]
        vals, sizes = {}, []
        for task in ["sentiment", "emotion"]:
            x = d[d.task == task]
            x = x[x.train_size == x.train_size.max()]
            sizes.append(f"{int(x.train_size.iloc[0]):,}")
            vals[task] = x.mean(numeric_only=True)
            params = x.trainable_params.iloc[0] / 1e6
        s, e = vals["sentiment"], vals["emotion"]
        rows.append((NAMES[model], "/".join(sizes), f"{params:.1f}M",
                     [s.t500_accuracy, s.t500_macro_f1, e.t500_micro_f1, e.t500_macro_f1,
                      e.t500_exact_match, e.t500_hamming_loss], 2))
    M = np.array([r[3] for r in rows], dtype=float)
    best = [M[1:, j].min() if j == 5 else M[1:, j].max() for j in range(6)]
    out, last = [], 0
    for label, n, p, v, grp in rows:
        if grp != last:
            out.append("\\midrule")
            last = grp
        cells = []
        for j, x in enumerate(v):
            c = f"{x:.3f}" if j == 5 else f"{100 * x:.1f}"
            if abs(x - best[j]) < 1e-9:
                c = f"\\textbf{{{c}}}"
            cells.append(c)
        out.append(f"{label} & {n} & {p} & " + " & ".join(cells) + " \\\\")
    return "\n".join(out)


def rank_rows(ft):
    x = ft[ft.train_size == 1000]
    lines = []
    for (arch, model, rank), g in x.groupby(["arch", "model", "rank"]):
        s, e = g[g.task == "sentiment"], g[g.task == "emotion"]
        lab = f"QLoRA $r$={rank}" if arch == "lora" else NAMES[model].replace(" (full FT)", "")
        p = s.trainable_params.iloc[0] / 1e6
        f = lambda d: f"{100 * d.macro_f1.mean():.1f}" + (
            f"$\\pm${100 * d.macro_f1.std():.1f}" if len(d) > 1 else "")
        lines.append((0 if arch == "encoder" else 1, rank,
                      f"{lab} & {p:.1f}M & {f(s)} & {f(e)} & {g.peak_gpu_gb.max():.1f} & "
                      f"{e.train_seconds.mean() / 60:.1f} \\\\"))
    lines.sort(key=lambda t: (t[0], t[1]))
    body = [l for _, _, l in lines]
    first_lora = next(i for i, (a, _, _) in enumerate(lines) if a == 1)
    body.insert(first_lora, "\\midrule")
    return "\n".join(body)


def main():
    fs, ft = fewshot_table(), finetune_table()
    ft["rank"] = ft["rank"].fillna(0).astype(int)
    base = json.loads((RES / "baselines.json").read_text(encoding="utf-8"))
    tex = (ROOT / "report" / "final_report.tex").read_text(encoding="utf-8")
    fill = {"%FSROWS%": fs_rows(fs), "%MAINROWS%": main_rows(fs, ft, base), "%RANKROWS%": rank_rows(ft)}
    for k, v in fill.items():
        print(f"---- {k}\n{v}")
        tex = tex.replace(k, v)
    out = ROOT / "report" / "final"
    out.mkdir(exist_ok=True)
    (out / "Group8_Final_Report.tex").write_text(tex, encoding="utf-8")
    for f in ["fig_fewshot.pdf", "fig_datasize.pdf"]:
        if (RES / f).exists():
            shutil.copy(RES / f, out / f)
    left = [k for k in ["%FSROWS%", "%MAINROWS%", "%RANKROWS%", "%FTDISC%", "%CONCLUSION%"] if k in tex]
    print("unfilled placeholders:", left)


if __name__ == "__main__":
    main()
