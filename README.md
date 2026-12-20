# When Is Prompting Enough? Few-Shot Prompting vs Efficient Fine-Tuning for Urdu

Code for the CS 5316 (LUMS, Fall 2026) project of Group 8: Akbar Munj, Alishba Javed Khan,
Minaa Azmat and Vania Amad. The final report is in
[`report/Group8_Final_Report.pdf`](report/Group8_Final_Report.pdf).

We compare few-shot prompting of open instruction-tuned LLMs with full and parameter-efficient
fine-tuning on two low-resource Urdu tasks:

* **Sentiment**: 3 classes (positive / negative / neutral), SAU-18 reviews.
* **Emotion**: 6 labels (anger, disgust, fear, sadness, surprise, happiness), zero or more per
  tweet, EmoThreat (FIRE 2022) Task A.

All methods share the same splits, metrics and a fixed 500-item test subset per task.

## Main results (500-item test subsets, macro-F1 %)

| Method | Labelled examples | Sentiment | Emotion |
|---|---|---|---|
| TF-IDF + logistic regression | all | 65.9 | 62.5 |
| Qwen2.5-7B-Instruct, zero-shot | 0 | **66.0** (best prompt) | 46.5 |
| Llama-3.1-8B-Instruct, 50-shot | 50 | 54.7 | **61.1** (best prompt) |
| mBERT, full fine-tuning | all | 74.2 | 62.2 |
| XLM-R base, full fine-tuning | all | **75.8** | **65.0** |
| QLoRA on Qwen2.5-1.5B, r = 16 | 3,000 / 3,216 | 64.6 | 59.3 |

* Demonstrations help emotion (Llama: 42.1 → 61.1 from 0 to 50 shots) but hurt sentiment,
  because class-balanced demonstrations pull predictions away from the frequent neutral class.
* Variance across demonstration sets is largest at k = 1.
* Fine-tuned encoders overtake the best prompt at about 1,000 (XLM-R) to 3,000 (mBERT) labelled
  examples.
* QLoRA trains 20–160× fewer parameters than mBERT but needed more GPU memory, was slower, and
  scored lower within our budget.

## Repository layout

```
src/data.py          cleaning, label aggregation, 70/10/20 splits (seed 42), leakage check
src/metrics.py       accuracy, macro-F1 | micro/macro-F1, exact match, Hamming loss
src/baselines.py     majority + TF-IDF (word + char n-grams) LR / SVM, learning curve, error analysis
src/fewshot.py       Part 1: k-shot prompting (k = 0, 1, 5, 10, 50; several demonstration sets)
src/finetune.py      Part 2: full fine-tuning of encoders and LoRA/QLoRA on a decoder
src/analysis.py      final analysis: tables, error analysis, paired bootstrap tests, figures
src/figures.py       baseline learning-curve figure (results/fig_learning_curve.pdf)
src/show_prompt.py   prints one real few-shot prompt exactly as the LLM receives it (no GPU)
src/smoke_utils.py   tiny random models so the GPU scripts can be tested on a CPU (--smoke)
notebooks/           the exact GPU commands used for the final results (Kaggle or Colab)
results/             baselines, analysis.json, figures, few-shot and fine-tuning run outputs
report/              final report (PDF, LaTeX source and figures)
data/raw/            original corpora (SAU-18 xlsx, EmoThreat Task A csv)
data/processed/      fixed train/val/test splits + stats.json (made by src/data.py)
```

## Data

Both corpora are publicly released research datasets; please cite the original authors if you
use them. They are included in `data/raw/`:

* `data/raw/sau18_urdu_annotated.xlsx`: SAU-18 (Safder et al., *Expert Systems* 2021), Urdu
  reviews from five domains, labelled by three annotators.
* `data/raw/emothreat_taskA_train.csv`: labelled part of EmoThreat Task A (Butt et al.,
  FIRE 2022), which contains the Ashraf et al. (2022) Urdu emotion tweets.

`python src/data.py` rebuilds the fixed splits in `data/processed/` (already included).

Data decisions:
* Sentiment gold label = majority vote of the three annotators. Items without a majority, and
  duplicates, are dropped, leaving 9,633 texts.
* The EmoThreat release also contains long "neutral" passages (median ~980 characters), while
  every emotion-labelled item is a tweet of at most 139 characters. Text length alone would
  give away "no emotion", so we keep only texts of at most 280 characters (4,595 tweets).
* Demonstrations come from the training split only. Hyperparameters, epochs and decision
  thresholds are chosen on the validation split only.

## How to run

### CPU part (about 3 minutes)
```
pip install -r requirements.txt
python src/data.py          # splits + stats
python src/baselines.py     # results/baselines.json
python src/figures.py       # results/fig_learning_curve.pdf
```

### Check the GPU code paths on a laptop (seconds, no downloads)
```
cd src
python fewshot.py  --task sentiment --smoke --shots 0 5 50 --n-test 16
python finetune.py --task emotion --arch lora --smoke --lr 1e-3
```
Smoke scores are meaningless (random tiny model); they only show the pipeline runs.

### GPU runs
The final runs used Kaggle sessions with 2× T4 GPUs (16 GB each, one task per GPU), with the
commands below; `notebooks/colab_gpu_runs.ipynb` lists them in order.

* **Few-shot**: `fewshot.py --load-4bit --batch-size 1` for `Qwen/Qwen2.5-7B-Instruct` and
  `unsloth/Meta-Llama-3.1-8B-Instruct` (same weights as Meta's release, not gated).
  `--batch-size 1` turns on shared-prefix KV caching: the instruction and demonstrations are
  encoded once per run and reused for every test item, so 50-shot prompts cost only ~30% more
  time than zero-shot.
* **Encoders**: `finetune.py --arch encoder` for `bert-base-multilingual-cased` (sizes
  100/500/1000/3000/full, 3 seeds) and `xlm-roberta-base` (100/1000/full).
* **QLoRA**: `finetune.py --arch lora --load-4bit --model Qwen/Qwen2.5-1.5B` (ranks 4/8/16/32
  at n = 1000, rank 16 at the other sizes, 2 seeds). Every run trains for at least 150 updates
  (`--min-steps`).

Outputs: `results/fewshot/` (per-run metrics and raw model outputs),
`results/finetune/*.jsonl` (one line per run) and `results/finetune/preds/` (test
probabilities of the first seed).

### Analysis
```
python src/analysis.py   # results/analysis.json (all report numbers), fig_fewshot.pdf, fig_datasize.pdf
```
To rebuild the report PDF, upload the files in `report/` to Overleaf (IEEEtran, pdfLaTeX).
One XLM-R run (sentiment, full data, seed 0) diverged to the majority class. Runs whose
validation macro-F1 stays below 0.25 are flagged and left out of the averages.
