"""Print one real few-shot prompt, exactly as the LLM will receive it (no GPU needed).

Usage (from the src folder):
  python show_prompt.py                     # sentiment, 3 examples
  python show_prompt.py --task emotion --k 2
"""
import argparse
import sys

import pandas as pd

from data import fixed_test_subset
from fewshot import P, build_messages, gold_answer, parse, sample_demos

sys.stdout.reconfigure(encoding="utf-8")   # Urdu text on Windows consoles

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["sentiment", "emotion"], default="sentiment")
ap.add_argument("--k", type=int, default=3)
args = ap.parse_args()

pref = "sent" if args.task == "sentiment" else "emo"
train = pd.read_csv(P / f"{pref}_train.csv")
test = fixed_test_subset(pd.read_csv(P / f"{pref}_test.csv")).reset_index(drop=True)

demos = sample_demos(train, args.task, args.k, seed=1000 * args.k)
item = test.iloc[0]
for m in build_messages(item.text, demos, args.task):
    print(f"[{m['role'].upper()}]\n{m['content']}\n")
print("[CORRECT ANSWER, hidden from the model]\n" + gold_answer(item, args.task))
example = "Negative." if args.task == "sentiment" else "anger, sadness"
print(f"\nIf the model replied '{example}', the parser would read it as: {parse(example, args.task)[0]}")
