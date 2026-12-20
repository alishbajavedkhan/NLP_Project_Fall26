"""Part 1: few-shot prompting of instruction-tuned decoder LLMs.

For each task, model, shot count k in {0, 1, 5, 10, 50} and demonstration seed:
  1. sample k demonstrations from the TRAIN split only
     (sentiment: class-balanced when k >= 3; emotion: random, so label co-occurrence is kept),
  2. build one chat prompt per test item (same instruction for every condition),
  3. greedy-decode a short answer and parse it into a label / label set,
  4. score with the same metrics as every other method, and log the invalid-output rate.

Running several demonstration seeds per k gives mean and spread of F1, which is how we
show the bias-variance pattern (low k: stable but low; high k: higher but seed-sensitive).

Examples
  python src/fewshot.py --task sentiment --model Qwen/Qwen2.5-7B-Instruct --load-4bit
  python src/fewshot.py --task emotion   --model meta-llama/Llama-3.1-8B-Instruct --load-4bit
  python src/fewshot.py --task sentiment --smoke      # tiny random model, CPU, tests the pipeline
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data import EMOTIONS, SENT_LABELS, fixed_test_subset
from metrics import emotion_metrics, sentiment_metrics

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
RES = ROOT / "results" / "fewshot"

SHOTS = [0, 1, 5, 10, 50]
SEEDS_PER_K = {0: 1, 1: 5, 5: 5, 10: 5, 50: 3}
MAX_DEMO_CHARS = 300   # long demonstrations are truncated to keep 50-shot prompts in context

INSTR = {
    "sentiment": (
        "You are an expert annotator of Urdu text. Classify the sentiment of the Urdu text "
        "as exactly one of: positive, negative, neutral. "
        "Answer with the single label only."),
    "emotion": (
        "You are an expert annotator of Urdu text. Identify every emotion expressed in the "
        "Urdu text, choosing from: anger, disgust, fear, sadness, surprise, happiness. "
        "A text may express several emotions or none. Answer with a comma-separated list "
        "of labels, or 'none'."),
}


# ------------------------------------------------------------ demonstrations
def gold_answer(row, task) -> str:
    if task == "sentiment":
        return row["label"]
    labs = [e for e in EMOTIONS if row[e] == 1]
    return ", ".join(labs) if labs else "none"


def sample_demos(train: pd.DataFrame, task: str, k: int, seed: int) -> pd.DataFrame:
    if k == 0:
        return train.iloc[:0]
    rng = np.random.default_rng(seed)
    if task == "sentiment" and k >= 3:
        per = [k // 3 + (1 if i < k % 3 else 0) for i in range(3)]
        parts = [train[train.label == lab].sample(n, random_state=int(rng.integers(1e9)))
                 for lab, n in zip(SENT_LABELS, per)]
        demos = pd.concat(parts)
    else:
        demos = train.sample(k, random_state=int(rng.integers(1e9)))
    return demos.sample(frac=1, random_state=seed)          # shuffle order


def build_messages(text: str, demos: pd.DataFrame, task: str) -> list:
    msgs = [{"role": "system", "content": INSTR[task]}]
    for _, d in demos.iterrows():
        msgs.append({"role": "user", "content": f"Text: {d['text'][:MAX_DEMO_CHARS]}"})
        msgs.append({"role": "assistant", "content": gold_answer(d, task)})
    msgs.append({"role": "user", "content": f"Text: {text}"})
    return msgs


# ------------------------------------------------------------------- parsing
def parse(output: str, task: str):
    """Returns (prediction, valid_flag). Invalid outputs fall back to a fixed default."""
    o = output.lower()
    if task == "sentiment":
        hits = [(o.find(l), l) for l in SENT_LABELS if l in o]
        if not hits:
            return "neutral", False
        return min(hits)[1], True                     # first label mentioned
    vec = [int(bool(re.search(rf"\b{e}\b", o))) for e in EMOTIONS]
    valid = any(vec) or "none" in o
    return vec, valid


# ------------------------------------------------------------------ backends
class HFBackend:
    def __init__(self, model_id: str, load_4bit: bool = False, smoke: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        if smoke:
            from smoke_utils import tiny_causal_lm
            self.model, self.tok = tiny_causal_lm()
        else:
            # T4 GPUs have no bf16 support, so fall back to fp16 there
            dt = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                  else torch.float16)
            kw = {"dtype": dt, "device_map": "auto"}
            if load_4bit:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_compute_dtype=dt,
                    bnb_4bit_quant_type="nf4")
            self.tok = AutoTokenizer.from_pretrained(model_id)
            self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        print("device map:", set(getattr(self.model, "hf_device_map", {"": "n/a"}).values()), flush=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model.eval()

    def n_tokens(self, msgs) -> int:
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def generate_shared_prefix(self, all_msgs, max_new_tokens):
        """Greedy decoding for prompts that share a long prefix (instruction + demonstrations).

        The shared prefix is encoded once and its KV cache is copied for every test item,
        so each item only costs its own ~100 suffix tokens. Outputs are identical to
        encoding every full prompt separately (same tokens, greedy decoding)."""
        import copy
        ids = [self.tok(self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False),
                        add_special_tokens=False)["input_ids"] for m in all_msgs]
        n = min(len(x) for x in ids)
        first = ids[0]
        p = 0
        while p < n - 1 and all(x[p] == first[p] for x in ids):
            p += 1
        dev = self.model.device
        with self.torch.no_grad():
            pre = self.torch.tensor([first[:p]], device=dev)
            cache = self.model(input_ids=pre, use_cache=True).past_key_values
            outs = []
            for x in ids:
                inp = self.torch.tensor([x], device=dev)
                out = self.model.generate(input_ids=inp, attention_mask=self.torch.ones_like(inp),
                                          past_key_values=copy.deepcopy(cache),
                                          max_new_tokens=max_new_tokens, do_sample=False,
                                          pad_token_id=self.tok.pad_token_id)
                outs.append(self.tok.decode(out[0, len(x):], skip_special_tokens=True))
        return outs

    def generate(self, batch_msgs, max_new_tokens):
        prompts = [self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False)
                   for m in batch_msgs]
        enc = self.tok(prompts, return_tensors="pt", padding=True,
                       add_special_tokens=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


# ---------------------------------------------------------------------- main
def run(args):
    pref = "sent" if args.task == "sentiment" else "emo"
    train = pd.read_csv(P / f"{pref}_train.csv")
    test = pd.read_csv(P / f"{pref}_test.csv")
    if args.n_test:                                        # fixed subset shared by all methods
        test = fixed_test_subset(test, args.n_test).reset_index(drop=True)

    backend = HFBackend(args.model, args.load_4bit, args.smoke)
    max_new = 6 if args.task == "sentiment" else 24
    tag = "smoke" if args.smoke else args.model.split("/")[-1]
    RES.mkdir(parents=True, exist_ok=True)
    rows = []

    for k in args.shots:
        n_seeds = SEEDS_PER_K.get(k, 1) if not args.smoke else 1
        if args.max_seeds:
            n_seeds = min(n_seeds, args.max_seeds)
        for s in range(n_seeds):
            demos = sample_demos(train, args.task, k, seed=1000 * k + s)
            msgs = [build_messages(t, demos, args.task) for t in test.text]
            t0 = time.time()
            if args.batch_size <= 1:
                outs = backend.generate_shared_prefix(msgs, max_new)
            else:
                outs = []
                for i in range(0, len(msgs), args.batch_size):
                    outs += backend.generate(msgs[i:i + args.batch_size], max_new)
            parsed = [parse(o, args.task) for o in outs]
            preds, valid = [p for p, _ in parsed], [v for _, v in parsed]
            if args.task == "sentiment":
                met = sentiment_metrics(test.label, preds)
            else:
                met = emotion_metrics(test[EMOTIONS].values, np.array(preds))
            rec = {"task": args.task, "model": tag, "k": k, "seed": s, **met,
                   "invalid_rate": round(1 - float(np.mean(valid)), 4),
                   "prompt_tokens_mean": int(np.mean([backend.n_tokens(m) for m in msgs[:20]])),
                   "seconds": round(time.time() - t0, 1), "n_test": len(test)}
            rows.append(rec)
            print(json.dumps(rec), flush=True)
            pd.DataFrame({"text": test.text, "raw_output": outs}).to_csv(
                RES / f"{args.task}_{tag}_k{k}_s{s}_outputs.csv", index=False)
            pd.DataFrame(rows).to_csv(RES / f"{args.task}_{tag}_runs.csv", index=False)

    df = pd.DataFrame(rows)
    key = "macro_f1"
    summary = df.groupby("k")[key].agg(["mean", "std", "min", "max"]).round(4)
    print(f"\n{args.task} / {tag}: {key} by number of shots\n{summary}")
    summary.to_csv(RES / f"{args.task}_{tag}_summary.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sentiment", "emotion"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--shots", type=int, nargs="+", default=SHOTS)
    ap.add_argument("--n-test", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seeds", type=int, default=0, help="cap demo sets per k (0 = no cap)")
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny random model on CPU")
    run(ap.parse_args())
