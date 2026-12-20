"""Part 2: when does training beat prompting?

Two adapters of a pretrained model, trained on the SAME splits as everything else:
  --arch encoder : full fine-tuning of a multilingual encoder (mBERT; XLM-R as stretch goal)
  --arch lora    : supervised LoRA on a decoder LLM with a classification head
                   (optionally 4-bit base weights = QLoRA)

Sweeps the number of labelled training examples (--sizes) and, for LoRA, the adapter
rank (--ranks). For every run it records validation/test scores, wall-clock training
time, peak GPU memory and trainable parameter count, so we can plot F1 per example and
F1 per GB against the best few-shot result from Part 1.

Model selection: the epoch with the best validation score is the one reported on test;
for emotion, per-label thresholds are also tuned on validation.

Examples (GPU)
  python src/finetune.py --task sentiment --arch encoder --model bert-base-multilingual-cased
  python src/finetune.py --task emotion   --arch lora --model Qwen/Qwen2.5-1.5B --ranks 4 8 16 32 --load-4bit
Smoke test (CPU, tiny random model)
  python src/finetune.py --task emotion --arch lora --smoke
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import EMOTIONS, SENT_LABELS, fixed_test_subset
from metrics import emotion_metrics, sentiment_metrics

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
RES = ROOT / "results" / "finetune"


def load(task):
    pref = "sent" if task == "sentiment" else "emo"
    return [pd.read_csv(P / f"{pref}_{s}.csv") for s in ("train", "val", "test")]


def targets(df, task):
    if task == "sentiment":
        return df.label.map({l: i for i, l in enumerate(SENT_LABELS)}).values
    return df[EMOTIONS].values.astype(np.float32)


def build_model(args, rank):
    n = 3 if args.task == "sentiment" else len(EMOTIONS)
    ptype = ("single_label_classification" if args.task == "sentiment"
             else "multi_label_classification")
    if args.smoke:
        from smoke_utils import tiny_decoder_cls, tiny_encoder
        model, tok = (tiny_encoder if args.arch == "encoder" else tiny_decoder_cls)(n, ptype)
    else:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.model)
        kw = {"num_labels": n, "problem_type": ptype}
        if args.arch == "lora" and args.load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                        else torch.float16))
            kw["device_map"] = {"": 0}
        model = AutoModelForSequenceClassification.from_pretrained(args.model, **kw)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id

    if args.arch == "lora":
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        if args.load_4bit and not args.smoke:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        cfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=rank, lora_alpha=2 * rank,
                         lora_dropout=0.05,
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
        model = get_peft_model(model, cfg)
    return model, tok


def batches(df, y, tok, bs, max_len, shuffle, seed=0):
    idx = np.arange(len(df))
    if shuffle:
        np.random.default_rng(seed).shuffle(idx)
    texts = df.text.tolist()
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[t] for t in j], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        yield enc, torch.tensor(y[j])


@torch.no_grad()
def predict_scores(model, df, y, tok, args, device):
    model.eval()
    out = []
    for enc, _ in batches(df, y, tok, args.batch_size * 2, args.max_len, False):
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits.float()
        out.append(logits.softmax(-1) if args.task == "sentiment" else logits.sigmoid())
    return torch.cat(out).cpu().numpy()


def score(task, y, probs, th=None):
    if task == "sentiment":
        pred = [SENT_LABELS[i] for i in probs.argmax(1)]
        return sentiment_metrics([SENT_LABELS[i] for i in y], pred)
    return emotion_metrics(y, probs >= (0.5 if th is None else th))


def tune_th(y, probs):
    grid = np.arange(0.1, 0.71, 0.05)
    from sklearn.metrics import f1_score
    return np.array([grid[int(np.argmax([f1_score(y[:, j], probs[:, j] >= t, zero_division=0)
                                         for t in grid]))] for j in range(y.shape[1])])


def train_one(args, size, rank, seed, tr, va, te, device):
    torch.manual_seed(seed)
    sub = tr.sample(size, random_state=seed) if size < len(tr) else tr
    ytr, yva, yte = targets(sub, args.task), targets(va, args.task), targets(te, args.task)
    model, tok = build_model(args, rank)
    if not (args.arch == "lora" and args.load_4bit and not args.smoke):
        model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    best = {"val": -1}
    # tiny training sets get more epochs so every run sees at least --min-steps updates;
    # the reported epoch is still the one with the best validation score
    n_ep = max(args.epochs, int(np.ceil(args.min_steps * args.batch_size / len(sub))))
    for ep in range(n_ep):
        model.train()
        for enc, yb in batches(sub, ytr, tok, args.batch_size, args.max_len, True, seed + ep):
            loss = model(**{k: v.to(device) for k, v in enc.items()}, labels=yb.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); opt.zero_grad()
        pv = predict_scores(model, va, yva, tok, args, device)
        th = tune_th(yva, pv) if args.task == "emotion" else None
        v = score(args.task, yva, pv, th)["macro_f1"]
        if v > best["val"]:
            pt = predict_scores(model, te, yte, tok, args, device)
            si = te.index.get_indexer(fixed_test_subset(te).index)   # same 500 items as the LLMs
            best = {"val": v, "epoch": ep + 1, "test": score(args.task, yte, pt, th),
                    "test500": score(args.task, yte[si], pt[si], th), "probs": pt, "th": th}
    rec = {"task": args.task, "arch": args.arch,
           "model": "smoke" if args.smoke else args.model, "train_size": len(sub),
           "rank": rank if args.arch == "lora" else None, "seed": seed,
           "best_epoch": best["epoch"], "epochs_run": n_ep,
           "val_macro_f1": round(best["val"], 4), **best["test"],
           "test500": best["test500"],
           "train_seconds": round(time.time() - t0, 1), "trainable_params": trainable,
           "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
           if device.type == "cuda" else None}
    if seed == args.seeds[0]:                      # keep test probabilities for error analysis
        pdir = RES / "preds"
        pdir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pdir / f"{args.task}_{args.arch}_{args.model.split('/')[-1]}_n{len(sub)}_r{rank}.npz",
                            probs=best["probs"],
                            th=np.array([]) if best["th"] is None else best["th"])
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rec


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, te = load(args.task)
    if args.smoke:                                   # keep CPU smoke test to seconds
        va, te = va.head(64), te.head(64)
        args.sizes, args.epochs, args.seeds = [100], 1, [0]
        args.ranks = args.ranks[:1]
    RES.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{args.arch}_" + ("smoke" if args.smoke else args.model.split("/")[-1])
    out_path = RES / f"{tag}.jsonl"
    ranks = args.ranks if args.arch == "lora" else [None]
    for size in args.sizes:
        for rank in (ranks if size >= args.rank_sweep_min else ranks[:1]):
            for seed in args.seeds:
                rec = train_one(args, size, rank, seed, tr, va, te, device)
                print(json.dumps(rec), flush=True)
                with open(out_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["sentiment", "emotion"], required=True)
    ap.add_argument("--arch", choices=["encoder", "lora"], required=True)
    ap.add_argument("--model", default="bert-base-multilingual-cased")
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 500, 1000, 5000])
    ap.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--rank-sweep-min", type=int, default=0,
                    help="sweep all ranks only for sizes >= this; smaller sizes use the first rank")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--min-steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    main(ap.parse_args())
