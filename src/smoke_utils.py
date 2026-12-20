"""Tiny, randomly initialised models + a tokenizer trained on our own Urdu text.

Used only by the --smoke flag of each script, so the full code path (tokenise, batch,
train, predict, score) can be checked on a CPU laptop without downloading weights.
Smoke-test scores are meaningless; real runs load the pretrained models on a GPU.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}")


@lru_cache
def tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    texts = pd.concat([pd.read_csv(ROOT / "data/processed/sent_train.csv").text,
                       pd.read_csv(ROOT / "data/processed/emo_train.csv").text]).tolist()
    texts += ["positive negative neutral none anger disgust fear sadness surprise happiness"]
    tk = Tokenizer(models.BPE(unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "<|end|>", "<|system|>", "<|user|>",
               "<|assistant|>"]
    tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=4000, special_tokens=special))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]",
                                  cls_token="[CLS]", sep_token="[SEP]", eos_token="<|end|>")
    tok.chat_template = CHAT_TEMPLATE
    return tok


def tiny_encoder(num_labels: int, problem_type: str):
    from transformers import BertConfig, BertForSequenceClassification
    tok = tiny_tokenizer()
    cfg = BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                     num_attention_heads=2, intermediate_size=128, num_labels=num_labels,
                     problem_type=problem_type, pad_token_id=tok.pad_token_id)
    return BertForSequenceClassification(cfg), tok


def tiny_decoder_cls(num_labels: int, problem_type: str):
    from transformers import LlamaConfig, LlamaForSequenceClassification
    tok = tiny_tokenizer()
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, intermediate_size=128,
                      num_labels=num_labels, problem_type=problem_type,
                      pad_token_id=tok.pad_token_id)
    return LlamaForSequenceClassification(cfg), tok


def tiny_causal_lm():
    from transformers import LlamaConfig, LlamaForCausalLM
    tok = tiny_tokenizer()
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, intermediate_size=128,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    return LlamaForCausalLM(cfg), tok
