"""Transfer learning: fine-tune a pre-trained transformer for review sentiment with LoRA / QLoRA (PEFT).

    # real run (downloads the pre-trained model from the Hugging Face Hub)
    python -m ecomai.finetune.lora_classifier --base distilbert-base-multilingual-cased --epochs 2
    # QLoRA (4-bit base weights) - needs an NVIDIA GPU + bitsandbytes
    python -m ecomai.finetune.lora_classifier --base neuralmind/bert-base-portuguese-cased --qlora
    # offline smoke test (tiny random model + locally-trained tokenizer, runs on CPU in ~1 min)
    python -m ecomai.finetune.lora_classifier --smoke

Reports metrics *before* (pre-trained backbone + untrained head) and *after* fine-tuning,
plus trainable-parameter count (LoRA trains ~1% of the weights).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset

from ecomai.core.config import get_settings
from ecomai.finetune.dataset import classification_splits


class TextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tok, max_len: int = 128) -> None:
        self.enc = tok(df.text.tolist(), truncation=True, max_length=max_len, padding="max_length")
        self.labels = df.label.tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def local_tokenizer(texts: list[str], vocab_size: int = 2000):
    """Train a WordPiece tokenizer from scratch (used for the offline smoke test)."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tk = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.train_from_iterator(texts, trainers.WordPieceTrainer(
        vocab_size=vocab_size, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]))
    return PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", unk_token="[UNK]",
                                   cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]")


def load_backbone(base: str, smoke: bool, qlora: bool, texts: list[str], labels: list[str]):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    id2label = dict(enumerate(labels))
    label2id = {v: k for k, v in id2label.items()}
    if smoke:
        from transformers import DistilBertConfig, DistilBertForSequenceClassification

        tok = local_tokenizer(texts)
        cfg = DistilBertConfig(vocab_size=tok.vocab_size, dim=64, n_layers=2, n_heads=2, hidden_dim=128,
                               num_labels=len(labels), id2label=id2label, label2id=label2id,
                               pad_token_id=tok.pad_token_id)
        return tok, DistilBertForSequenceClassification(cfg)
    tok = AutoTokenizer.from_pretrained(base)
    kwargs = dict(num_labels=len(labels), id2label=id2label, label2id=label2id)
    if qlora:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16)
        kwargs["device_map"] = "auto"
    return tok, AutoModelForSequenceClassification.from_pretrained(base, **kwargs)


def metrics_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "macro_f1": f1_score(labels, preds, average="macro")}


def evaluate(trainer, ds, labels: list[str]) -> dict:
    out = trainer.predict(ds)
    preds = out.predictions.argmax(-1)
    ids = list(range(len(labels)))
    return {"accuracy": round(float(accuracy_score(out.label_ids, preds)), 4),
            "macro_f1": round(float(f1_score(out.label_ids, preds, labels=ids, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(out.label_ids, preds, labels=ids).tolist(),
            "report": classification_report(out.label_ids, preds, labels=ids, target_names=labels,
                                            output_dict=True, zero_division=0)}


def main(base: str, epochs: float, lr: float, r: int, qlora: bool, smoke: bool, max_rows: int) -> dict:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    train, val, test, data_info = classification_splits(max_rows=max_rows, dedupe=not smoke)
    labels = data_info["labels"]
    for name, why in data_info["dropped"].items():
        print(f"NOTE: class '{name}' left out - {why}.")
    print(f"Training on {len(train)} distinct texts, classes: {labels}")
    tok, model = load_backbone(base, smoke, qlora, train.text.tolist(), labels)
    if qlora:
        model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=r, lora_alpha=2 * r, lora_dropout=0.1,
                      target_modules=["q_lin", "v_lin"] if "distilbert" in (base + str(smoke)).lower()
                      or smoke else None)
    model = get_peft_model(model, lora)
    trainable, total = model.get_nb_trainable_parameters()

    out_dir = get_settings().artifacts_dir / "finetune" / ("smoke_classifier" if smoke else Path(base).name)
    ds_train, ds_val, ds_test = (TextDataset(d, tok) for d in (train, val, test))
    args = TrainingArguments(output_dir=str(out_dir / "checkpoints"), num_train_epochs=epochs, learning_rate=lr,
                             per_device_train_batch_size=32, per_device_eval_batch_size=64, eval_strategy="epoch",
                             save_strategy="no", logging_steps=20, report_to=[], seed=42,
                             use_cpu=not torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                      compute_metrics=metrics_fn)
    before = evaluate(trainer, ds_test, labels)
    t0 = time.perf_counter()
    trainer.train()
    after = evaluate(trainer, ds_test, labels)

    model.save_pretrained(out_dir / "adapter")          # LoRA weights only (a few MB)
    merged = model.merge_and_unload()                   # fold adapters into the backbone for serving
    merged.save_pretrained(out_dir / "merged")
    tok.save_pretrained(out_dir / "merged")
    result = {"base_model": "tiny-distilbert (smoke)" if smoke else base, "method": "QLoRA" if qlora else "LoRA",
              "lora_rank": r, "trainable_params": trainable, "total_params": total,
              "trainable_pct": round(100 * trainable / total, 3), "train_rows": len(train),
              "train_seconds": round(time.perf_counter() - t0, 1),
              "before": {k: v for k, v in before.items() if k != "report"},
              "after": {k: v for k, v in after.items() if k != "report"},
              "per_class_f1_after": {c: round(after["report"][c]["f1-score"], 4) for c in labels},
              "labels": labels, "data": data_info,
              "log_history": [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    (get_settings().artifacts_dir / "finetune" / "latest_classifier.json").write_text(
        json.dumps({"path": str(out_dir / "merged"), **result}, indent=2))
    return result


def predict(texts: list[str], model_dir: str | None = None) -> list[dict]:
    from transformers import pipeline

    if model_dir is None:
        latest = get_settings().artifacts_dir / "finetune" / "latest_classifier.json"
        model_dir = json.loads(latest.read_text())["path"]
    clf = pipeline("text-classification", model=model_dir, tokenizer=model_dir, top_k=None)
    return [{"text": t, "scores": {d["label"]: round(d["score"], 4) for d in res}} for t, res in zip(texts, clf(texts))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="distilbert-base-multilingual-cased")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--max-rows", type=int, default=20000)
    a = ap.parse_args()
    res = main(a.base, a.epochs, a.lr, a.rank, a.qlora, a.smoke, a.max_rows)
    print(json.dumps({k: v for k, v in res.items() if k != "log_history"}, indent=2))
