"""Supervised fine-tuning (SFT) of a small causal LM with LoRA / QLoRA:
review -> JSON {sentiment, issues, reply}.

Optionally *distils* Gemini: the free API labels reviews once (teacher), a 0.5B model learns
to reproduce them (student) and then runs locally for free.

    python -m ecomai.finetune.sft_generator --base Qwen/Qwen2.5-0.5B-Instruct --teacher gemini --rows 800
    python -m ecomai.finetune.sft_generator --smoke          # tiny offline GPT-2, CPU, ~1 min

Key details: prompt tokens are masked with -100 so loss is computed only on the response;
LoRA targets all linear layers; evaluation = JSON validity + sentiment accuracy on held-out reviews.
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
from torch.utils.data import Dataset

from ecomai.core.config import get_settings
from ecomai.finetune.dataset import instruction_dataset


class SFTDataset(Dataset):
    def __init__(self, rows: list[dict], tok, max_len: int = 192) -> None:
        self.items = []
        for r in rows:
            p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
            a = tok(r["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            ids = (p + a)[:max_len]
            labels = ([-100] * len(p) + a)[:max_len]  # learn the answer, not the prompt
            pad = max_len - len(ids)
            self.items.append({"input_ids": ids + [tok.pad_token_id] * pad,
                               "attention_mask": [1] * len(ids) + [0] * pad,
                               "labels": labels + [-100] * pad})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        return {k: torch.tensor(v) for k, v in self.items[i].items()}


def load_backbone(base: str, smoke: bool, qlora: bool, texts: list[str]):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if smoke:
        from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

        tk = Tokenizer(models.BPE(unk_token="<unk>"))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        tk.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=1500, special_tokens=["<pad>", "<unk>", "<eos>"]))
        tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>")
        cfg = GPT2Config(vocab_size=tok.vocab_size, n_positions=256, n_embd=96, n_layer=2, n_head=2,
                         bos_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.pad_token_id)
        return tok, GPT2LMHeadModel(cfg)
    tok = AutoTokenizer.from_pretrained(base)
    tok.pad_token = tok.pad_token or tok.eos_token
    kwargs: dict = {"torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32}
    if qlora:
        from transformers import BitsAndBytesConfig

        kwargs.update(device_map="auto", quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16))
    return tok, AutoModelForCausalLM.from_pretrained(base, **kwargs)


@torch.no_grad()
def generate(model, tok, prompt: str, max_new_tokens: int = 96) -> str:
    model.eval()
    x = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    out = model.generate(**x, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                         eos_token_id=tok.eos_token_id)
    return tok.decode(out[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def evaluate(model, tok, rows: list[dict]) -> dict:
    valid = correct = 0
    samples = []
    for r in rows:
        pred = generate(model, tok, r["prompt"])
        gold = json.loads(r["response"])
        try:
            obj = json.loads(pred)
            valid += 1
            correct += obj.get("sentiment") == gold["sentiment"]
        except json.JSONDecodeError:
            obj = None
        if len(samples) < 3:
            samples.append({"prompt": r["prompt"][-120:], "prediction": pred[:200], "gold": gold})
    n = max(len(rows), 1)
    return {"json_valid_rate": round(valid / n, 3), "sentiment_accuracy": round(correct / n, 3), "samples": samples}


def main(base: str, rows: int, epochs: float, r: int, qlora: bool, smoke: bool, teacher: str, n_eval: int) -> dict:
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    data = instruction_dataset(max_rows=rows, teacher=teacher)
    if smoke and len(data) < 200:  # synthetic reviews are templated; replicate for a meaningful run
        data = (data * (200 // max(len(data), 1) + 1))[:400]
    random.Random(42).shuffle(data)
    split = int(len(data) * 0.9)
    train, test = data[:split], data[split:][:n_eval]
    tok, model = load_backbone(base, smoke, qlora, [d["prompt"] + d["response"] for d in data])
    if qlora:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=2 * r,
                                             lora_dropout=0.05, target_modules="all-linear"))
    trainable, total = model.get_nb_trainable_parameters()
    before = evaluate(model, tok, test)

    out_dir = get_settings().artifacts_dir / "finetune" / ("smoke_sft" if smoke else base.split("/")[-1] + "-sft")
    args = TrainingArguments(output_dir=str(out_dir / "checkpoints"), num_train_epochs=epochs,
                             learning_rate=2e-3 if smoke else 2e-4, per_device_train_batch_size=8,
                             gradient_accumulation_steps=2, lr_scheduler_type="cosine", warmup_steps=5,
                             logging_steps=10, save_strategy="no", report_to=[], seed=42,
                             use_cpu=not torch.cuda.is_available())
    t0 = time.perf_counter()
    trainer = Trainer(model=model, args=args, train_dataset=SFTDataset(train, tok))
    trainer.train()
    after = evaluate(model, tok, test)
    model.save_pretrained(out_dir / "adapter")
    tok.save_pretrained(out_dir / "adapter")
    result = {"base_model": "tiny-gpt2 (smoke)" if smoke else base, "teacher": teacher,
              "method": "QLoRA" if qlora else "LoRA", "trainable_params": trainable, "total_params": total,
              "trainable_pct": round(100 * trainable / total, 3), "train_rows": len(train),
              "train_seconds": round(time.perf_counter() - t0, 1), "before": before, "after": after,
              "final_train_loss": next((h["train_loss"] for h in reversed(trainer.state.log_history)
                                        if "train_loss" in h), None)}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--rows", type=int, default=800)
    ap.add_argument("--epochs", type=float, default=None, help="default 2 (20 with --smoke)")
    ap.add_argument("--rank", type=int, default=None, help="default 16 (32 with --smoke)")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--teacher", choices=["rules", "gemini"], default="rules")
    ap.add_argument("--n-eval", type=int, default=30)
    a = ap.parse_args()
    epochs = a.epochs or (20 if a.smoke else 2)
    rank = a.rank or (32 if a.smoke else 16)
    res = main(a.base, a.rows, epochs, rank, a.qlora, a.smoke, a.teacher, a.n_eval)
    print(json.dumps(res, indent=2)[:3000])
