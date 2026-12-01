"""
train.py - LoRA fine-tuning of NLLB-200 (distilled 600M) for Catanduanes Bikol.

One adapter is trained for all six directions:
  English <-> Viracnon, English <-> Pandan, Viracnon <-> Pandan.

What it does (Project Instructions, Phase 2 / Tasks 2.1-2.4):
  2.1  loads facebook/nllb-200-distilled-600M
  2.2  freezes the base model and adds LoRA matrices on q_proj and v_proj
       (r=16, alpha=32, dropout=0.05, lr=3e-4 by default)
  2.3  trains for 20 epochs (allowed: 15-30) with AdamW + linear decay and warmup,
       evaluates on the validation split after EVERY epoch, logs train vs val loss,
       and keeps the checkpoint with the lowest validation loss
  2.4  saves only the small adapter weights (~10 MB) - optionally pushes them to the Hugging Face Hub

Run (Google Colab T4):
  python train.py                               # default settings
  python train.py --epochs 25 --hub_repo USER/bikol-nmt-lora   # also upload the adapter
Outputs:
  outputs/lora-bikol/             adapter_model.safetensors, adapter_config.json, tokenizer files
  results/training_log.csv        epoch, train_loss, val_loss
  results/loss_curve.png          train vs validation loss per epoch
  results/training_summary.json   settings, trainable parameters, best epoch, time
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

import bikol_config as C


def parse_args():
    p = argparse.ArgumentParser(description="LoRA fine-tuning of NLLB-200 for Catanduanes Bikol")
    p.add_argument("--base_model", default=C.BASE_MODEL)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--output_dir", default="outputs/lora-bikol")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--lr", type=float, default=C.LEARNING_RATE)
    p.add_argument("--r", type=int, default=C.LORA_R)
    p.add_argument("--alpha", type=int, default=C.LORA_ALPHA)
    p.add_argument("--dropout", type=float, default=C.LORA_DROPOUT)
    p.add_argument("--batch_size", type=int, default=C.BATCH_SIZE)
    p.add_argument("--warmup_ratio", type=float, default=C.WARMUP_RATIO)
    p.add_argument("--max_length", type=int, default=C.MAX_LENGTH)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--hub_repo", default=None, help="e.g. yourname/bikol-nmt-lora (needs `huggingface-cli login`)")
    p.add_argument("--max_train_rows", type=int, default=None, help="for quick tests only")
    return p.parse_args()


def check_ranges(a):
    """Warn if a setting leaves the ranges in the project instructions."""
    rules = [(8 <= a.r <= 16, "rank r should be 8-16"), (16 <= a.alpha <= 32, "alpha should be 16-32"),
             (abs(a.dropout - 0.05) < 1e-9, "dropout should be 0.05"), (abs(a.lr - 3e-4) < 1e-12, "learning rate should be 3e-4"),
             (15 <= a.epochs <= 30, "epochs should be 15-30")]
    for ok, msg in rules:
        if not ok:
            print(f"WARNING: {msg} (project instructions)")


def load_split(data_dir, split, max_rows=None):
    """Rows of the trilingual corpus that belong to one split (same split for both dialects)."""
    df = pd.read_csv(os.path.join(data_dir, "trilingual.csv"), dtype=str).fillna("")
    df = df[df.split == split].reset_index(drop=True)
    return df.head(max_rows) if max_rows else df


def build_direction_dataset(df, tokenizer, src, tgt, max_length):
    """Tokenize one translation direction with the correct NLLB language tokens."""
    s_col, t_col = C.LANGUAGES[src][2], C.LANGUAGES[tgt][2]
    pairs = df[(df[s_col].str.strip() != "") & (df[t_col].str.strip() != "")]
    tokenizer.src_lang, tokenizer.tgt_lang = C.nllb_code(src), C.nllb_code(tgt)
    enc = tokenizer(list(pairs[s_col]), text_target=list(pairs[t_col]), max_length=max_length, truncation=True)
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": enc["labels"]})


def build_dataset(df, tokenizer, max_length, seed):
    parts = [build_direction_dataset(df, tokenizer, s, t, max_length) for s, t in C.DIRECTIONS]
    return concatenate_datasets(parts).shuffle(seed=seed)


def plot_losses(log_df, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(log_df.epoch, log_df.train_loss, marker="o", label="Training loss")
    ax.plot(log_df.epoch, log_df.val_loss, marker="s", label="Validation loss")
    best = log_df.loc[log_df.val_loss.idxmin()]
    ax.axvline(best.epoch, color="grey", ls="--", lw=1)
    ax.annotate(f"best epoch {int(best.epoch)}", (best.epoch, best.val_loss), textcoords="offset points", xytext=(6, 10), fontsize=9)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss"); ax.set_title("LoRA fine-tuning: training vs validation loss")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    a = parse_args()
    check_ranges(a)
    set_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.output_dir, exist_ok=True); os.makedirs(a.results_dir, exist_ok=True)
    use_gpu = torch.cuda.is_available()
    print("GPU:", torch.cuda.get_device_name(0) if use_gpu else "none (CPU - very slow, use Colab T4)")

    # 2.1 base model
    tokenizer = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.base_model)

    # 2.2 LoRA: base weights frozen, only low-rank matrices on q_proj / v_proj are trained
    lora = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout,
                      target_modules=C.LORA_TARGET_MODULES, bias="none")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")

    train_df = load_split(a.data_dir, "train", a.max_train_rows)
    val_df = load_split(a.data_dir, "val", a.max_train_rows)
    train_ds = build_dataset(train_df, tokenizer, a.max_length, a.seed)
    val_ds = build_dataset(val_df, tokenizer, a.max_length, a.seed)
    print(f"Training examples: {len(train_ds):,} ({len(train_df)} sentences x {len(C.DIRECTIONS)} directions); "
          f"validation examples: {len(val_ds):,}")

    # 2.3 training: AdamW, linear decay with warmup, evaluation every epoch, best checkpoint kept
    args = Seq2SeqTrainingArguments(
        output_dir=os.path.join(os.path.dirname(a.output_dir.rstrip("/")) or ".", "checkpoints"),
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_ratio=a.warmup_ratio,
        weight_decay=0.01,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="epoch",
        fp16=use_gpu,
        seed=a.seed,
        report_to="none",
        label_names=["labels"],
    )
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                             data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, label_pad_token_id=-100),
                             processing_class=tokenizer)
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60

    # training vs validation loss per epoch
    hist = trainer.state.log_history
    tr = {round(h["epoch"]): h["loss"] for h in hist if "loss" in h and "eval_loss" not in h}
    va = {round(h["epoch"]): h["eval_loss"] for h in hist if "eval_loss" in h}
    log_df = pd.DataFrame([{"epoch": e, "train_loss": round(tr[e], 4), "val_loss": round(va[e], 4)} for e in sorted(va) if e in tr])
    log_df.to_csv(os.path.join(a.results_dir, "training_log.csv"), index=False)
    plot_losses(log_df, os.path.join(a.results_dir, "loss_curve.png"))
    best = log_df.loc[log_df.val_loss.idxmin()]

    # 2.4 save only the adapter (the base model is downloaded from the Hub when needed)
    trainer.model.save_pretrained(a.output_dir)
    tokenizer.save_pretrained(a.output_dir)
    size_mb = sum(os.path.getsize(os.path.join(a.output_dir, f)) for f in os.listdir(a.output_dir)
                  if f.startswith("adapter_model")) / 1e6
    summary = {"base_model": a.base_model, "lora_r": a.r, "lora_alpha": a.alpha, "lora_dropout": a.dropout,
               "target_modules": C.LORA_TARGET_MODULES, "learning_rate": a.lr, "optimizer": "AdamW",
               "scheduler": "linear decay with warmup", "warmup_ratio": a.warmup_ratio, "epochs": a.epochs,
               "batch_size": a.batch_size, "seed": a.seed, "directions": [C.direction_name(s, t) for s, t in C.DIRECTIONS],
               "train_examples": len(train_ds), "val_examples": len(val_ds),
               "trainable_params": trainable, "total_params": total, "trainable_percent": round(100 * trainable / total, 3),
               "best_epoch": int(best.epoch), "best_val_loss": float(best.val_loss),
               "final_train_loss": float(log_df.train_loss.iloc[-1]), "adapter_size_mb": round(size_mb, 2),
               "training_minutes": round(minutes, 1), "gpu": torch.cuda.get_device_name(0) if use_gpu else "cpu"}
    with open(os.path.join(a.results_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if a.hub_repo:
        trainer.model.push_to_hub(a.hub_repo, commit_message="LoRA adapter: NLLB-200 600M for Catanduanes Bikol")
        tokenizer.push_to_hub(a.hub_repo)
        print(f"Adapter uploaded: https://huggingface.co/{a.hub_repo}")


if __name__ == "__main__":
    main()
