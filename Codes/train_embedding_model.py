import math
import os

import pandas as pd
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.evaluation import TranslationEvaluator
from sentence_transformers.losses import MultipleNegativesSymmetricRankingLoss
from sentence_transformers.training_args import BatchSamplers
from transformers import EarlyStoppingCallback

DATA = "Data/jnaneshvari-embedding-dataset.csv"
OUT = "Trained_Models/bge-m3-marathi"
BATCH_SIZE = 32
EPOCHS = 10          # upper limit; early stopping usually ends sooner
EVALS_PER_EPOCH = 4
PATIENCE = 4         # stop after this many val checks without improvement

os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA)
print(f"[DATA] loaded rows: {len(df)}")
df = df.dropna(subset=["english", "marathi_source", "split"])
print(f"[DATA] rows after dropping missing values: {len(df)}")

df["marathi_source"] = df["marathi_source"].str.replace(
    r"॥\s*[०-९0-9]+\s*॥", "॥", regex=True).str.strip()
df["english"] = df["english"].str.replace(
    r"\s*[0-9]+\s*$", "", regex=True).str.strip()

split = df["split"].str.strip().str.lower()


def pairs(name):
    part = df[split == name]
    return Dataset.from_dict({
        "anchor": part["english"].astype(str).tolist(),
        "positive": part["marathi_source"].astype(str).tolist(),
    })


def evaluator(data, name):
    data = data.shuffle(seed=42).select(range(min(len(data), 5000)))
    return TranslationEvaluator(
        data["anchor"], data["positive"], name=name, batch_size=BATCH_SIZE
    )


train_ds, val_ds, test_ds = pairs("train"), pairs("val"), pairs("test")

print(f"[DATA] split counts: {split.value_counts().to_dict()}")
for col in ["english", "marathi_source"]:
    words = df[col].astype(str).str.split().str.len()
    print(f"[DATA] {col} words: mean={words.mean():.1f} "
          f"p95={words.quantile(0.95):.0f} max={words.max()}")
for i in range(min(3, len(train_ds))):
    print(f"[SAMPLE] {train_ds[i]}")
train_pairs = set(zip(train_ds["anchor"], train_ds["positive"]))
for name, data in [("val", val_ds), ("test", test_ds)]:
    overlap = sum(p in train_pairs for p in zip(data["anchor"], data["positive"]))
    print(f"[CHECK] {name} pairs also in train: {overlap}")

model = SentenceTransformer("sanganaka/bge-m3-sanskritFT")
model.max_seq_length = 256

use_cuda = torch.cuda.is_available()
bf16 = use_cuda and torch.cuda.is_bf16_supported()

steps_per_epoch = math.ceil(len(train_ds) / BATCH_SIZE)
eval_steps = max(1, steps_per_epoch // EVALS_PER_EPOCH)

args = SentenceTransformerTrainingArguments(
    output_dir=OUT,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=1e-5,
    warmup_steps=steps_per_epoch // 2,
    weight_decay=0.01,
    bf16=bf16,
    fp16=use_cuda and not bf16,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    eval_strategy="steps",
    eval_steps=eval_steps,
    save_strategy="steps",
    save_steps=eval_steps,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="val_mean_accuracy",
    greater_is_better=True,
    logging_steps=max(1, eval_steps // 5),
    logging_first_step=True,
    report_to="tensorboard",
)

print(f"[SETUP] device={model.device} bf16={bf16} batch_size={BATCH_SIZE} "
      f"epochs={EPOCHS} max_steps={steps_per_epoch * EPOCHS} eval_every={eval_steps}")

val_eval = evaluator(val_ds, "val")
print(f"[BASELINE] val before training: {val_eval(model)}")

trainer = SentenceTransformerTrainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,  # gives val loss alongside val accuracy
    loss=MultipleNegativesSymmetricRankingLoss(model),
    evaluator=val_eval,
    callbacks=[EarlyStoppingCallback(
        early_stopping_patience=PATIENCE,
        early_stopping_threshold=0.001,
    )],
)
result = trainer.train()

print(f"[TRAIN] metrics: {result.metrics}")
print(f"[TRAIN] stopped at step {trainer.state.global_step} "
      f"(epoch {trainer.state.epoch:.2f})")
print(f"[TRAIN] best checkpoint: {trainer.state.best_model_checkpoint}")
print(f"[TRAIN] best val accuracy: {trainer.state.best_metric}")
pd.DataFrame(trainer.state.log_history).to_csv(f"{OUT}/training_log.csv", index=False)
print(f"[SAVE] loss and val history: {OUT}/training_log.csv")

model.save_pretrained(f"{OUT}/final")
print(f"[SAVE] model: {OUT}/final")
print(f"[TEST] final results: {evaluator(test_ds, 'test')(model)}")