import json
from datasets import load_dataset
from transformers import (
    RobertaTokenizerFast,
    RobertaForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import numpy as np
import torch

print("📥 Loading dataset...")
dataset = load_dataset("csv", data_files="empatheticDialogues.csv")

print(dataset)
print("Columns:", dataset["train"].column_names)
remove_cols = [c for c in dataset.column_names if c.startswith("Unnamed")]
dataset = dataset.remove_columns(remove_cols)

print("🔍 Extracting emotion labels...")

clean_emotions = [e for e in dataset["emotion"] if e not in [None, "", "nan", "NaN"]]
unique_emotions = sorted(list(set(clean_emotions)))
label2id = {e:i for i, e in enumerate(unique_emotions)}
id2label = {i:e for e, i in label2id.items()}
def add_labels(batch):
    batch["labels"] = [label2id[e] for e in batch["emotion"]]
    return batch

dataset = dataset.map(add_labels, batched=True)
dataset = dataset.train_test_split(test_size=0.1, seed=42)


tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")


def preprocess_function(batch):
    # Tokenize the text column
    tokens = tokenizer(
        batch["empathetic_dialogues"],
        truncation=True,
        padding="max_length",
        max_length=128,
    )

    # Add labels
    tokens["labels"] = batch["labels"]

    return tokens


print("🔄 Tokenizing dataset...")
tokenized_dataset = dataset.map(preprocess_function, batched=True)

# REMOVE old columns so Trainer only sees tokenized inputs
tokenized_dataset = tokenized_dataset.remove_columns(
    [col for col in dataset["train"].column_names if col != "label"]
)

print("Tokenized columns:", tokenized_dataset["train"].column_names)


print("🤖 Loading model...")
model = RobertaForSequenceClassification.from_pretrained(
    "roberta-base",
    num_labels=len(set(dataset["train"]["labels"])),
)


training_args = TrainingArguments(
    output_dir="./emotion_roberta",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=50,
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["train"],   # optional
    tokenizer=tokenizer,
)

print("\n🚀 Training emotion classifier...")
trainer.train()

print("\n🎉 Training complete!")
