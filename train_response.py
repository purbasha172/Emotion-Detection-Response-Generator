# train_response.py


import pandas as pd
from datasets import Dataset
from transformers import T5Tokenizer, T5ForConditionalGeneration, Trainer, TrainingArguments, DataCollatorForSeq2Seq


df = pd.read_csv("/content/drive/MyDrive/empatheticDialogues.csv")

print("Original columns:", df.columns)

df = df[["empathetic_dialogues", "labels"]]

# Drop empty rows
df = df.dropna(subset=["empathetic_dialogues", "labels"])

# Extract only Customer text (before "Agent:")
def extract_customer(text):
    if "Customer" in text:
        text = text.split("Agent")[0]
    return text.replace("Customer :", "").strip()

df["input_text"] = df["empathetic_dialogues"].apply(extract_customer)
df["target_text"] = df["labels"].astype(str).fillna("")

df = df[["input_text", "target_text"]]

print(df.head())

# Convert to HF dataset
dataset = Dataset.from_pandas(df)


MODEL = "t5-small"

tokenizer = T5Tokenizer.from_pretrained(MODEL)
model = T5ForConditionalGeneration.from_pretrained(MODEL)


def preprocess(batch):
    inputs = tokenizer(
        batch["input_text"],
        padding="max_length",
        truncation=True,
        max_length=128,
    )
    labels = tokenizer(
        batch["target_text"],
        padding="max_length",
        truncation=True,
        max_length=64,
    )
    inputs["labels"] = labels["input_ids"]
    return inputs

encoded_dataset = dataset.map(preprocess, batched=True)


training_args = TrainingArguments(
    output_dir="response_model",
    per_device_train_batch_size=4,
    num_train_epochs=3,
    logging_steps=50,
    save_steps=500,
    save_total_limit=2,
    learning_rate=3e-4,
    weight_decay=0.01,
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()

model.save_pretrained("response_model")
tokenizer.save_pretrained("response_model")

print("🎉 Training completed and model saved!")
