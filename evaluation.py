# evaluation.py

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, T5Tokenizer, T5ForConditionalGeneration
import evaluate
from datasets import load_dataset

device = "cuda" if torch.cuda.is_available() else "cpu"

emotion_model_path = "/content/drive/MyDrive/roberta_emotion_model/checkpoint-14542"
response_model_path = "/content/drive/MyDrive/checkpoint-48477"


print("Loading Emotion Classifier...")

emotion_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
emotion_model = AutoModelForSequenceClassification.from_pretrained(emotion_model_path)
emotion_model.to(device).eval()


def evaluate_emotion_model(csv_path):
    print("\n=== Emotion Model Evaluation ===")

    ds = load_dataset("csv", data_files=csv_path)["train"]

    # Columns: Situation, emotion
    if "Situation" not in ds.column_names or "emotion" not in ds.column_names:
        raise ValueError("CSV must contain 'Situation' and 'emotion' columns.")

    ds = ds.rename_column("Situation", "text")
    ds = ds.filter(lambda x: x["emotion"] not in ["", None])

    labels = sorted(list(set(ds["emotion"])))
    label2id = {l: i for i, l in enumerate(labels)}
    ds = ds.map(lambda x: {"label": label2id[x["emotion"]]})

    y_true, y_pred = [], []

    for sample in ds:
        enc = emotion_tokenizer(sample["text"], return_tensors="pt",
                                truncation=True, padding=True).to(device)
        with torch.no_grad():
            logits = emotion_model(**enc).logits
        pred = torch.argmax(logits, dim=-1).item()

        y_true.append(sample["label"])
        y_pred.append(pred)

    print("\n📊 Classification Report")
    print(classification_report(y_true, y_pred, target_names=labels))

    acc = accuracy_score(y_true, y_pred)
    print(f"🔥 Accuracy: {acc:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(14, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title("Emotion Classification Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.show()



print("Loading Response Generator...")

response_tokenizer = T5Tokenizer.from_pretrained(response_model_path)
response_model = T5ForConditionalGeneration.from_pretrained(response_model_path)
response_model.to(device).eval()


def evaluate_response_model(csv_path):
    print("\n=== Response Model Evaluation ===")

    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    ds = load_dataset("csv", data_files=csv_path)["train"]

    # Columns: empathetic_dialogues (input), labels (target)
    if "empathetic_dialogues" not in ds.column_names or "labels" not in ds.column_names:
        raise ValueError("CSV must contain columns: empathetic_dialogues, labels")

    ds = ds.rename_column("empathetic_dialogues", "input")
    ds = ds.rename_column("labels", "target")

    preds = []
    refs = []

    # evaluate on first 200
    for sample in ds.select(range(min(200, len(ds)))):

        user_input = str(sample["input"])
        true_target = str(sample["target"])

        prompt = f"User: {user_input}\nResponse:"
        enc = response_tokenizer(prompt, return_tensors="pt",
                                 truncation=True).to(device)

        with torch.no_grad():
            out = response_model.generate(
                **enc,
                max_length=80,
                num_beams=4,
                no_repeat_ngram_size=2
            )

        gen_text = response_tokenizer.decode(out[0], skip_special_tokens=True)

        # STORE CLEAN STRINGS
        preds.append(gen_text.strip())
        refs.append(true_target.strip())

    # BLEU expects: predictions=["sentence"], references=[["sentence"]]
    bleu_score = bleu.compute(
        predictions=preds,
        references=[[r] for r in refs]
    )
    print(f"\n🔵 BLEU Score: {bleu_score['bleu']:.4f}")

    # ROUGE expects lists of full strings
    rouge_score = rouge.compute(predictions=preds, references=refs)
    print(f"🔴 ROUGE-L: {rouge_score['rougeL']}")

    # Perplexity
    perplexities = []
    for text in preds:
        enc = response_tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            loss = response_model(**enc, labels=enc["input_ids"]).loss
        perplexities.append(torch.exp(loss).item())

    print(f"🟢 Perplexity: {np.mean(perplexities):.2f}")




if __name__ == "__main__":
    print("\n=== Running Evaluation ===")
    evaluate_emotion_model("/content/drive/MyDrive/empatheticDialogues.csv")
    evaluate_response_model("/content/drive/MyDrive/empatheticDialogues.csv")
    print("\n✅ Evaluation Completed Successfully!")
