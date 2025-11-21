import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AutoModelForSeq2SeqLM
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------- EMOTION MODEL --------
emotion_model_path = "content/roberta_emotion_model/checkpoint-14542"
emotion_tokenizer = AutoTokenizer.from_pretrained(emotion_model_path)
emotion_model = AutoModelForSequenceClassification.from_pretrained(emotion_model_path).to(device)
emotion_model.eval()


def predict_emotion(text):
    inputs = emotion_tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        logits = emotion_model(**inputs).logits
    label_id = logits.argmax().item()
    return emotion_model.config.id2label[label_id]


# -------- RESPONSE MODEL (T5) --------
response_model_path = "response_model/checkpoint-48477"   # ROOT, NOT CHECKPOINT
resp_tokenizer = AutoTokenizer.from_pretrained(response_model_path, use_fast=False)
resp_model = AutoModelForSeq2SeqLM.from_pretrained(response_model_path).to(device)
resp_model.eval()


def generate_response(user_text, emotion):
    # IMPORTANT — Your model was NOT trained with emotion prefix
    prompt = user_text.strip()

    inputs = resp_tokenizer(prompt, return_tensors="pt", truncation=True).to(device)

    with torch.no_grad():
        ids = resp_model.generate(
            **inputs,
            max_length=80,
            num_beams=5,
            no_repeat_ngram_size=2
        )

    return resp_tokenizer.decode(ids[0], skip_special_tokens=True)
