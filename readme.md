1. Install dependencies: pip install -r requirements.txt
2. Prepare datasets: run `python data_prep.py --download --outdir data/`
- This script downloads/loads Persona-Chat, EmpatheticDialogues, DailyDialog (for emotion labels), and prepares training splits.
3. Train emotion classifier:
python train_emotion.py --data_dir data/ --output_dir models/emotion_bert
4. Train response generator (persona-aware):
python train_response.py --data_dir data/ --emotion_model models/emotion_bert --output_dir models/resp
5. Run integrated pipeline (inference):
python pipeline.py --persona "optimistic" --model_dir models/resp
6. Evaluate:
python evaluate.py --preds preds.json --refs refs.json