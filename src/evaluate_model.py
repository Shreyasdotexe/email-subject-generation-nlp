#src/evaluate_model.py
import torch
import pandas as pd
import evaluate
from transformers import T5Tokenizer, T5ForConditionalGeneration
from tqdm import tqdm

# Paths
MODEL_PATH = "../models/t5_model_refined_20250406_1207.pth"
CSV_PATH = "../dataset/processed/test_clean.csv"

# Load test data
df = pd.read_csv(CSV_PATH)
df = df[['email_body', 'subject']].dropna()

# Load tokenizer and model
tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

# Load evaluation metrics
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")

generated = []
references = []

print("Evaluating...")

for _, row in tqdm(df.iterrows(), total=len(df)):
    input_text = "generate subject line: " + str(row['email_body'])
    input_ids = tokenizer.encode(input_text, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        output_ids = model.generate(input_ids, max_length=20, num_beams=5, early_stopping=True)
    
    pred = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    target = str(row['subject'])

    generated.append(pred)
    references.append([target])  # BLEU expects list of references per prediction

# Compute BLEU and ROUGE
bleu_score = bleu.compute(predictions=generated, references=references)
rouge_score = rouge.compute(predictions=generated, references=[ref[0] for ref in references], use_stemmer=True)

print("\nEvaluation Results:")
print("BLEU Score:", bleu_score['bleu'])
print("ROUGE-1:", rouge_score["rouge1"])
print("ROUGE-2:", rouge_score["rouge2"])
print("ROUGE-L:", rouge_score["rougeL"])
