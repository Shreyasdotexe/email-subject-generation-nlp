#src/accuracy.py
import os
import csv
import torch
import numpy as np
from transformers import T5Tokenizer, T5ForConditionalGeneration
from sentence_transformers import SentenceTransformer
from string import capwords
from sklearn.metrics import precision_score, accuracy_score

# ------------------------- Load  fine-tuned model -------------------------
MODEL_PATH = "../models/t5_model_refined_20250406_1207.pth"

tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)
model = T5ForConditionalGeneration.from_pretrained("t5-small")
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

def generate_subject_line(email_body: str) -> str:
    email_body = email_body.strip().replace("\n", " ")
    prompt = f"Write a short, catchy email subject line: {email_body}"
    input_ids = tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_length=20,
            do_sample=True,
            top_p=0.9,
            temperature=0.8,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
        )
    subject_line = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    if subject_line.lower().startswith("email:"):
        subject_line = subject_line[6:].strip()
    subject_line = capwords(subject_line)
    if not subject_line.endswith((".", "!", "?")):
        subject_line += "."
    return subject_line

# ------------------------- Sample test data -------------------------
test_data = [
    {
        "email_body": "Hey [Name],\n\nWe’ve rolled out our biggest update yet!\nYou can now automate workflows, integrate with Slack, and track analytics — all in one place.\n\nUpgrade today and make work... actually work!",
        "expected_subject": "Upgrade Today!"
    },
    {
        "email_body": "Hi [Name],\n\nOur new AI editor writes 3x faster and sounds more human.\nGive it a spin — we think you'll love it.\n\nFirst draft, done in seconds.",
        "expected_subject": "Give It A Spin."
    },
    {
        "email_body": "Hey [Name],\n\nFlash Sale ends in 6 hours!\nGet 30% off sitewide — including our newest arrivals.\n\nDon’t miss out!",
        "expected_subject": "Get 30% Off Sitewide — Including Our New Arrivals!"
    },
    {
        "email_body": "Hi [Name],\n\nMeet your new go-to sneakers 👟\nComfortable, stylish, and sustainable — just dropped.\n\nShop the new collection now.",
        "expected_subject": "Shop Your New Collection."
    },
    {
        "email_body": "Hello [Name],\n\nYour April spending report is ready.\nSee where your money went — and how to save more next month.\n\nLog in to view insights.",
        "expected_subject": "Save More."
    }
]

# ------------------------- Generate CSV -------------------------
csv_path = "generated_subjectlines.csv"
with open(csv_path, mode="w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=["email_body", "expected_subject", "generated_subject"])
    writer.writeheader()
    for item in test_data:
        gen_subject = generate_subject_line(item["email_body"])
        writer.writerow({
            "email_body": item["email_body"],
            "expected_subject": item["expected_subject"],
            "generated_subject": gen_subject
        })

print(f" CSV saved as '{csv_path}'")

# ------------------------- Evaluate with Sentence-BERT -------------------------
print("\n Running Semantic Evaluation...\n")

model_name = "all-MiniLM-L6-v2"
sbert = SentenceTransformer(model_name)

expected = []
predicted = []

with open(csv_path, mode="r") as file:
    reader = csv.DictReader(file)
    for row in reader:
        expected.append(row["expected_subject"])
        predicted.append(row["generated_subject"])

expected_emb = sbert.encode(expected, convert_to_tensor=True)
predicted_emb = sbert.encode(predicted, convert_to_tensor=True)

cosine_similarities = torch.nn.functional.cosine_similarity(expected_emb, predicted_emb)

# Precision & Accuracy with threshold
threshold = 0.75
predicted_labels = (cosine_similarities >= threshold).int().numpy()
true_labels = np.ones(len(predicted_labels))  # All are relevant

precision = precision_score(true_labels, predicted_labels)
accuracy = accuracy_score(true_labels, predicted_labels)

print(f" Precision: {precision:.4f}")
print(f" Accuracy:  {accuracy:.4f}")
