#src/inference.py
import os
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from string import capwords

# Define the path to the fine-tuned model
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.abspath(os.path.join(CURRENT_DIR, "../models/t5_model_refined_20250406_1207.pth"))

# Check if the model file exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

# Load tokenizer with new behavior (legacy=False) and model
tokenizer = T5Tokenizer.from_pretrained("t5-small", legacy=False)
model = T5ForConditionalGeneration.from_pretrained("t5-small")

# Load fine-tuned weights
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

def generate_subject_line(email_body: str) -> str:
    """
    Generates a subject line for a given email body using refined prompt and decoding.
    """
    # Clean input
    email_body = email_body.strip().replace("\n", " ")

    # More controlled prompt to prevent over-generation
    prompt = f"Write a short, catchy email subject line: {email_body}"

    # Tokenize input
    input_ids = tokenizer.encode(prompt, return_tensors="pt", truncation=True, max_length=512)

    # Generate subject line using sampling strategy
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

    # Decode and post-process
    subject_line = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    # Remove redundant tokens like "Email:", etc.
    if subject_line.lower().startswith("email:"):
        subject_line = subject_line[6:].strip()

    # Capitalize properly
    subject_line = capwords(subject_line)

    # Add punctuation if missing
    if not subject_line.endswith((".", "!", "?")):
        subject_line += "."

    return subject_line
