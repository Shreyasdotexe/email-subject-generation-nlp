#src/data_process.py
import os
import pandas as pd
import re

# Base dataset path (absolute path recommended for debugging)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "../dataset/enron_subject_line")
OUTPUT_PATH = os.path.join(BASE_DIR, "../dataset/processed")

# Ensure output directory exists
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Function to extract fields from .subject files
def extract_email_components(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Extract subject
    subject_match = re.search(r"@subject\s*(.*)", content)
    subject = subject_match.group(1).strip() if subject_match else ""

    # Extract annotations (@ann0, @ann1, etc.)
    annotations = re.findall(r"@ann\d+\s*(.*)", content)

    # Extract email body (everything before @subject)
    body = content.split("@subject")[0].strip()
    
    return body, subject, annotations

# Process all .subject files
def process_dataset(split):
    folder_path = os.path.join(DATASET_PATH, split)

    if not os.path.exists(folder_path):
        print(f"Warning: {folder_path} does not exist. Skipping {split} set.")
        return

    data = []

    for filename in os.listdir(folder_path):
        if filename.endswith(".subject"):
            file_path = os.path.join(folder_path, filename)
            body, subject, annotations = extract_email_components(file_path)
            
            # Append to dataset
            data.append({
                "filename": filename,
                "email_body": body,
                "subject": subject,
                "annotations": "; ".join(annotations)  # Convert list to string
            })

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Save as CSV
    output_file = os.path.join(OUTPUT_PATH, f"{split}_clean.csv")
    df.to_csv(output_file, index=False, encoding="utf-8")
    print(f"Processed {split} set → {output_file}")

# Run preprocessing for all splits
for split in ["dev", "test", "train"]:
    process_dataset(split)
