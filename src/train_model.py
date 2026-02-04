#src/train_model.py
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from transformers import T5Tokenizer, T5ForConditionalGeneration, get_scheduler, AdamW
from tqdm import tqdm
from datetime import datetime
import os
import glob

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Paths
csv_path = "/Users/shreyaskshirsagar/Desktop/PROJECTS/Personalized Email Subject Line Generation/Personalized Email Subject Line Generation /dataset/t5_finetune_emails.csv"
model_dir = "/Users/shreyaskshirsagar/Desktop/PROJECTS/Personalized Email Subject Line Generation/Personalized Email Subject Line Generation /models"
os.makedirs(model_dir, exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv(csv_path)

# Split train/dev (90/10)
train_df = df.sample(frac=0.9, random_state=42)
dev_df = df.drop(train_df.index)

# Tokenizer
tokenizer = T5Tokenizer.from_pretrained("t5-small")

def tokenize_data(texts, labels, max_input_length=512, max_target_length=64):
    labels = [str(label) for label in labels]
    encodings = tokenizer(texts, padding=True, truncation=True, max_length=max_input_length, return_tensors="pt")
    label_encodings = tokenizer(labels, padding=True, truncation=True, max_length=max_target_length, return_tensors="pt")
    return encodings, label_encodings

# Tokenization (Updated to use 'body' and 'subject')
train_texts = train_df["email_body"].fillna("").astype(str).tolist()  # Using 'email_body' instead of 'body'
train_labels = train_df["subject_line"].fillna("unknown").astype(str).tolist()  # Using 'subject_line' instead of 'subject'
val_texts = dev_df["email_body"].fillna("").astype(str).tolist()  # Using 'email_body' instead of 'body'
val_labels = dev_df["subject_line"].fillna("unknown").astype(str).tolist()  # Using 'subject_line' instead of 'subject'

train_encodings, train_labels_encodings = tokenize_data(train_texts, train_labels)
val_encodings, val_labels_encodings = tokenize_data(val_texts, val_labels)

# Dataset class
class EmailDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels["input_ids"])

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.labels["input_ids"][idx],
        }

# DataLoaders
batch_size = 8
train_dataset = EmailDataset(train_encodings, train_labels_encodings)
val_dataset = EmailDataset(val_encodings, val_labels_encodings)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)

# Load model
model = T5ForConditionalGeneration.from_pretrained("t5-small")

# Load latest fine-tuned model if exists, prioritizing the new model path
latest_model_path = "/Users/shreyaskshirsagar/Desktop/PROJECTS/Personalized Email Subject Line Generation/Personalized Email Subject Line Generation /models/t5_model_refined_20250408_1423.pth"
if os.path.exists(latest_model_path):
    print(f"Loading latest refined model: {latest_model_path}")
    model.load_state_dict(torch.load(latest_model_path, map_location=device))
else:
    print("No refined model found. Using base T5.")

model.to(device)
model.train()

# Optimizer and scheduler
optimizer = AdamW(model.parameters(), lr=5e-5)
num_training_steps = len(train_loader) * 3  # 3 epochs
lr_scheduler = get_scheduler("linear", optimizer=optimizer, num_warmup_steps=0, num_training_steps=num_training_steps)

# Training loop
num_epochs = 3
for epoch in range(num_epochs):
    total_loss = 0
    model.train()

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} Training"):
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1} Avg Training Loss: {avg_loss:.4f}")

# Save model
timestamp = datetime.now().strftime("%Y%m%d_%H%M")
save_path = os.path.join(model_dir, f"t5_model_refined_{timestamp}.pth")
torch.save(model.state_dict(), save_path)
print(f"Model saved to {save_path}")

# Validation loss
model.eval()
val_loss = 0.0
with torch.no_grad():
    for batch in val_loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        val_loss += outputs.loss.item()

val_loss /= len(val_loader)
print(f"Validation Loss: {val_loss:.4f}")
