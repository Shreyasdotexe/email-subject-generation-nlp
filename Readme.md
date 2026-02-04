# Email Subject Generation using T5

A transformer-based NLP project that generates personalized and meaningful email subject lines from email bodies using a fine-tuned T5 model.

---

## Overview

This project builds, trains, and evaluates a sequence-to-sequence transformer model for automatic email subject line generation.

The model is fine-tuned on the **Enron email dataset** using the **T5-small** architecture and evaluated using **BLEU** and **ROUGE** metrics.

---

## Features

- Data preprocessing for raw `.subject` files  
- Fine-tuning of T5-small for text generation  
- Model evaluation using BLEU and ROUGE  
- Inference pipeline for generating subject lines from new emails  

---
## Project Structure

```
email-subject-generation-nlp/
│
├── dataset/              # Raw and processed datasets (ignored in Git)
├── models/               # Trained model checkpoints (ignored in Git)
├── notebooks/            # EDA and experimentation notebooks
├── src/                  # Core source code
│   ├── data_process.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── inference.py
│
├── requirements.txt
└── README.md
```


## Installation

Clone the repository:
git clone https://github.com/Shreyasdotexe/email-subject-generation-nlp.git

cd email-subject-generation-nlp


Install dependencies:



pip install -r requirements.txt


---

## How to Run

### 1️⃣ Data Processing


python src/data_process.py


### 2️⃣ Training


python src/train_model.py


### 3️⃣ Evaluation


python src/evaluate_model.py


### 4️⃣ Inference


python src/inference.py


---

## Example

**Input Email Body**

> Please find attached the financial projections for next quarter. Let me know your thoughts.

**Generated Subject Line**

> Next Quarter Projections Review

---

## Evaluation Metrics

- BLEU Score  
- ROUGE-1  
- ROUGE-2  
- ROUGE-L  

---

## Future Improvements

- Upgrade to larger T5 variants  
- Add personalization signals  
- Deploy as an API (FastAPI / Flask)  
- Build a simple web interface  

---

## Author

**Shreyas Kshirsagar**

