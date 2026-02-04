Email Subject Generation NLP

A transformer-based project to generate personalized email subject lines from email bodies using a fine-tuned T5 model.

Project Overview

This repository contains code for building, training, evaluating, and using a model that automatically generates meaningful and catchy subject lines from email bodies.

The project fine-tunes the T5-small transformer model on the Enron email dataset and evaluates performance using BLEU and ROUGE scores.

Repository Structure

email-subject-generation-nlp/

dataset/

enron_subject_line/

processed/

models/

src/

data_process.py

train_model.py

evaluate_model.py

inference.py

requirements.txt

README.md

What It Does

• Cleans and preprocesses raw .subject files
• Trains a T5 model for email subject generation
• Evaluates model performance using BLEU and ROUGE
• Generates subject lines from new email bodies

How To Run

Data Processing
Run: python src/data_process.py

Training
Run: python src/train_model.py

Evaluation
Run: python src/evaluate_model.py

Inference
Run: python src/inference.py

Installation

Install dependencies using:
pip install -r requirements.txt

Example

Input:
Please find attached the financial projections for next quarter. Let me know your thoughts.

Generated Output:
Next Quarter Projections Review.

Evaluation Metrics

• BLEU Score
• ROUGE-1
• ROUGE-2
• ROUGE-L

Future Improvements

• Upgrade to larger T5 models
• Add personalization features
• Deploy as an API
• Build a simple web interface

Author

Shreyas Kshirsagar