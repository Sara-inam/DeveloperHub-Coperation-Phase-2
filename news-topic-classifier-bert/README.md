# News Topic Classifier Using BERT

## Objective

Fine-tune BERT to classify news headlines into topic categories.

## Dataset

AG News Dataset from Hugging Face.

## Categories

1. World
2. Sports
3. Business
4. Sci/Tech

## Features

- Tokenization using BERT Tokenizer
- Text preprocessing
- Fine-tuning bert-base-uncased
- Accuracy Evaluation
- F1 Score Evaluation
- Classification Report
- Streamlit Deployment
- Live Prediction

## Technologies

- Python
- PyTorch
- Transformers
- Hugging Face Datasets
- Streamlit
- Scikit-Learn

## Installation

pip install -r requirements.txt

## Train

python src/train.py

## Evaluate

python src/evaluate_model.py

## Run App

streamlit run app.py

## Results

Metrics:
- Accuracy
- F1 Score
- Classification Report