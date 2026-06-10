from datasets import load_dataset
from transformers import BertTokenizer, BertForSequenceClassification, Trainer
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

dataset = load_dataset("ag_news")

tokenizer = BertTokenizer.from_pretrained("./model")

def tokenize(examples):
    return tokenizer(examples["text"], truncation=True, padding=True)

dataset = dataset.map(tokenize, batched=True)

model = BertForSequenceClassification.from_pretrained("./model")

trainer = Trainer(
    model=model,
    tokenizer=tokenizer
)

preds_output = trainer.predict(dataset["test"])

preds = np.argmax(preds_output.predictions, axis=1)
labels = preds_output.label_ids

print("Accuracy:", accuracy_score(labels, preds))
print("F1:", f1_score(labels, preds, average="weighted"))
print(classification_report(labels, preds))