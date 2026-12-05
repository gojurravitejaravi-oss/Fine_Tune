"""Fine-tune DistilBERT on IMDB and upload it to Hugging Face. Run on a Google Colab GPU.

pip install -q transformers datasets accelerate
huggingface-cli login      # or: from huggingface_hub import login; login()
"""
import numpy as np
from datasets import load_dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

HUB_ID = "YOUR-HF-USERNAME/imdb-distilbert"  # change this
BASE = "distilbert-base-uncased"

data = load_dataset("stanfordnlp/imdb")
split = data["train"].train_test_split(test_size=0.1, seed=42)
tokenizer = AutoTokenizer.from_pretrained(BASE)


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)


train = split["train"].map(tokenize, batched=True)
valid = split["test"].map(tokenize, batched=True)
test = data["test"].map(tokenize, batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=2,
    id2label={0: "NEGATIVE", 1: "POSITIVE"}, label2id={"NEGATIVE": 0, "POSITIVE": 1})


def accuracy(prediction):
    logits, labels = prediction
    return {"accuracy": float((np.argmax(logits, axis=1) == labels).mean())}


trainer = Trainer(
    model=model,
    args=TrainingArguments("out", num_train_epochs=2, learning_rate=2e-5,
                           per_device_train_batch_size=16, per_device_eval_batch_size=32,
                           report_to="none"),
    train_dataset=train, eval_dataset=valid,
    data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=accuracy)
trainer.train()
print("Validation:", trainer.evaluate())
print("Test:", trainer.evaluate(test, metric_key_prefix="test"))
model.push_to_hub(HUB_ID)
tokenizer.push_to_hub(HUB_ID)
