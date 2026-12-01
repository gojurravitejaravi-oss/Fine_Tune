from transformers import pipeline

classifier = pipeline("sentiment-analysis", model="./my-sentiment-model-v2", tokenizer="./my-sentiment-model-v2")

def predict(text):
    result = classifier(text)[0]
    label = "POSITIVE" if result['label'] == "LABEL_1" else "NEGATIVE"
    return f"{label} - {result['score']*100:.1f}% sure"

print(predict("This movie was amazing!"))
