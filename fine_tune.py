import os

import streamlit as st
from transformers import pipeline

# Public model used until your own fine-tuned model is on Hugging Face
FALLBACK = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

st.set_page_config(page_title="Movie Sentiment Analyzer", page_icon="🎬")
st.title("🎬 Movie Sentiment Analyzer")


def get_model_id():
    """Set MODEL_ID (Streamlit secret or environment variable) to use your own model."""
    if os.getenv("MODEL_ID"):
        return os.getenv("MODEL_ID")
    try:
        return st.secrets["MODEL_ID"]
    except (KeyError, FileNotFoundError):
        pass
    if os.path.isdir("my-sentiment-model-v2"):
        return "./my-sentiment-model-v2"
    return FALLBACK


@st.cache_resource(show_spinner="Loading model (slow only the first time)...")
def load_classifier(model_id):
    return pipeline("sentiment-analysis", model=model_id)


model_id = get_model_id()
if model_id == FALLBACK:
    st.caption("Model: public DistilBERT trained on SST-2 (not the author's fine-tuned model).")
else:
    st.caption(f"Model: {model_id}")

try:
    classifier = load_classifier(model_id)
except Exception as error:
    st.error(f"Could not load the model '{model_id}'. {error}")
    st.stop()

text = st.text_area("Write a movie review", "This movie was amazing!")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter a review.")
        st.stop()
    result = classifier(text, truncation=True, max_length=512)[0]
    positive = result["label"].upper() in ("POSITIVE", "LABEL_1")
    message = f"{'POSITIVE' if positive else 'NEGATIVE'}: model score {result['score'] * 100:.1f}%"
    if positive:
        st.success(message)
    else:
        st.error(message)
