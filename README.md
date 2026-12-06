# 🎬 Movie Sentiment Analyzer

A Streamlit app that labels a movie review as positive or negative using DistilBERT.

🔗 **Live Demo:** [Vercel](https://fine-tune-tan.vercel.app/) · [Streamlit](https://finetune-ezf5y6v93nayxjyxlpsxds.streamlit.app/)

## ✨ Features
- Type a review and get a Positive or Negative label with a model score
- Use your own Hugging Face model through the `MODEL_ID` setting

## 🧠 Model
The app uses `MODEL_ID` if set, or a local `my-sentiment-model-v2` folder. Otherwise it uses the public
[DistilBERT SST-2 model](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english),
which is **not** trained by this project.

`train.py` is a script to fine-tune DistilBERT on IMDB and upload the result to Hugging Face.

## 🛠️ Tech Stack
Python · Streamlit · Hugging Face Transformers · PyTorch

## 📁 Files
| File | Description |
|---|---|
| `fine_tune.py` | Streamlit app |
| `train.py` | Fine-tuning script |
| `requirements.txt` | Dependencies |

## 🚀 Run Locally
```bash
git clone https://github.com/gojurravitejaravi-oss/Fine_Tune.git
cd Fine_Tune
pip install -r requirements.txt
streamlit run fine_tune.py
```

## ⚠️ Limitations
- English text only, positive or negative only
- Long reviews are cut to 512 tokens
- A model score is not accuracy

## 👤 Author
[gojurravitejaravi-oss](https://github.com/gojurravitejaravi-oss)
