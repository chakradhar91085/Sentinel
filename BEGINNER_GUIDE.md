# Beginner's Guide: Sentinel Toxicity Moderation System

This detailed guide explains the **Sentinel Toxicity Detection & Moderation System** project in simple language so you can understand its machine learning pipeline, backend API, and premium frontend layout.

---

## 💡 1. What This Project Is

Sentinel is a **real-time content moderation platform** powered by artificial intelligence. 

It reads text inputs (such as blog comments, forum posts, or chat messages) and immediately determines whether they are toxic, insulting, or abusive. It displays these statistics on a modern web dashboard.

---

## ❓ 2. The Problem It Solves

As online communities grow, moderating comments for toxicity becomes a massive bottleneck. Human moderators can become overwhelmed, and simple "bad word filters" are easily bypassed by substituting characters (like `f*ck`) or writing passive-aggressive sarcasm.

**Sentinel solves this by understanding contextual meaning:**
* Instead of looking up keywords, it uses a deep learning **Transformer** network that understands sentence syntax, context, and semantics.
* It can accurately identify toxic intent even when no explicit profanities are used.

---

## 🏗️ 3. Project Architecture & Tech Stack

Here is how the project repository is laid out:

```
Sentinel – AI-Powered Toxicity Detection & Moderation System/
├── app.py                  # FastAPI server hosting endpoints & frontend assets
├── train_transformer.py    # PyTorch training script fine-tuning DistilBERT
├── train.py                # Legacy TF-IDF baseline training script
├── predict.py              # CLI testing tool for running predictions
├── sentinel_model/         # Folder containing the fine-tuned PyTorch model
├── requirements.txt        # Python library requirements
├── Dockerfile              # Docker container configuration
└── frontend/               # User interface files:
    ├── index.html          # HTML5 layout (warm editorial design)
    ├── style.css           # Glassmorphism terracotta visual styling
    └── script.js           # Real-time API query and gauge rendering logic
```

### The Three Core Layers

1. **The Machine Learning Model (DistilBERT):**
   Fine-tuned inside `train_transformer.py` using PyTorch and the Hugging Face library. It trains on the famous *Jigsaw Toxic Comment Dataset*. Because deep learning model training is highly complex, the script runs via **CUDA** in WSL2 to utilize your dedicated **NVIDIA RTX 5060** hardware acceleration.
2. **The REST API (FastAPI):**
   Located in `app.py`. This script spins up a high-performance web server that loads the model from `sentinel_model/` and exposes a `/predict` JSON endpoint. When you type in the UI, the browser sends the text here to get toxicity probabilities.
3. **The Glassmorphism Dashboard (Frontend):**
   Located in `frontend/`. Features an elegant editorial style featuring a terracotta theme, smooth transitions, and an animated arc gauge showing the exact toxicity severity percentage.

---

## 🚀 4. How to Run & Moderated Comments

### Setup and Running
1. Open your terminal in the Sentinel directory:
   ```powershell
   cd "c:\Projects\Sentinel – AI-Powered Toxicity Detection & Moderation System"
   ```
2. Run the FastAPI application:
   ```powershell
   python app.py
   ```
3. Open your browser and navigate to:
   ```text
   http://localhost:8000
   ```

### Training the Transformer Model Further
If you want to re-train or fine-tune the model on new data, execute the training script inside your **WSL2** environment to ensure PyTorch leverages your RTX 5060 GPU:
```bash
python train_transformer.py
```

---

## 🧠 5. Key Machine Learning Terms Made Simple

* **Transformer:** A type of neural network architecture that excels at natural language processing by looking at words in relation to all other words in a sentence, rather than in isolation.
* **DistilBERT:** A compacted, faster version of Google's famous BERT model. It is 40% smaller and 60% faster while retaining 97% of BERT's language understanding capabilities.
* **Inference:** The process of using a trained machine learning model to make predictions on new, unseen data (e.g. classifying a newly typed comment).
