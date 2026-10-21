---
title: Sentinel AI Content Moderation Suite
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# 🛡️ Sentinel — Enterprise AI Content Safety & Moderation Intelligence Suite

**Sentinel** is an enterprise-grade AI content safety and toxicity intelligence platform. It provides real-time multi-label toxicity classification, Explainable AI (XAI) token heatmaps, automated tone reformulation, live community stream moderation, bulk dataset ingestion, and a Human-in-the-Loop (HITL) moderation queue.

---

## 🌟 Key Capabilities

* 🔍 **Studio & XAI Scanner**: Multi-label toxicity detection across 7 harm categories (`toxic`, `severe_toxic`, `hate_speech`, `insult`, `threat`, `obscene`, `harassment`) with interactive token-level explainability heatmaps and hover contribution weights.
* ✍️ **AI Tone Reformulator ("Polisher")**: Automatically detects aggressive or toxic remarks and generates constructive, polite, civil alternatives in real-time.
* 📡 **Live Stream Simulator**: Simulates high-throughput live social chat feeds (YouTube, Twitch, Discord) with instant automated actions (`ALLOW`, `FLAG_FOR_REVIEW`, `QUARANTINE`, `BLOCK`). Includes a *Toxic Surge / Raid* test trigger.
* 📊 **Bulk Dataset Ingestion (CSV / JSON)**: Drag-and-drop dataset ingestion with progress tracking, filterable risk tables, and 1-click CSV audit report exports.
* 🛡️ **Human-in-the-Loop (HITL) Review Queue**: Adjudication inbox for flagged content where safety teams can Approve, Quarantine, Ban, or Escalate items with audit logs.
* ⚙️ **Configurable Policy & Rules Engine**: Customizable sensitivity thresholds per category, preset selector (*Standard Social*, *Enterprise Workplace*, *Gaming / Esports*, *K-12 Child Safe*), and custom keyword blocklists & allowlists.
* 💻 **Developer Hub & API Playground**: Live code generator for cURL, Python, JavaScript, and Go, plus Discord/Slack auto-moderation webhook blueprints.

---

## 🚀 Instant Cloud Deployment (Free & Easy)

### Option 1: Deploy to Hugging Face Spaces (Recommended — 100% Free)
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose a Space name (e.g., `sentinel-moderation`).
3. Select **Docker** as the Space SDK (Blank).
4. Connect your GitHub repository (`chakradhar91085/Sentinel`) or push this code to the Space's Git remote.
5. Hugging Face Spaces will automatically build the `Dockerfile` and launch your live web app at `https://huggingface.co/spaces/YOUR_USERNAME/sentinel-moderation`!

### Option 2: Deploy to Render.com (1-Click)
1. Sign up / log in to [render.com](https://render.com).
2. Click **New +** -> **Web Service**.
3. Connect your repository (`chakradhar91085/Sentinel`).
4. Set:
   * **Runtime**: `Python 3` or `Docker`
   * **Build Command**: `pip install -r requirements.txt`
   * **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Click **Create Web Service**.

### Option 3: Deploy to Railway / Fly.io / Heroku
The included `Procfile` and `Dockerfile` are pre-configured for automated dynamic `$PORT` binding on Railway and Fly.io.

---

## 💻 Local Development Setup

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/chakradhar91085/Sentinel.git
cd Sentinel
pip install -r requirements.txt
```

### 2. Launch the Application
```bash
uvicorn app:app --reload --port 8000
```
Open your browser at [http://127.0.0.1:8000](http://127.0.0.1:8000).

### 3. Interactive API Documentation
Visit [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for Swagger OpenAPI documentation.

---

## 📡 API Reference

### `POST /api/predict`
Analyzes text for toxicity with token-level explainability and suggested rewrites.
```json
{
  "text": "You are the biggest idiot on this team."
}
```
**Response:**
```json
{
  "text": "You are the biggest idiot on this team.",
  "is_toxic": true,
  "overall_score": 0.82,
  "severity": "critical",
  "recommended_action": "QUARANTINE",
  "action_reason": "High toxicity or threat detected. Immediate quarantine required.",
  "categories": {
    "toxic": 0.82,
    "severe_toxic": 0.0,
    "hate_speech": 0.0,
    "insult": 0.80,
    "threat": 0.0,
    "obscene": 0.0,
    "harassment": 0.41
  },
  "tokens": [
    { "text": "You", "score": 0.0, "severity": "neutral" },
    { "text": "idiot", "score": 0.80, "severity": "critical", "reason": "High toxicity indicator for toxic, insult" }
  ],
  "suggested_rewrite": "I respectfully disagree with your perspective on this team."
}
```

### `POST /api/predict_batch`
Scan multiple comments in parallel with summary distributions.

### `POST /api/rewrite`
Direct endpoint for AI tone reformulation and politeness checking.

### `GET /api/similar?text=...&k=3` · `POST /api/similar`
Returns the `k` most similar past cases (see below). `POST` takes `{"text": "...", "k": 3}`.

---

## 🔎 Similar past cases (vector search)

Flagged comments are matched against past cases so a moderator can see how similar content was labeled before.

* **Index:** a local [FAISS](https://github.com/facebookresearch/faiss) `IndexFlatIP` stored in `sentinel_index/` (`index.faiss` + `meta.json`). No external vector database.
* **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, normalized, so inner product = cosine similarity.
* **Seed data:** `python build_index.py` embeds 1,000 toxic and 1,000 clean Jigsaw comments (`random_state=42`) with their Jigsaw labels.
* **Learns from reviewers:** every decision in the moderator queue (`/api/queue/action`) is added to the index, so it becomes a searchable past case.
* **Where it shows up:** `/api/predict` adds a `similar_cases` field (top 3) when a comment is flagged; the moderator queue shows them under each item; `/api/similar` exposes the search directly.
* **Optional:** if `faiss-cpu` / `sentence-transformers` are not installed or the index has not been built, search returns `[]` and everything else works as before.

```bash
python build_index.py                     # build the index once
python -m pytest test_vector_store.py -q  # run the tests
```

---

## 🛡️ License
MIT License. Built for Trust & Safety engineers, online communities, and content platforms.
