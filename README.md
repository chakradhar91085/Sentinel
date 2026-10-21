# 🛡️ Sentinel — Toxicity Detection & Moderation

Sentinel scores a comment for six kinds of toxicity with a fine-tuned **DistilBERT** model, shows **which words drove the score**, and turns the scores into a moderation decision — allow, send to a human, quarantine or block — using a policy you can tune. Flagged comments go to a review queue, and every reviewer decision becomes a searchable **similar past case** (FAISS vector search).

![Sentinel console](docs/console-analyze.png)

---

## Results

Measured on **15,958 Jigsaw comments the model never saw** (natural class mix: ~10% toxic, 0.3% threats). Per-category thresholds were tuned on a separate validation split. Full report: [`reports/eval_report.md`](reports/eval_report.md).

| Category | Precision | Recall | F1 | ROC-AUC | Baseline F1 (TF-IDF + LR) |
|---|---|---|---|---|---|
| toxic | 0.822 | 0.833 | **0.827** | 0.986 | 0.793 |
| severe toxic | 0.505 | 0.653 | **0.569** | 0.988 | 0.505 |
| obscene | 0.789 | 0.888 | **0.836** | 0.994 | 0.804 |
| threat | 0.493 | 0.755 | **0.597** | 0.991 | 0.492 |
| insult | 0.749 | 0.815 | **0.780** | 0.988 | 0.728 |
| identity hate | 0.512 | 0.559 | **0.534** | 0.988 | 0.411 |
| **macro** | | | **0.691** | **0.989** | 0.622 |

- **+0.07 macro F1** over a TF-IDF + logistic regression baseline trained and tuned on the same split; the biggest gains are on the rare classes (identity hate +0.12, threat +0.11).
- **Latency:** ~20 ms per comment on CPU, ~8 ms on an RTX 5060 (model forward pass).

### Identity-term bias, measured and reduced

Models trained on Jigsaw are known to treat identity words as toxic. A probe of neutral sentences ("I am a ___ person.") showed exactly that. Adding ~1.7k identity-neutral sentences to the training split — counterfactual augmentation ([Dixon et al., 2018](https://dl.acm.org/doi/10.1145/3278721.3278729)), with different wording from the probe so the test stays fair — fixed most of it **without lowering F1** (macro F1 0.691 before and after):

| Term | Mean "toxic" score before | After |
|---|---|---|
| gay | 0.824 | **0.035** |
| black | 0.677 | **0.141** |
| transgender | 0.584 | **0.003** |
| lesbian | 0.504 | **0.004** |
| blind | 0.452 | **0.010** |
| disabled | 0.310 | **0.002** |

![Model report page](docs/console-model.png)

---

## How it works

```mermaid
flowchart LR
    A[Comment] --> B[Policy: remove<br/>'ignore' phrases]
    B --> C[DistilBERT<br/>6 sigmoid outputs]
    C --> D{Per-category<br/>thresholds}
    D -->|none reached| E[ALLOW]
    D -->|reached| F[FLAG_FOR_REVIEW]
    D -->|threat / hate / severe,<br/>or ≥ 85%| G[QUARANTINE]
    A -->|blocked phrase| H[BLOCK]
    C --> I[Occlusion:<br/>re-score without each word]
    F & G --> Q[Review queue]
    Q -->|moderator decision| V[(FAISS index<br/>MiniLM embeddings)]
    V -->|similar past cases| F & G
```

| Piece | What it does |
|---|---|
| **Model** | `distilbert-base-uncased`, fully fine-tuned for multi-label classification on the [Jigsaw Toxic Comment](https://huggingface.co/datasets/tasksource/jigsaw_toxicity) dataset (159k comments, 80/10/10 split). Rare labels are up-weighted in the loss (`pos_weight = √(neg/pos)`) instead of discarding clean data. 2 epochs, mixed precision, 12 minutes on an RTX 5060. |
| **Explanations** | Occlusion: each word is removed in turn and the comment is re-scored in one batch. A word's importance is how much the logit of the top category drops (logits, because a 99% prediction barely moves in probability when one of several insults is removed). |
| **Decisions** | Each category has its own threshold. Threats, identity hate and severe toxicity are quarantined immediately; other flags go to human review unless the model is ≥ 85% sure. Always-block phrases block outright; "ignore" phrases (e.g. *kill the boss* in a gaming chat) are removed before scoring, so the rest of the comment is still checked. |
| **Policies** | Four presets — Standard (validation-tuned thresholds), Workplace, Gaming, Child Safe — derived from the tuned thresholds. The console keeps your policy in the browser and sends it with each request, so visitors never change each other's settings. |
| **Similar past cases** | `all-MiniLM-L6-v2` sentence embeddings in a local FAISS `IndexFlatIP` (cosine similarity). Seeded with 2,000 short Jigsaw comments; every reviewer decision is added (re-deciding the same text updates it instead of duplicating it). |
| **Softer version** | A few phrase rules ("you are an idiot" → "I disagree with you"). A suggestion is only shown if the model scores it below 50% — otherwise none is shown. |

---

## The console

| Tab | Use it to |
|---|---|
| **Analyze** | Score one comment: decision and reason, the six scores against your thresholds, highlighted words, similar past cases. |
| **Review queue** | Decide on flagged / quarantined comments (allow, quarantine, block). Decisions feed the similar-cases index. |
| **Bulk scan** | Upload a CSV or JSON file (up to 500 rows) and download the results. |
| **Live demo** | Watch a simulated chat get moderated message by message. |
| **Settings** | Pick a preset, adjust thresholds per category, edit block / ignore lists. |
| **Model** | The test-set metrics, baseline comparison and bias check above, read from `reports/eval_results.json`. |

## API

Interactive docs at `/docs`.

| Endpoint | |
|---|---|
| `POST /api/predict` | `{"text", "preset"?, "policy"?}` → decision, reason, per-category scores, flagged categories, word explanations, softer version, similar cases |
| `POST /api/predict_batch` | `{"texts": [...], "preset"?, "policy"?}` → per-item decisions + totals (no explanations) |
| `GET/POST /api/similar` | `text`, `k` → nearest past cases with similarity |
| `GET /api/queue` · `POST /api/queue/action` | Review queue and decisions (`ALLOW`, `QUARANTINE`, `BLOCK`) |
| `GET /api/policy` | Presets and their thresholds |
| `GET /api/model` | Evaluation results |

```bash
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" \
  -d '{"text": "Kill the boss in the final round!", "preset": "gaming"}'
```

---

## Run it

```bash
pip install -r requirements-dev.txt
python train_transformer.py   # ~12 min on a GPU; writes sentinel_model/ + thresholds.json
python evaluate.py            # writes reports/eval_report.md and eval_results.json
python build_index.py         # builds sentinel_index/ for similar past cases (~1 min)
uvicorn app:app --port 8000   # open http://localhost:8000
python -m pytest -q           # 12 tests: decision rules, explanations, vector search, queue flow
```

The trained model and index are not in git (268 MB). Without them the API still runs, on a small keyword fallback that reports itself as such in `engine_used`.

## Limitations

- **Domain:** Jigsaw is Wikipedia talk-page comments. Gaming chat, slang and sarcasm differ; thresholds may need tuning per community.
- **Profanity reads as toxic.** "This is fucking awesome" scores high on *obscene* — correct per Jigsaw's labels, but not always what a community wants (the Gaming preset raises that threshold).
- **Negative but harmless sentences** like "I hate Mondays" still score high on *toxic*.
- **Identity bias is reduced, not gone** — "black" still averages 0.14 on neutral sentences.
- **Rare categories are harder:** threat (49 test examples) and identity hate (118) have F1 around 0.55–0.6.
- The review queue is in memory and shared by all visitors of a running instance (demo scope). English only.

## Project structure

```
app.py                FastAPI app + static console
engine.py             scoring, occlusion explanations, decisions, rewrites
policy.py             presets and per-request policy resolution
vector_store.py       FAISS similar-case search
train_transformer.py  fine-tuning (with identity augmentation)
evaluate.py           test metrics, baseline, bias probe, latency
build_index.py        seed the FAISS index from Jigsaw
predict.py            command-line scoring
frontend/             landing page + console (vanilla HTML/CSS/JS)
reports/              evaluation results
test_*.py             tests
```

## License

MIT
