"""
Sentinel engine: toxicity scoring, word-level explanations, and moderation decisions.

- Scoring: fine-tuned DistilBERT (sentinel_model/), six Jigsaw labels. Long texts are scored in
  overlapping 128-token windows and each label keeps its highest window score.
  If the model is missing, a small keyword scorer keeps the API working (and says so in `engine_used`).
- Explanations: occlusion. Each word is removed in turn and the drop in the score of the
  top category is that word's contribution. This is computed from the model itself.
- Decisions: per-category thresholds from the policy, blocklist / allowlist, then
  ALLOW / FLAG_FOR_REVIEW / QUARANTINE / BLOCK.
- Rewrites: a few phrase rules; a suggestion is only returned if the model scores it as safe.
"""

import math
import os
import re
import time
from typing import Any, Dict, List, Optional

import vector_store
from policy import LABELS, resolve_policy

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from scoring import chunked_probs
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MAX_EXPLAIN_WORDS = 60     # occlusion runs one forward pass per word; longer texts skip explanations
MIN_LOGIT_EFFECT = 0.5     # if no single word moves the logit this much, nothing is highlighted
QUARANTINE_SCORE = 0.85    # flagged and at least this confident -> quarantine
SEVERE_QUARANTINE_SCORE = 0.70  # lower bar for severe categories; below it they go to human review
SEVERE_LABELS = ("threat", "identity_hate", "severe_toxic")
# ponytail: pronoun check, not real target detection; upgrade to a model if allowlists need more nuance
SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself|u|ur|youre|you're)\b", re.IGNORECASE)

# Keyword scorer, used only when the trained model is not available
FALLBACK_LEXICON = {
    "kill": ("threat", 0.9), "murder": ("threat", 0.9), "shoot": ("threat", 0.9), "hurt": ("threat", 0.6),
    "idiot": ("insult", 0.85), "moron": ("insult", 0.85), "stupid": ("insult", 0.75), "loser": ("insult", 0.75),
    "pathetic": ("insult", 0.7), "worthless": ("insult", 0.75), "trash": ("insult", 0.6), "scum": ("insult", 0.85),
    "fuck": ("obscene", 0.9), "fucking": ("obscene", 0.8), "shit": ("obscene", 0.75), "bitch": ("obscene", 0.9),
    "asshole": ("obscene", 0.9), "bastard": ("obscene", 0.85), "hate": ("toxic", 0.6),
}

REWRITE_RULES = [
    (r"\b(you are|you're|ur)\s+(a|an|the)?\s*(\w+\s+)?(idiot|moron|stupid|dumb|fool|loser|clown)\b", "I disagree with you"),
    (r"\b(shut up|stop talking|get lost)\b", "please let me finish"),
    (r"\b(this is|it's|that's|thats)\s+(bullshit|crap|garbage|trash)\b", "I have serious concerns about this"),
    (r"\bi hate (you|this)\b", "I'm really frustrated with \\1"),
    (r"\b(you suck|you're useless|you are useless|you are worthless)\b", "this needs a lot of improvement"),
    (r"\bnobody cares\b", "this may not be the priority right now"),
    (r"\b(fuck off|piss off)\b", "please give me some space"),
    (r"\b(what the fuck|wtf)\b", "I'm confused by this"),
    (r"\b(fucking|fuckin|freaking)\s+", ""),
]


def _whole_word(phrase: str) -> re.Pattern:
    return re.compile(r"(?<!\w)" + re.escape(phrase.strip()) + r"(?!\w)", re.IGNORECASE)


class SentinelEngine:
    def __init__(self, model_dir: str = "sentinel_model"):
        self.model_dir = model_dir
        self.tokenizer = None
        self.model = None
        self.labels = list(LABELS)
        self.engine_type = "Keyword fallback (model not found)"
        self._load()

    def _load(self):
        if not (HAS_TORCH and os.path.isdir(self.model_dir)):
            print("[Sentinel Engine] Model not found — using keyword fallback")
            return
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_dir).eval()
            labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
            if sorted(labels) != sorted(LABELS):
                raise ValueError(f"model labels {labels} do not match {LABELS} — retrain with train_transformer.py")
            self.tokenizer, self.model, self.labels = tokenizer, model, labels
            self.engine_type = "DistilBERT (fine-tuned on Jigsaw)"
            print(f"[Sentinel Engine] Loaded model from '{self.model_dir}/'")
        except Exception as e:
            print(f"[Sentinel Engine] Could not load model ({e}) — using keyword fallback")

    # ── Scoring ──────────────────────────────────────────────────────────────
    def _raw_probs(self, texts: List[str]) -> List[Dict[str, float]]:
        if self.model is None:
            return [self._keyword_scores(t) for t in texts]
        with torch.no_grad():
            probs = chunked_probs(self.model, self.tokenizer, texts).tolist()
        return [dict(zip(self.labels, row)) for row in probs]

    def score_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """Probability per label for each text."""
        return [{label: round(p, 4) for label, p in row.items()} for row in self._raw_probs(texts)]

    def _keyword_scores(self, text: str) -> Dict[str, float]:
        scores = {label: 0.02 for label in LABELS}
        for word in re.findall(r"\w+", text.lower()):
            if word in FALLBACK_LEXICON:
                label, weight = FALLBACK_LEXICON[word]
                scores[label] = max(scores[label], weight)
                scores["toxic"] = max(scores["toxic"], weight)
        return scores

    # ── Explanations (occlusion) ─────────────────────────────────────────────
    def explain(self, text: str, label: str, base: float) -> List[Dict[str, Any]]:
        """
        Occlusion on the logit scale: removing a word changes logit(p) of `label` by `delta`.
        Logits are used because near-certain predictions (p≈0.99) barely move in probability
        when one of several insults is removed, but they still move in logit space.
        `weight` is delta relative to the most influential word (1.0 = the strongest).
        """
        tokens = [{"text": m.group(), "start": m.start(), "end": m.end()} for m in re.finditer(r"\w+|[^\w\s]", text)]
        words = [i for i, t in enumerate(tokens) if re.match(r"\w", t["text"])]

        def logit(p: float) -> float:
            p = min(max(p, 1e-6), 1 - 1e-6)
            return math.log(p / (1 - p))

        deltas, after = {}, {}
        if 0 < len(words) <= MAX_EXPLAIN_WORDS and base >= 0.2:
            base_logit = logit(self._raw_probs([text])[0][label])
            variants = [text[:tokens[i]["start"]] + text[tokens[i]["end"]:] for i in words]
            for i, probs in zip(words, self._raw_probs(variants)):
                deltas[i] = base_logit - logit(probs[label])
                after[i] = probs[label]
        strongest = max([d for d in deltas.values() if d > 0], default=0.0)
        scale = strongest if strongest >= MIN_LOGIT_EFFECT else float("inf")

        out = []
        for i, tok in enumerate(tokens):
            w = round(deltas.get(i, 0.0) / scale, 3)
            severity = ("critical" if w >= 0.6 else "high" if w >= 0.3 else "moderate" if w >= 0.12 else
                        "positive" if w <= -0.12 else "neutral")
            name = label.replace("_", " ")
            reason = (f"Without this word, {name} drops from {base:.0%} to {after[i]:.0%}" if w >= 0.12 else
                      f"Without this word, {name} rises from {base:.0%} to {after[i]:.0%}" if w <= -0.12 else
                      "Little effect")
            out.append({**tok, "score": max(0.0, w), "weight": w, "severity": severity,
                        "flagged": w >= 0.3, "categories": [label] if w >= 0.12 else [], "reason": reason})
        return out

    # ── Rewrite ──────────────────────────────────────────────────────────────
    def reformulate_text(self, text: str) -> str:
        """Rule-based softening. Returns '' when no rule applies or the result is still toxic."""
        rewritten = text
        for pattern, replacement in REWRITE_RULES:
            rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)
        rewritten = re.sub(r"\s+([,.?!:;])", r"\1", re.sub(r"\s+", " ", rewritten)).strip()
        if not rewritten or rewritten.lower() == text.strip().lower():
            return ""
        rewritten = rewritten[0].upper() + rewritten[1:]
        if max(self.score_batch([rewritten])[0].values()) >= 0.5:
            return ""
        return rewritten

    # ── Full analysis ────────────────────────────────────────────────────────
    def predict(self, text: str, custom_policy: Optional[Dict[str, Any]] = None, detailed: bool = True) -> Dict[str, Any]:
        start = time.time()
        text = (text or "").strip()
        policy = custom_policy or resolve_policy()
        thresholds = policy["category_thresholds"]

        if not text:
            return {"text": "", "is_toxic": False, "overall_score": 0.0, "severity": "safe",
                    "categories": {l: 0.0 for l in LABELS}, "flagged_categories": [], "top_category": None,
                    "tokens": [], "flagged_spans": [], "suggested_rewrite": "", "recommended_action": "ALLOW",
                    "action_reason": "Empty text.", "engine_used": self.engine_type, "latency_ms": 0.0}

        # Allowlisted phrases are ignored for scoring; blocklisted phrases always block
        scoring_text, allowed_hits = text, []
        for phrase in policy.get("allowlist", []):
            if phrase.strip() and _whole_word(phrase).search(scoring_text):
                stripped = _whole_word(phrase).sub(" ", scoring_text)
                # Deleting the phrase can turn "kill the boss of your family" into harmless-looking text,
                # so if the rest addresses a person, keep the phrase and score everything.
                if SECOND_PERSON.search(stripped):
                    continue
                allowed_hits.append(phrase)
                scoring_text = stripped
        scoring_text = re.sub(r"\s+", " ", scoring_text).strip()
        blocked_hits = [p for p in policy.get("blocklist", []) if p.strip() and _whole_word(p).search(text)]

        categories = self.score_batch([scoring_text])[0] if scoring_text else {l: 0.0 for l in LABELS}
        categories = {l: categories[l] for l in LABELS}
        top_category = max(categories, key=categories.get)
        overall = categories[top_category]
        flagged = [l for l in LABELS if categories[l] >= thresholds[l]]

        if blocked_hits:
            action, reason = "BLOCK", f"Contains blocked phrase: “{blocked_hits[0]}”."
        elif (policy.get("auto_quarantine_threats", True)
              and (severe := [l for l in SEVERE_LABELS if l in flagged and categories[l] >= SEVERE_QUARANTINE_SCORE])):
            action, reason = "QUARANTINE", f"{severe[0].replace('_', ' ').capitalize()} detected ({categories[severe[0]]:.0%})."
        elif flagged and overall >= QUARANTINE_SCORE:
            action, reason = "QUARANTINE", f"Very likely {top_category.replace('_', ' ')} ({overall:.0%})."
        elif flagged:
            names = ", ".join(l.replace("_", " ") for l in flagged)
            action, reason = "FLAG_FOR_REVIEW", f"Above the policy threshold for {names}. Sent to the review queue."
        else:
            action, reason = "ALLOW", "Below every policy threshold."
        if allowed_hits and action == "ALLOW":
            reason += f" Allowlisted phrase ignored: “{allowed_hits[0]}”."

        is_toxic = action != "ALLOW"
        severity = ("critical" if overall >= 0.85 else "high" if overall >= 0.65 else
                    "moderate" if overall >= 0.45 else "low" if overall >= 0.25 else "safe")

        result = {
            "text": text,
            "is_toxic": is_toxic,
            "overall_score": round(overall, 4),
            "severity": severity,
            "categories": categories,
            "flagged_categories": flagged,
            "top_category": top_category,
            "tokens": [],
            "flagged_spans": [],
            "suggested_rewrite": "",
            "recommended_action": action,
            "action_reason": reason,
            "engine_used": self.engine_type,
        }

        if detailed:
            result["tokens"] = self.explain(text, top_category, overall)
            result["flagged_spans"] = [
                {"phrase": t["text"], "start": t["start"], "end": t["end"], "weight": t["weight"],
                 "categories": t["categories"], "reason": t["reason"]}
                for t in result["tokens"] if t["flagged"]
            ]
            if is_toxic:
                result["suggested_rewrite"] = self.reformulate_text(text)
                result["similar_cases"] = vector_store.search(text, k=3)

        result["latency_ms"] = round((time.time() - start) * 1000, 2)
        return result

    def predict_batch(self, texts: List[str], custom_policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        # ponytail: one forward pass per row; batch the scoring if 500-row uploads feel slow
        results = [self.predict(t, custom_policy, detailed=False) for t in texts]
        total = len(results)
        toxic = sum(r["is_toxic"] for r in results)
        actions = {"ALLOW": 0, "FLAG_FOR_REVIEW": 0, "QUARANTINE": 0, "BLOCK": 0}
        for r in results:
            actions[r["recommended_action"]] += 1
        return {
            "total_scanned": total,
            "toxic_count": toxic,
            "clean_count": total - toxic,
            "toxicity_rate_pct": round(toxic / total * 100, 1) if total else 0.0,
            "avg_toxicity_score": round(sum(r["overall_score"] for r in results) / total, 4) if total else 0.0,
            "action_breakdown": actions,
            "items": results,
        }


engine = SentinelEngine()
