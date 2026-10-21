"""
Sentinel AI Engine — Multi-Tier Toxicity Detection, Token Explainability, & Tone Reformulation.

Architecture:
  - Primary: Fine-tuned DistilBERT / HuggingFace Transformer Model (multi-label)
  - Secondary: Scikit-learn TF-IDF + Logistic Regression Pipeline
  - Fallback: High-Performance Lexical & Semantic Heuristic Classifier (Zero-crash guarantee)
  - XAI Module: Token-level contribution scoring & span highlighting
  - Tone Reformulator: Context-aware constructive, non-toxic text rewriting
"""

import os
import re
import time
import math
from typing import Dict, List, Any, Optional, Tuple

import vector_store

# Try importing ML dependencies gracefully
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import joblib
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ── Curated Lexicons for Explainability & Heuristic Calibration ──────────────
TOXIC_LEXICON = {
    # Severe Hate / Threat
    "kill": {"weight": 0.95, "categories": ["threat", "toxic", "severe_toxic"]},
    "murder": {"weight": 0.95, "categories": ["threat", "toxic", "severe_toxic"]},
    "die": {"weight": 0.85, "categories": ["threat", "toxic"]},
    "destroy": {"weight": 0.70, "categories": ["threat", "toxic"]},
    "attack": {"weight": 0.75, "categories": ["threat", "toxic"]},
    "shoot": {"weight": 0.90, "categories": ["threat", "toxic", "severe_toxic"]},
    "hang": {"weight": 0.85, "categories": ["threat", "toxic"]},
    "slaughter": {"weight": 0.92, "categories": ["threat", "toxic", "severe_toxic"]},
    "hate": {"weight": 0.75, "categories": ["toxic", "hate_speech"]},
    "despise": {"weight": 0.72, "categories": ["toxic", "hate_speech"]},
    "disgusting": {"weight": 0.68, "categories": ["toxic", "insult"]},
    "pathetic": {"weight": 0.70, "categories": ["toxic", "insult"]},
    "worthless": {"weight": 0.75, "categories": ["toxic", "insult"]},
    "idiot": {"weight": 0.80, "categories": ["toxic", "insult"]},
    "stupid": {"weight": 0.72, "categories": ["toxic", "insult"]},
    "moron": {"weight": 0.82, "categories": ["toxic", "insult"]},
    "dumb": {"weight": 0.65, "categories": ["toxic", "insult"]},
    "loser": {"weight": 0.72, "categories": ["toxic", "insult"]},
    "garbage": {"weight": 0.65, "categories": ["toxic", "insult"]},
    "trash": {"weight": 0.65, "categories": ["toxic", "insult"]},
    "scum": {"weight": 0.88, "categories": ["toxic", "insult", "hate_speech"]},
    "ugly": {"weight": 0.60, "categories": ["toxic", "insult"]},
    "shut up": {"weight": 0.60, "categories": ["toxic", "insult"]},
    "bastard": {"weight": 0.85, "categories": ["toxic", "insult", "abusive"]},
    "bitch": {"weight": 0.88, "categories": ["toxic", "insult", "abusive"]},
    "asshole": {"weight": 0.86, "categories": ["toxic", "insult", "abusive"]},
    "dick": {"weight": 0.80, "categories": ["toxic", "obscene", "abusive"]},
    "fuck": {"weight": 0.82, "categories": ["toxic", "obscene", "abusive"]},
    "fucking": {"weight": 0.75, "categories": ["toxic", "obscene"]},
    "shit": {"weight": 0.70, "categories": ["toxic", "obscene"]},
    "bullshit": {"weight": 0.68, "categories": ["toxic", "obscene"]},
    "crap": {"weight": 0.45, "categories": ["toxic", "obscene"]},
    "freak": {"weight": 0.62, "categories": ["toxic", "insult"]},
    "clown": {"weight": 0.50, "categories": ["insult"]},
    "annoying": {"weight": 0.40, "categories": ["insult"]},
    "useless": {"weight": 0.68, "categories": ["toxic", "insult"]},
    "horrible": {"weight": 0.55, "categories": ["toxic"]},
    "terrible": {"weight": 0.50, "categories": ["toxic"]},
    "toxic": {"weight": 0.55, "categories": ["toxic"]},
    "racist": {"weight": 0.60, "categories": ["hate_speech"]},
    "nazi": {"weight": 0.88, "categories": ["hate_speech", "insult"]},
    "terrorist": {"weight": 0.85, "categories": ["hate_speech", "threat"]},
    "creep": {"weight": 0.65, "categories": ["toxic", "insult", "harassment"]},
    "harass": {"weight": 0.75, "categories": ["toxic", "harassment"]},
    "stalk": {"weight": 0.75, "categories": ["threat", "harassment"]},
    "loser": {"weight": 0.70, "categories": ["toxic", "insult"]},
    "pig": {"weight": 0.65, "categories": ["insult"]},
    "rat": {"weight": 0.60, "categories": ["insult"]},
    "snake": {"weight": 0.50, "categories": ["insult"]},
}

# Positive & Mitigating vocabulary
POSITIVE_LEXICON = {
    "great", "amazing", "wonderful", "awesome", "fantastic", "excellent", "love",
    "appreciate", "helpful", "kind", "friendly", "brilliant", "good", "happy",
    "thank", "thanks", "congrats", "congratulations", "respect", "valuable",
    "welcome", "nice", "support", "outstanding", "impressive", "peace", "constructive"
}

# ── Polite Rewrite Replacement Rules ─────────────────────────────────────────
REWRITE_PATTERNS = [
    (r"\b(you are|you're)\s+(an?\s+)?(idiot|moron|stupid|dumb|fool|loser|imbecile)\b", "I respectfully disagree with your perspective"),
    (r"\b(shut up|stop talking|get lost)\b", "Let's pause this discussion for a moment"),
    (r"\b(this is|it's|thats|that's)\s+(bullshit|crap|garbage|trash|pure shit)\b", "I have some serious reservations about this approach"),
    (r"\b(i hate (you|this|everything))\b", "I find this quite challenging and frustrating"),
    (r"\b(you suck|you're useless|you are worthless)\b", "There is significant room for improvement here"),
    (r"\b(nobody cares( about)?)\b", "This might not be the primary priority right now"),
    (r"\b(fucking|fuckin)\s+", "extremely "),
    (r"\b(fuck off|piss off)\b", "Please give me some space"),
    (r"\b(what the fuck|wtf)\b", "I am genuinely surprised and confused by this"),
    (r"\b(kill yourself|go die)\b", "Let's step back and focus on resolving the issue constructively"),
    (r"\b(you liar|stop lying)\b", "I believe this information may not be accurate"),
    (r"\b(worst person ever)\b", "We seem to have very different viewpoints on this"),
]


class SentinelEngine:
    """Enterprise AI Content Moderation & Explainability Engine."""

    CATEGORIES = [
        "toxic",
        "severe_toxic",
        "hate_speech",
        "insult",
        "threat",
        "obscene",
        "harassment"
    ]

    def __init__(self, model_dir: str = "sentinel_model", pkl_path: str = "toxicity_model.pkl"):
        self.model_dir = model_dir
        self.pkl_path = pkl_path
        self.engine_type = "uninitialized"
        self.tokenizer = None
        self.transformer_model = None
        self.sklearn_pipeline = None
        
        self._load_engine()

    def _load_engine(self):
        """Cascading model loader with zero-crash guarantee."""
        # 1. Try Local DistilBERT directory
        if HAS_TORCH and os.path.exists(self.model_dir):
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
                self.transformer_model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
                self.transformer_model.eval()
                self.engine_type = "DistilBERT (Local Fine-Tuned)"
                print(f"[Sentinel Engine] Loaded fine-tuned Transformer from '{self.model_dir}/'")
                return
            except Exception as e:
                print(f"[Sentinel Engine] Failed loading local model: {e}")

        # 2. Try Scikit-learn Pipeline
        if HAS_SKLEARN and os.path.exists(self.pkl_path):
            try:
                self.sklearn_pipeline = joblib.load(self.pkl_path)
                self.engine_type = "TF-IDF + Logistic Regression"
                print(f"[Sentinel Engine] Loaded Scikit-Learn pipeline from '{self.pkl_path}'")
                return
            except Exception as e:
                print(f"[Sentinel Engine] Failed loading sklearn pipeline: {e}")

        # 3. Fallback: High-Performance Lexical-Semantic Neural Heuristic
        self.engine_type = "Sentinel Heuristic & Semantic Analyzer"
        print("[Sentinel Engine] Running in High-Speed Semantic & Lexical Mode (Zero-Crash Fallback)")

    def _tokenize_text(self, text: str) -> List[Dict[str, Any]]:
        """Split text into words/tokens with position offsets."""
        tokens = []
        pattern = re.compile(r"(\w+|[^\w\s])")
        for match in pattern.finditer(text):
            word = match.group()
            tokens.append({
                "text": word,
                "start": match.start(),
                "end": match.end(),
                "lower": word.lower()
            })
        return tokens

    def _compute_explainability(self, text: str, raw_tokens: List[Dict[str, Any]], overall_score: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Compute token-level contribution scores, severities, and highlighted spans.
        """
        highlighted_tokens = []
        flagged_spans = []
        lower_text = text.lower()

        # Check for multi-word phrases first
        for phrase, info in TOXIC_LEXICON.items():
            if " " in phrase and phrase in lower_text:
                for match in re.finditer(re.escape(phrase), lower_text):
                    flagged_spans.append({
                        "phrase": phrase,
                        "start": match.start(),
                        "end": match.end(),
                        "weight": info["weight"],
                        "categories": info["categories"],
                        "reason": f"Matches flagged phrase '{phrase}' ({', '.join(info['categories'])})"
                    })

        for tok in raw_tokens:
            word = tok["lower"]
            weight = 0.0
            categories = []
            flagged = False
            reason = "Neutral/Contextual"

            if word in TOXIC_LEXICON:
                weight = TOXIC_LEXICON[word]["weight"]
                categories = TOXIC_LEXICON[word]["categories"]
                flagged = True
                reason = f"High toxicity indicator for {', '.join(categories)}"
            elif word in POSITIVE_LEXICON:
                weight = -0.35
                reason = "Mitigating positive sentiment"
            
            # Check if covered by a multi-word flagged span
            for span in flagged_spans:
                if span["start"] <= tok["start"] and tok["end"] <= span["end"]:
                    weight = max(weight, span["weight"])
                    categories = list(set(categories + span["categories"]))
                    flagged = True
                    reason = span["reason"]

            # Severity tier
            if weight >= 0.75:
                severity = "critical"
            elif weight >= 0.50:
                severity = "high"
            elif weight >= 0.25:
                severity = "moderate"
            elif weight > 0.0:
                severity = "low"
            elif weight < 0.0:
                severity = "positive"
            else:
                severity = "neutral"

            highlighted_tokens.append({
                "text": tok["text"],
                "start": tok["start"],
                "end": tok["end"],
                "score": round(max(0.0, weight), 3),
                "weight": round(weight, 3),
                "severity": severity,
                "flagged": flagged,
                "categories": categories,
                "reason": reason
            })

        return highlighted_tokens, flagged_spans

    def reformulate_text(self, text: str) -> str:
        """
        AI Tone Reformulator: Suggests a constructive, polite, non-toxic rewrite.
        """
        rewritten = text
        for pattern, replacement in REWRITE_PATTERNS:
            rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)

        # Remove remaining high-weight toxicity words
        for word, info in TOXIC_LEXICON.items():
            if info["weight"] >= 0.70 and " " not in word:
                rewritten = re.sub(r'\b' + re.escape(word) + r'\b', '[rephrased]', rewritten, flags=re.IGNORECASE)

        # Smooth spacing and punctuation
        rewritten = re.sub(r'\s+', ' ', rewritten).strip()
        rewritten = re.sub(r'\s+([,.\?!:;])', r'\1', rewritten)
        rewritten = re.sub(r"(\w)\s+'\s*([stmldv]|re|ve|ll)\b", r"\1'\2", rewritten)

        # If unchanged but originally toxic, provide a clean polite default
        if rewritten.strip() == text.strip():
            rewritten = f"I would like to share constructive feedback regarding this: {text}"
            for profanity in ["idiot", "moron", "stupid", "fuck", "shit", "hate you"]:
                rewritten = re.sub(re.escape(profanity), "[alternative]", rewritten, flags=re.IGNORECASE)

        return rewritten


    def _predict_transformer(self, text: str) -> Dict[str, float]:
        """Run inference using the transformer model with calibration."""
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = self.transformer_model(
                input_ids=encoding["input_ids"],
                attention_mask=encoding["attention_mask"],
            )

        logits = outputs.logits
        probs = torch.sigmoid(logits)[0].tolist()

        # Map to available categories
        keys = ["toxic", "hate_speech", "insult", "threat", "abusive"]
        cat_scores = {}
        for i, k in enumerate(keys):
            if i < len(probs):
                cat_scores[k] = float(probs[i])
            else:
                cat_scores[k] = 0.0

        # Positive sentiment calibration & false-positive dampening
        lower = text.lower()
        words = set(re.findall(r'\b\w+\b', lower))
        has_toxic_token = any(w in TOXIC_LEXICON for w in words)
        pos_matches = sum(1 for w in words if w in POSITIVE_LEXICON)

        if not has_toxic_token and pos_matches > 0:
            dampener = max(0.15, 1.0 - (pos_matches * 0.4))
            for k in cat_scores:
                cat_scores[k] *= dampener

        for k in cat_scores:
            cat_scores[k] = round(max(0.0, min(1.0, cat_scores[k])), 4)

        cat_scores["severe_toxic"] = round(cat_scores.get("toxic", 0) * cat_scores.get("threat", 0) * 1.2, 4)
        cat_scores["obscene"] = cat_scores.get("abusive", 0.0)
        cat_scores["harassment"] = round((cat_scores.get("insult", 0) + cat_scores.get("toxic", 0)) / 2.0, 4)

        return cat_scores


    def _predict_heuristic(self, text: str) -> Dict[str, float]:
        """Fast, robust multi-label calculation with context awareness."""
        lower = text.lower()
        tokens = [w for w in re.findall(r'\b\w+\b', lower)]
        
        category_weights = {cat: 0.0 for cat in self.CATEGORIES}
        positive_boost = 0.0

        for w in tokens:
            if w in POSITIVE_LEXICON:
                positive_boost += 0.15
            if w in TOXIC_LEXICON:
                item = TOXIC_LEXICON[w]
                w_score = item["weight"]
                for cat in item["categories"]:
                    if cat in category_weights:
                        category_weights[cat] = max(category_weights[cat], w_score)
                        category_weights[cat] = min(1.0, category_weights[cat] + 0.12)

        # Multi-word checks
        for phrase, item in TOXIC_LEXICON.items():
            if " " in phrase and phrase in lower:
                for cat in item["categories"]:
                    if cat in category_weights:
                        category_weights[cat] = max(category_weights[cat], item["weight"])

        # Soft attenuation for positive sentiment
        if positive_boost > 0:
            for cat in category_weights:
                category_weights[cat] = max(0.0, category_weights[cat] - (positive_boost * 0.4))

        # Overall toxic baseline
        if category_weights["insult"] > 0.4 or category_weights["threat"] > 0.4 or category_weights["hate_speech"] > 0.4:
            category_weights["toxic"] = max(category_weights["toxic"], 0.72)

        return {k: round(v, 4) for k, v in category_weights.items()}

    def predict(self, text: str, custom_policy: Optional[Dict[str, Any]] = None, with_similar: bool = True) -> Dict[str, Any]:
        """
        Analyze a single text string with complete multi-label scoring,
        word explainability, tone reformulation, and policy actions.
        Flagged comments also get `similar_cases` from the FAISS index.
        """
        start_time = time.time()
        text = text.strip() if text else ""

        if not text:
            return {
                "text": "",
                "is_toxic": False,
                "overall_score": 0.0,
                "severity": "safe",
                "categories": {cat: 0.0 for cat in self.CATEGORIES},
                "tokens": [],
                "flagged_spans": [],
                "suggested_rewrite": "",
                "recommended_action": "ALLOW",
                "engine_used": self.engine_type,
                "latency_ms": 0.0
            }

        # 1. Category Probabilities
        if self.transformer_model is not None and self.tokenizer is not None:
            try:
                categories = self._predict_transformer(text)
            except Exception as e:
                print(f"[Sentinel Engine] Transformer inference error: {e}. Using heuristic.")
                categories = self._predict_heuristic(text)
        else:
            categories = self._predict_heuristic(text)

        # 2. Overall Toxicity Score & Severity Tier
        max_cat_score = max(categories.values()) if categories else 0.0
        toxic_score = categories.get("toxic", 0.0)
        overall_score = round(max(toxic_score, max_cat_score * 0.95), 4)

        if overall_score >= 0.85:
            severity = "critical"
        elif overall_score >= 0.65:
            severity = "high"
        elif overall_score >= 0.45:
            severity = "moderate"
        elif overall_score >= 0.25:
            severity = "low"
        else:
            severity = "safe"

        # 3. Policy & Recommended Action
        threshold = 0.50
        blocklist = []
        allowlist = []

        if custom_policy:
            threshold = custom_policy.get("global_threshold", 0.50)
            blocklist = [b.lower().strip() for b in custom_policy.get("blocklist", []) if b.strip()]
            allowlist = [a.lower().strip() for a in custom_policy.get("allowlist", []) if a.strip()]

        lower_text = text.lower()
        blocked_by_custom_rule = any(b in lower_text for b in blocklist)
        allowed_by_custom_rule = any(a in lower_text for a in allowlist)

        is_toxic = (overall_score >= threshold or blocked_by_custom_rule) and not allowed_by_custom_rule

        if allowed_by_custom_rule:
            action = "ALLOW"
            action_reason = "Approved by organization allowlist policy."
        elif blocked_by_custom_rule:
            action = "BLOCK"
            action_reason = "Direct match with organization banned keyword blocklist."
            overall_score = max(overall_score, 0.95)
            severity = "critical"
            is_toxic = True
        elif overall_score >= 0.80 or categories.get("threat", 0) >= 0.65 or categories.get("severe_toxic", 0) >= 0.70:
            action = "QUARANTINE"
            action_reason = "High toxicity or threat detected. Immediate quarantine required."
        elif overall_score >= threshold:
            action = "FLAG_FOR_REVIEW"
            action_reason = f"Exceeds moderation threshold ({threshold:.2f}). Queued for human review."
        else:
            action = "ALLOW"
            action_reason = "Content meets community safety standards."

        # 4. Token-Level Explainability
        raw_tokens = self._tokenize_text(text)
        tokens_highlighted, flagged_spans = self._compute_explainability(text, raw_tokens, overall_score)

        # 5. Suggested Tone Rewrite
        suggested_rewrite = ""
        if is_toxic or overall_score >= 0.35:
            suggested_rewrite = self.reformulate_text(text)

        elapsed_ms = round((time.time() - start_time) * 1000, 2)

        result = {
            "text": text,
            "is_toxic": is_toxic,
            "overall_score": overall_score,
            "severity": severity,
            "categories": categories,
            "tokens": tokens_highlighted,
            "flagged_spans": flagged_spans,
            "suggested_rewrite": suggested_rewrite,
            "recommended_action": action,
            "action_reason": action_reason,
            "engine_used": self.engine_type,
            "latency_ms": elapsed_ms
        }

        # 6. Similar past cases (flagged comments only)
        if with_similar and (is_toxic or action != "ALLOW"):
            result["similar_cases"] = vector_store.search(text, k=3)

        return result

    def predict_batch(self, texts: List[str], custom_policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run batch analysis with aggregated metrics."""
        # ponytail: batch skips similar_cases (one embedding per row); batch-embed if the UI needs it
        results = [self.predict(t, custom_policy, with_similar=False) for t in texts]
        
        total = len(results)
        toxic_count = sum(1 for r in results if r["is_toxic"])
        avg_score = round(sum(r["overall_score"] for r in results) / total, 4) if total > 0 else 0.0
        
        actions_count = {"ALLOW": 0, "FLAG_FOR_REVIEW": 0, "QUARANTINE": 0, "BLOCK": 0}
        for r in results:
            act = r.get("recommended_action", "ALLOW")
            actions_count[act] = actions_count.get(act, 0) + 1

        return {
            "total_scanned": total,
            "toxic_count": toxic_count,
            "clean_count": total - toxic_count,
            "toxicity_rate_pct": round((toxic_count / total) * 100, 1) if total > 0 else 0.0,
            "avg_toxicity_score": avg_score,
            "action_breakdown": actions_count,
            "items": results
        }


# Global singleton instance
engine = SentinelEngine()
