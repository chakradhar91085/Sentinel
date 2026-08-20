"""
Explainable AI (XAI) module for Sentinel's TF-IDF + Logistic Regression pipeline.

Provides coefficient-based explanations for toxicity predictions by analyzing
which words contributed most to the model's decision.

APPROACH:
    For each word in the input, its contribution = TF-IDF weight × LR coefficient.
    Words with the highest positive contributions push the prediction toward "toxic".

KNOWN LIMITATIONS OF COEFFICIENT-BASED EXPLANATIONS:
    1. N-gram attribution: When the pipeline uses bigrams (ngram_range=(1,2)),
       a bigram like "you idiot" gets its own coefficient separate from "you" and
       "idiot". The function handles this by reporting the exact feature (unigram
       or bigram) rather than trying to decompose bigram contributions.

    2. Correlated features: If two words frequently co-occur (e.g., "stupid" and
       "idiot"), their individual coefficients may underestimate true importance
       because the model splits credit between them. This is inherent to linear
       models and does not affect correctness — just interpretation granularity.

    3. Stop words: The TF-IDF vectorizer is configured with stop_words='english',
       so common words like "you", "the", "is" are already excluded from features.
       However, some contextually important words may be filtered out.

    4. OOV words: Words not seen during training have no TF-IDF feature and
       therefore zero contribution. This is expected behavior.
"""

import re
import numpy as np


def _clean_text(text):
    """Apply the same preprocessing as train.py to ensure consistency.

    Must match train.py's clean_text() exactly — lowercase, remove
    non-alphabetic characters, strip whitespace.
    """
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()


def get_word_contributions(text, pipeline, top_n=5):
    """
    Calculate per-feature contribution scores for a toxicity prediction.

    Each feature's contribution is computed as:
        contribution = tfidf_weight(feature) × lr_coefficient(feature)

    Only features present in the input (non-zero TF-IDF weight) are considered.
    Only positive contributions (pushing toward "toxic") are returned.

    Args:
        text (str): Raw input text to explain.
        pipeline (sklearn.pipeline.Pipeline): Trained TF-IDF + LogisticRegression
            pipeline (created by make_pipeline in train.py).
        top_n (int): Maximum number of top contributing features to return.
            Defaults to 5.

    Returns:
        dict: Structured prediction result with explanation. Example:
            {
                "label": "toxic",
                "toxicity_score": 0.81,
                "top_contributing_words": [
                    {"word": "idiot", "contribution": 0.34},
                    {"word": "hate", "contribution": 0.27}
                ],
                "explanation": "The prediction was mainly influenced by the
                    words 'idiot' and 'hate'."
            }
    """
    # -------------------------------------------------------------------------
    # Step 1: Extract pipeline components
    # -------------------------------------------------------------------------
    # make_pipeline names steps as: tfidfvectorizer, logisticregression
    vectorizer = pipeline.named_steps['tfidfvectorizer']
    classifier = pipeline.named_steps['logisticregression']

    # -------------------------------------------------------------------------
    # Step 2: Preprocess text (same as training)
    # -------------------------------------------------------------------------
    cleaned_text = _clean_text(text)

    # -------------------------------------------------------------------------
    # Step 3: Get prediction and probability
    # -------------------------------------------------------------------------
    # pipeline.predict_proba returns [[P(non-toxic), P(toxic)]]
    probabilities = pipeline.predict_proba([cleaned_text])[0]
    toxic_prob = float(probabilities[1])  # Class 1 = toxic
    label = "toxic" if toxic_prob >= 0.5 else "non-toxic"

    # -------------------------------------------------------------------------
    # Step 4: Transform input to TF-IDF features
    # -------------------------------------------------------------------------
    tfidf_vector = vectorizer.transform([cleaned_text])

    # -------------------------------------------------------------------------
    # Step 5: Get feature names and LR coefficients
    # -------------------------------------------------------------------------
    feature_names = vectorizer.get_feature_names_out()

    # For binary classification, coef_ has shape (1, n_features).
    # Positive coefficients push toward class 1 (toxic).
    coefficients = classifier.coef_[0]

    # -------------------------------------------------------------------------
    # Step 6: Calculate per-feature contributions
    # -------------------------------------------------------------------------
    # Get the sparse TF-IDF values as a dense array
    tfidf_values = tfidf_vector.toarray()[0]

    # Contribution = TF-IDF weight × LR coefficient
    contributions = tfidf_values * coefficients

    # -------------------------------------------------------------------------
    # Step 7: Filter and rank contributions
    # -------------------------------------------------------------------------
    # Only consider features that are:
    #   a) Present in the input (non-zero TF-IDF value)
    #   b) Have positive contribution (pushing toward "toxic")
    # This avoids reporting zero-value features or words that argue against
    # toxicity, which would be misleading in the explanation.
    nonzero_indices = np.where((tfidf_values > 0) & (contributions > 0))[0]

    if len(nonzero_indices) == 0:
        # No meaningful positive contributors found.
        # This can happen when the text is predicted non-toxic or when
        # all present words have negative/zero coefficients.
        top_contributors = []
    else:
        # Sort by contribution (descending) and take top N
        sorted_indices = nonzero_indices[
            np.argsort(contributions[nonzero_indices])[::-1]
        ]
        top_indices = sorted_indices[:top_n]

        top_contributors = [
            {
                "word": str(feature_names[i]),
                "contribution": round(float(contributions[i]), 4)
            }
            for i in top_indices
        ]

    # -------------------------------------------------------------------------
    # Step 8: Generate human-readable explanation
    # -------------------------------------------------------------------------
    if top_contributors:
        word_list = [item["word"] for item in top_contributors]
        if len(word_list) == 1:
            words_str = f"'{word_list[0]}'"
        else:
            words_str = ", ".join(f"'{w}'" for w in word_list[:-1])
            words_str += f" and '{word_list[-1]}'"
        explanation = f"The prediction was mainly influenced by the words {words_str}."
    else:
        explanation = (
            "No single word strongly influenced this prediction. "
            "The result is based on the overall combination of words."
        )

    return {
        "label": label,
        "toxicity_score": round(toxic_prob, 4),
        "top_contributing_words": top_contributors,
        "explanation": explanation
    }
