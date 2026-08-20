"""
Sentinel CLI Prediction Tool — Multi-Label Toxicity, XAI Explainability, & Tone Reformulation.

Usage:
    python predict.py "You are such an idiot. I hate you."
    python predict.py "Have a wonderful day!"
"""

import json
import argparse
import sys
from engine import engine


def main():
    parser = argparse.ArgumentParser(
        description="Sentinel AI: Predict toxicity with token explainability and tone reformulation."
    )
    parser.add_argument("text", type=str, help="The text or comment to analyze")
    parser.add_argument("--json", action="store_true", default=True, help="Output structured JSON (default)")
    args = parser.parse_args()

    result = engine.predict(args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
