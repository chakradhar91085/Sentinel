"""
Score a comment from the command line (same output as POST /api/predict).

Usage:
    python predict.py "You are such an idiot. I hate you."
    python predict.py "Have a wonderful day!"
"""

import argparse
import contextlib
import json
import sys

with contextlib.redirect_stdout(sys.stderr):  # keep model-loading messages out of the JSON on stdout
    import vector_store
    from engine import engine

    vector_store.load()


def main():
    parser = argparse.ArgumentParser(description="Score a comment for toxicity with word-level explanations.")
    parser.add_argument("text", help="The comment to analyze")
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result = engine.predict(args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
