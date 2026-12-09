"""
Hard cases scored by the real model (skipped when sentinel_model/ is missing).

regression_cases.csv holds hand-labelled comments and the outcome a good moderator would want:
  allow   the decision must be ALLOW
  catch   the decision must not be ALLOW
  review  the decision must be FLAG_FOR_REVIEW (a person decides; e.g. possible self-harm)
`preset` picks the policy (empty = standard).

Rows marked known_failure=yes fail today and are expected to (strict xfail). When a change fixes one,
its test fails until the mark is removed, so the list of known gaps stays accurate.

    python -m pytest test_regression.py -q -rx     # -rx lists the known failures
"""

import csv
import os

import pytest

from engine import engine
from policy import resolve_policy

if engine.model is None:
    pytest.skip("trained model not found in sentinel_model/", allow_module_level=True)

with open(os.path.join(os.path.dirname(__file__), "regression_cases.csv"), encoding="utf-8", newline="") as f:
    CASES = list(csv.DictReader(f))

EXPECTED = {
    "allow": lambda action: action == "ALLOW",
    "catch": lambda action: action != "ALLOW",
    "review": lambda action: action == "FLAG_FOR_REVIEW",
}


def _case(row):
    marks = [pytest.mark.xfail(strict=True, reason="known gap")] if row["known_failure"] == "yes" else []
    return pytest.param(row, id=f"{row['group']}: {row['text'][:50]}", marks=marks)


@pytest.mark.parametrize("case", [_case(r) for r in CASES])
def test_hard_case(case):
    policy = resolve_policy(preset=case["preset"] or None)
    action = engine.predict(case["text"], policy, detailed=False)["recommended_action"]
    assert EXPECTED[case["expected"]](action), f"expected {case['expected']}, got {action}"
