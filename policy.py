"""
Sentinel moderation policies.

A policy is a per-category decision threshold plus keyword lists:
  - category_thresholds: a category is flagged when its probability >= its threshold
  - blocklist: whole-word phrases that always BLOCK
  - allowlist: whole-word phrases this community considers fine; they are removed
    from the text before scoring (so "kill it at work" is not read as a threat, but
    "homework, you idiot" is still an insult)
  - auto_quarantine_threats: flagged threat / identity_hate / severe_toxic -> QUARANTINE

The "standard" preset uses the thresholds tuned on the validation set (sentinel_model/thresholds.json).
The other presets are offsets from it, so they stay meaningful after retraining.
Policies are not stored on the server: the UI keeps the chosen policy and sends it with each request.
"""

import json
import os
from typing import Any, Dict, Optional

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
THRESHOLDS_FILE = os.path.join("sentinel_model", "thresholds.json")
FALLBACK_THRESHOLDS = {label: 0.5 for label in LABELS}


def _base_thresholds() -> Dict[str, float]:
    try:
        with open(THRESHOLDS_FILE, "r", encoding="utf-8") as f:
            tuned = json.load(f)
        return {label: float(tuned.get(label, 0.5)) for label in LABELS}
    except (OSError, ValueError):
        return dict(FALLBACK_THRESHOLDS)


def _shift(base: Dict[str, float], offsets: Dict[str, float]) -> Dict[str, float]:
    return {l: round(min(0.95, max(0.05, base[l] + offsets.get(l, 0.0))), 2) for l in LABELS}


def build_presets() -> Dict[str, Dict[str, Any]]:
    base = _base_thresholds()
    return {
        "standard": {
            "name": "Standard",
            "description": "Thresholds tuned on the validation set for the best F1 per category.",
            "category_thresholds": _shift(base, {}),
            "auto_quarantine_threats": True,
            "blocklist": [],
            "allowlist": [],
        },
        "workplace": {
            "name": "Workplace",
            "description": "Stricter: flags rude or profane messages earlier, for Slack / Teams style channels.",
            "category_thresholds": _shift(base, {l: -0.15 for l in LABELS}),
            "auto_quarantine_threats": True,
            "blocklist": [],
            "allowlist": ["kill the process", "terminate the job"],
        },
        "gaming": {
            "name": "Gaming",
            "description": "Tolerates trash talk and profanity, but stays strict on threats and hate.",
            "category_thresholds": _shift(base, {"toxic": 0.2, "obscene": 0.25, "insult": 0.2,
                                                 "threat": -0.05, "identity_hate": -0.05}),
            "auto_quarantine_threats": True,
            "blocklist": [],
            "allowlist": ["kill the boss", "destroy them", "gg ez", "rekt", "noob"],
        },
        "child_safe": {
            "name": "Child Safe",
            "description": "Most sensitive: flags anything borderline, for apps used by children.",
            "category_thresholds": _shift(base, {l: -0.3 for l in LABELS}),
            "auto_quarantine_threats": True,
            "blocklist": ["snapchat me", "meet in person", "send a photo"],
            "allowlist": [],
        },
    }


def resolve_policy(policy: Optional[Dict[str, Any]] = None, preset: Optional[str] = None) -> Dict[str, Any]:
    """Return a complete policy: a preset, optionally overridden by fields from `policy`."""
    presets = build_presets()
    resolved = dict(presets.get(preset or "standard", presets["standard"]))
    if policy:
        thresholds = dict(resolved["category_thresholds"])
        for label, value in (policy.get("category_thresholds") or {}).items():
            if label in thresholds:
                thresholds[label] = min(0.99, max(0.01, float(value)))
        resolved.update({k: policy[k] for k in ("blocklist", "allowlist", "auto_quarantine_threats") if k in policy})
        resolved["category_thresholds"] = thresholds
    return resolved
