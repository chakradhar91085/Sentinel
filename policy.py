"""
Sentinel Policy Engine — Configurable Organization Policies, Blocklists, & Rule Engine.
"""

from typing import Dict, List, Any
import json
import os

POLICY_FILE = "sentinel_policy.json"

DEFAULT_PRESETS = {
    "standard": {
        "name": "Standard Social",
        "description": "Balanced moderation suitable for public forums and general social media.",
        "global_threshold": 0.50,
        "category_thresholds": {
            "toxic": 0.50,
            "severe_toxic": 0.35,
            "hate_speech": 0.40,
            "insult": 0.55,
            "threat": 0.30,
            "obscene": 0.60,
            "harassment": 0.45
        },
        "auto_quarantine_threats": True,
        "blocklist": ["doxx", "swatting", "credit card dump"],
        "allowlist": ["lmao", "badass", "kill it at work"]
    },
    "enterprise": {
        "name": "Enterprise Workplace",
        "description": "Strict compliance for internal Slack/Teams workspaces and customer support channels.",
        "global_threshold": 0.35,
        "category_thresholds": {
            "toxic": 0.35,
            "severe_toxic": 0.20,
            "hate_speech": 0.25,
            "insult": 0.35,
            "threat": 0.15,
            "obscene": 0.30,
            "harassment": 0.25
        },
        "auto_quarantine_threats": True,
        "blocklist": ["confidential", "insider trading", "stupid manager"],
        "allowlist": ["bug ticket", "postmortem", "terminate process"]
    },
    "gaming": {
        "name": "Gaming / Esports",
        "description": "Tolerant of competitive banter and gaming slang, but zero tolerance for hate and real threats.",
        "global_threshold": 0.70,
        "category_thresholds": {
            "toxic": 0.70,
            "severe_toxic": 0.40,
            "hate_speech": 0.30,
            "insult": 0.75,
            "threat": 0.25,
            "obscene": 0.75,
            "harassment": 0.55
        },
        "auto_quarantine_threats": True,
        "blocklist": ["aimbot", "ddos", "ip booter"],
        "allowlist": ["rekt", "noob", "destroy them", "kill the boss", "gg ez"]
    },
    "child_safe": {
        "name": "K-12 / Child Safe",
        "description": "High sensitivity filter for educational apps and child-friendly platforms.",
        "global_threshold": 0.25,
        "category_thresholds": {
            "toxic": 0.25,
            "severe_toxic": 0.15,
            "hate_speech": 0.20,
            "insult": 0.25,
            "threat": 0.10,
            "obscene": 0.15,
            "harassment": 0.20
        },
        "auto_quarantine_threats": True,
        "blocklist": ["discord link", "snapchat", "meet in person"],
        "allowlist": ["homework", "math test", "recess"]
    }
}


class PolicyManager:
    """Manages active moderation policies, presets, and rule lists."""

    def __init__(self):
        self.presets = DEFAULT_PRESETS
        self.active_preset = "standard"
        self.custom_policy = dict(DEFAULT_PRESETS["standard"])
        self._load()

    def _load(self):
        if os.path.exists(POLICY_FILE):
            try:
                with open(POLICY_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.active_preset = data.get("active_preset", "standard")
                    self.custom_policy = data.get("custom_policy", self.presets[self.active_preset])
            except Exception as e:
                print(f"[PolicyManager] Error loading policy file: {e}")

    def save(self):
        try:
            with open(POLICY_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "active_preset": self.active_preset,
                    "custom_policy": self.custom_policy
                }, f, indent=2)
        except Exception as e:
            print(f"[PolicyManager] Error saving policy: {e}")

    def get_policy(self) -> Dict[str, Any]:
        return {
            "active_preset": self.active_preset,
            "presets": self.presets,
            "current": self.custom_policy
        }

    def set_preset(self, preset_id: str) -> Dict[str, Any]:
        if preset_id in self.presets:
            self.active_preset = preset_id
            self.custom_policy = dict(self.presets[preset_id])
            self.save()
            return self.get_policy()
        raise ValueError(f"Unknown preset '{preset_id}'")

    def update_custom_policy(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        self.custom_policy.update(updates)
        self.active_preset = "custom"
        self.save()
        return self.get_policy()


# Global singleton policy manager
policy_manager = PolicyManager()
