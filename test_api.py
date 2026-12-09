"""
Tests for the API's access rules and input limits.

Run:
    python -m pytest test_api.py -q
"""

from fastapi.testclient import TestClient

import app as sentinel_app

remote = TestClient(sentinel_app.app)  # host "testclient": not this computer
local = TestClient(sentinel_app.app, client=("127.0.0.1", 50000))


def test_queue_without_a_configured_key_is_local_only(monkeypatch):
    monkeypatch.setattr(sentinel_app, "ADMIN_KEY", "")
    assert remote.get("/api/queue").status_code == 403
    assert remote.post("/api/queue/action", json={"item_id": "x", "action": "BLOCK"}).status_code == 403
    assert local.get("/api/queue").status_code == 200


def test_queue_with_a_configured_key_needs_that_key(monkeypatch):
    monkeypatch.setattr(sentinel_app, "ADMIN_KEY", "s3cret")
    assert remote.get("/api/queue").status_code == 401
    assert local.get("/api/queue").status_code == 401  # a key, once set, applies to everyone
    assert remote.get("/api/queue", headers={"X-API-Key": "wrong"}).status_code == 401
    assert remote.get("/api/queue", headers={"X-API-Key": "s3cret"}).status_code == 200


def test_oversized_input_is_rejected():
    long = "a" * 5001
    assert remote.post("/api/predict", json={"text": long}).status_code == 422
    assert remote.post("/api/predict_batch", json={"texts": ["fine", long]}).status_code == 422
    assert remote.post("/api/similar", json={"text": long}).status_code == 422
    assert remote.get("/api/similar", params={"text": long}).status_code == 422
    assert remote.post("/api/predict", json={"text": "hi", "policy": {"blocklist": ["x"] * 201}}).status_code == 422


def test_oversized_body_is_rejected_before_parsing():
    res = remote.post("/api/predict", content=b"{}", headers={"Content-Type": "application/json",
                                                              "Content-Length": str(sentinel_app.MAX_BODY_BYTES + 1)})
    assert res.status_code == 413
