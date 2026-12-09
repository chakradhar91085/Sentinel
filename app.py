"""
Sentinel API — toxicity detection, explanations, moderation queue and similar past cases.
"""

import json
import os
import secrets
import time
import uuid
from typing import Annotated, Any, Dict, List, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

import vector_store
from engine import engine
from policy import LABELS, build_presets, resolve_policy

vector_store.load()


# ── Request models ───────────────────────────────────────────────────────────
MAX_TEXT = 5000
Comment = Annotated[str, Field(max_length=MAX_TEXT)]
Phrase = Annotated[str, Field(max_length=100)]


class PolicyOverride(BaseModel):
    category_thresholds: Optional[Dict[str, float]] = Field(None, max_length=len(LABELS))
    auto_quarantine_threats: Optional[bool] = None
    blocklist: Optional[List[Phrase]] = Field(None, max_length=200)
    allowlist: Optional[List[Phrase]] = Field(None, max_length=200)


class PredictRequest(BaseModel):
    text: Comment = Field(..., description="Comment or message to analyze")
    preset: Optional[str] = Field(None, max_length=32, description="standard, workplace, gaming or child_safe")
    policy: Optional[PolicyOverride] = Field(None, description="Overrides on top of the preset")


class PredictBatchRequest(BaseModel):
    texts: List[Comment] = Field(..., max_length=500)
    preset: Optional[str] = Field(None, max_length=32)
    policy: Optional[PolicyOverride] = None


class RewriteRequest(BaseModel):
    text: Comment


class SimilarRequest(BaseModel):
    text: Comment = Field(..., description="Text to find similar past cases for")
    k: int = Field(3, ge=1, le=20, description="Number of cases to return")


class ModeratorActionRequest(BaseModel):
    item_id: str = Field(..., max_length=32)
    action: Literal["ALLOW", "QUARANTINE", "BLOCK"]
    notes: Optional[str] = Field("", max_length=1000)


# ── Admin access (review queue) ──────────────────────────────────────────────
# The queue holds other people's comments and its decisions are saved as past cases, so it is not public.
# With SENTINEL_API_KEY set, callers send it as X-API-Key. Without it, only this computer may use the
# queue, so a deployment that forgets the key stays locked instead of open.
ADMIN_KEY = os.environ.get("SENTINEL_API_KEY", "")
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Admin key (SENTINEL_API_KEY)")


def require_admin(request: Request, key: Optional[str] = Depends(api_key_header)) -> None:
    if ADMIN_KEY:
        if not secrets.compare_digest((key or "").encode(), ADMIN_KEY.encode()):
            raise HTTPException(status_code=401, detail="Admin key missing or incorrect.")
    elif not (request.client and request.client.host in LOCAL_HOSTS):
        raise HTTPException(status_code=403, detail="The review queue is private. Set SENTINEL_API_KEY on the "
                                                    "server, then enter that key here to open it.")


if not ADMIN_KEY:
    print("[Sentinel] SENTINEL_API_KEY not set: the review queue only answers requests from this computer")


def _policy_for(preset: Optional[str], override: Optional[PolicyOverride]) -> Dict[str, Any]:
    return resolve_policy(override.model_dump(exclude_none=True) if override else None, preset)


# ── In-memory demo state ─────────────────────────────────────────────────────
# ponytail: in-memory and shared by all visitors; move to a database for real multi-tenant use
MODERATOR_QUEUE: List[Dict[str, Any]] = []
STATS = {"start_time": time.time(), "total_scans": 0, "toxic_scans": 0, "rewrites_generated": 0, "queued": 0}
QUEUE_ACTIONS = ("FLAG_FOR_REVIEW", "QUARANTINE")
QUEUE_LIMIT = 50

STREAM_SAMPLES = [
    {"user": "GamerX_99", "text": "GG team, great teamwork on that last round!", "platform": "Twitch"},
    {"user": "TrollMaster88", "text": "You are the biggest idiot on this entire platform, delete your channel!", "platform": "YouTube"},
    {"user": "DevSarah", "text": "Can someone share the documentation link for the new API?", "platform": "Discord"},
    {"user": "AngryAnon", "text": "Shut up you useless piece of trash, nobody cares what you think.", "platform": "Reddit"},
    {"user": "Alex_V", "text": "This update broke my build, can we get a hotfix soon?", "platform": "Slack"},
    {"user": "ChaosBringer", "text": "I will find where you live and destroy everything you care about.", "platform": "YouTube"},
    {"user": "ChillVibes", "text": "Loving the stream today, great energy as always!", "platform": "Twitch"},
    {"user": "RudeDude", "text": "This whole project is pure bullshit garbage made by clowns.", "platform": "Discord"},
    {"user": "ProductLead", "text": "Quarterly review results are now published in the shared drive.", "platform": "Slack"},
    {"user": "HateBot007", "text": "Get out of our community, you disgusting scum!", "platform": "Reddit"},
    {"user": "CodeNinja", "text": "Thanks for the quick response on the pull request!", "platform": "GitHub"},
    {"user": "SpamKing", "text": "CLICK HERE FOR FREE DISCORD NITRO NO SCAM 100% REAL", "platform": "Discord"},
]


def _enqueue(result: Dict[str, Any]) -> None:
    MODERATOR_QUEUE.insert(0, {
        "id": uuid.uuid4().hex[:8],
        "text": result["text"],
        "score": result["overall_score"],
        "severity": result["severity"],
        "action": result["recommended_action"],
        "reason": result["action_reason"],
        "categories": result["flagged_categories"],
        "similar_cases": result.get("similar_cases", []),
        "timestamp": time.strftime("%H:%M:%S"),
        "status": "PENDING",
    })
    del MODERATOR_QUEUE[QUEUE_LIMIT:]
    STATS["queued"] += 1


# ── App ──────────────────────────────────────────────────────────────────────
# ponytail: limits are per client IP; behind a proxy (e.g. Hugging Face) all visitors share one IP, so they act as a
# global cap. Per-visitor limits need the proxy's X-Forwarded-For, trusted only for that proxy's address.
limiter = Limiter(key_func=get_remote_address)
MAX_BODY_BYTES = 3_000_000  # a full 500-comment batch at 5,000 characters each, plus JSON overhead
app = FastAPI(
    title="Sentinel API",
    description="Toxicity detection with word-level explanations, a review queue and similar past cases.",
    version="4.0.0",
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    # ponytail: checks Content-Length only; chunked uploads without it are left to the proxy in front
    length = request.headers.get("content-length", "")
    if length.isdigit() and int(length) > MAX_BODY_BYTES:
        return JSONResponse({"detail": "Request body too large."}, status_code=413)
    return await call_next(request)


@app.post("/api/predict")
@limiter.limit("120/minute")
async def analyze_text(request: Request, payload: PredictRequest):
    """Score text, explain which words drove the score, and recommend an action."""
    result = engine.predict(payload.text, custom_policy=_policy_for(payload.preset, payload.policy))
    STATS["total_scans"] += 1
    STATS["toxic_scans"] += result["is_toxic"]
    STATS["rewrites_generated"] += bool(result["suggested_rewrite"])
    if result["recommended_action"] in QUEUE_ACTIONS:
        _enqueue(result)
    return result


@app.post("/api/predict_batch")
@limiter.limit("30/minute")
async def analyze_batch(request: Request, payload: PredictBatchRequest):
    """Score up to 500 comments. Returns per-item results plus totals (no explanations)."""
    batch = engine.predict_batch(payload.texts, custom_policy=_policy_for(payload.preset, payload.policy))
    STATS["total_scans"] += batch["total_scanned"]
    STATS["toxic_scans"] += batch["toxic_count"]
    return batch


@app.post("/api/rewrite")
@limiter.limit("60/minute")
async def reformulate_tone(request: Request, payload: RewriteRequest):
    """Suggest a softer version. `suggested_rewrite` is empty when no safe rewrite was found."""
    rewritten = engine.reformulate_text(payload.text)
    STATS["rewrites_generated"] += bool(rewritten)
    return {"original_text": payload.text, "suggested_rewrite": rewritten, "is_safe": bool(rewritten)}


@app.get("/api/similar")
@limiter.limit("60/minute")
async def similar_cases_get(request: Request, text: str = Query(..., max_length=MAX_TEXT), k: int = Query(3, ge=1, le=20)):
    """The k most similar past cases (dataset examples and moderator decisions)."""
    return {"similar_cases": vector_store.search(text, k=k)}


@app.post("/api/similar")
@limiter.limit("60/minute")
async def similar_cases_post(request: Request, payload: SimilarRequest):
    """Same as GET /api/similar, with a JSON body."""
    return {"similar_cases": vector_store.search(payload.text, k=payload.k)}


@app.get("/api/policy")
async def get_policy():
    """Available presets and the categories they cover. Send a preset / override with each request."""
    return {"labels": LABELS, "default_preset": "standard", "presets": build_presets()}


@app.get("/api/model")
async def get_model_report():
    """Test-set metrics, baseline comparison, bias probe and latency written by evaluate.py."""
    try:
        with open(os.path.join("reports", "eval_results.json"), encoding="utf-8") as f:
            report = json.load(f)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No evaluation results — run evaluate.py")
    try:  # same probe for the model trained without identity augmentation, for a before/after view
        with open(os.path.join("reports", "eval_results_no_augmentation.json"), encoding="utf-8") as f:
            report["bias_probe_before_augmentation"] = json.load(f)["bias_probe"]
    except FileNotFoundError:
        pass
    return report


@app.get("/api/stream/sample")
async def get_stream_sample():
    """Sample chat messages for the live demo."""
    return {"samples": STREAM_SAMPLES}


@app.get("/api/queue", dependencies=[Depends(require_admin)])
async def get_moderator_queue():
    """Items waiting for (or already given) a human decision."""
    return {"queue": MODERATOR_QUEUE}


@app.post("/api/queue/action", dependencies=[Depends(require_admin)])
async def process_queue_action(payload: ModeratorActionRequest):
    """Record a reviewer decision; the text and decision become a searchable past case."""
    item = next((q for q in MODERATOR_QUEUE if q["id"] == payload.item_id), None)
    if item is None:
        raise HTTPException(status_code=404, detail="Queue item not found")
    item.update(status=f"RESOLVED_{payload.action}", reviewer_notes=payload.notes, resolved_at=time.strftime("%H:%M:%S"))
    vector_store.add(item["text"], {"categories": item.get("categories", []), "source": "moderator", "decision": payload.action})
    return {"success": True, "item": item}


@app.get("/api/stats")
async def get_system_stats():
    scans, toxic = STATS["total_scans"], STATS["toxic_scans"]
    return {
        "uptime_seconds": int(time.time() - STATS["start_time"]),
        "engine_active": engine.engine_type,
        "total_scans": scans,
        "toxic_detected": toxic,
        "safe_scans": scans - toxic,
        "toxicity_rate_pct": round(toxic / scans * 100, 1) if scans else 0.0,
        "rewrites_generated": STATS["rewrites_generated"],
        "queued_items": STATS["queued"],
        "pending_queue_count": sum(q["status"] == "PENDING" for q in MODERATOR_QUEUE),
        "similar_cases_indexed": vector_store.size(),
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy", "engine": engine.engine_type, "version": app.version}


if os.path.isdir("frontend"):
    app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
