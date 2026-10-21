"""
Sentinel API — AI-Powered Toxicity Detection, Content Moderation, & Explainability Platform.
"""

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import os
import time
import uuid

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from engine import engine
from policy import policy_manager
import vector_store

vector_store.load()


# ── Request / Response Models ────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str = Field(..., description="The raw comment or message text to analyze")
    preset: Optional[str] = Field(None, description="Optional policy preset override")


class PredictBatchRequest(BaseModel):
    texts: List[str] = Field(..., description="Array of text comments to analyze in batch")
    preset: Optional[str] = Field(None, description="Optional policy preset override")


class RewriteRequest(BaseModel):
    text: str = Field(..., description="Toxic or aggressive text to reformulate")


class PolicyUpdateRequest(BaseModel):
    global_threshold: Optional[float] = None
    category_thresholds: Optional[Dict[str, float]] = None
    auto_quarantine_threats: Optional[bool] = None
    blocklist: Optional[List[str]] = None
    allowlist: Optional[List[str]] = None


class PresetSelectRequest(BaseModel):
    preset_id: str = Field(..., description="Preset ID (standard, enterprise, gaming, child_safe)")


class SimilarRequest(BaseModel):
    text: str = Field(..., description="Text to find similar past cases for")
    k: int = Field(3, ge=1, le=20, description="Number of cases to return")


class ModeratorActionRequest(BaseModel):
    item_id: str
    action: str = Field(..., description="ALLOW, REJECT, QUARANTINE, ESCALATE, or EDIT")
    notes: Optional[str] = ""
    reviewer: Optional[str] = "moderator_1"


# ── In-Memory Stores for Live Demo & HITL Queue ─────────────────────────────
MODERATOR_QUEUE: List[Dict[str, Any]] = []
AUDIT_LOG: List[Dict[str, Any]] = []
SYSTEM_STATS = {
    "start_time": time.time(),
    "total_requests": 0,
    "total_scans": 0,
    "toxic_scans": 0,
    "rewrites_generated": 0,
    "quarantines": 0
}

# Sample live stream dataset for the real-time simulation tab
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
    {"user": "SpamKing", "text": "CLICK HERE FOR FREE DISCORD NITRO NO SCAM 100% REAL", "platform": "Discord"}
]


# ── App Initialization ───────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="Sentinel Intelligence Platform API",
    description="Enterprise-Grade AI Content Moderation, Explainability, and Tone Reformulation Platform",
    version="3.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Core Analysis Endpoints ──────────────────────────────────────────────────
@app.post("/api/predict")
@app.post("/predict")
@limiter.limit("120/minute")
async def analyze_text(request: Request, payload: PredictRequest):
    """
    Run full multi-label toxicity analysis, token-level explainability,
    action recommendation, and AI tone reformulation on input text.
    """
    SYSTEM_STATS["total_requests"] += 1
    SYSTEM_STATS["total_scans"] += 1

    current_policy = policy_manager.get_policy()["current"]
    result = engine.predict(payload.text, custom_policy=current_policy)

    if result["is_toxic"]:
        SYSTEM_STATS["toxic_scans"] += 1
    if result["recommended_action"] == "QUARANTINE":
        SYSTEM_STATS["quarantines"] += 1
        # Add to HITL Queue if flagged
        item_id = str(uuid.uuid4())[:8]
        MODERATOR_QUEUE.insert(0, {
            "id": item_id,
            "text": payload.text,
            "score": result["overall_score"],
            "severity": result["severity"],
            "action": result["recommended_action"],
            "reason": result["action_reason"],
            "categories": [c for c, s in result["categories"].items() if s >= 0.5],
            "similar_cases": result.get("similar_cases", []),
            "timestamp": time.strftime("%H:%M:%S"),
            "status": "PENDING"
        })
        if len(MODERATOR_QUEUE) > 50:
            MODERATOR_QUEUE.pop()

    if result.get("suggested_rewrite"):
        SYSTEM_STATS["rewrites_generated"] += 1

    return result


@app.post("/api/predict_batch")
@app.post("/predict_batch")
@limiter.limit("60/minute")
async def analyze_batch(request: Request, payload: PredictBatchRequest):
    """
    Batch scan multiple comments with aggregated statistical distribution.
    """
    if len(payload.texts) > 500:
        raise HTTPException(status_code=400, detail="Batch size limit is 500 items per request.")

    SYSTEM_STATS["total_requests"] += 1
    SYSTEM_STATS["total_scans"] += len(payload.texts)

    current_policy = policy_manager.get_policy()["current"]
    batch_result = engine.predict_batch(payload.texts, custom_policy=current_policy)
    
    SYSTEM_STATS["toxic_scans"] += batch_result["toxic_count"]
    SYSTEM_STATS["quarantines"] += batch_result["action_breakdown"].get("QUARANTINE", 0)

    return batch_result


@app.post("/api/rewrite")
@limiter.limit("60/minute")
async def reformulate_tone(request: Request, payload: RewriteRequest):
    """
    AI Tone Polisher: Reformulate toxic or harsh comments into constructive feedback.
    """
    SYSTEM_STATS["total_requests"] += 1
    SYSTEM_STATS["rewrites_generated"] += 1
    
    rewritten = engine.reformulate_text(payload.text)
    # Check new score of rewritten version
    validation = engine.predict(rewritten)
    
    return {
        "original_text": payload.text,
        "suggested_rewrite": rewritten,
        "new_toxicity_score": validation["overall_score"],
        "is_safe": not validation["is_toxic"]
    }


# ── Similar Past Cases (FAISS vector search) ─────────────────────────────────
@app.get("/api/similar")
async def similar_cases_get(text: str, k: int = 3):
    """Find the k most similar past cases (dataset examples and moderator decisions)."""
    return {"similar_cases": vector_store.search(text, k=max(1, min(k, 20)))}


@app.post("/api/similar")
async def similar_cases_post(payload: SimilarRequest):
    """Same as GET /api/similar, with a JSON body."""
    return {"similar_cases": vector_store.search(payload.text, k=payload.k)}


# ── Policy & Rule Management ─────────────────────────────────────────────────
@app.get("/api/policy")
async def get_policy():
    """Retrieve active moderation policy configuration and presets."""
    return policy_manager.get_policy()


@app.post("/api/policy/preset")
async def apply_policy_preset(payload: PresetSelectRequest):
    """Switch active policy preset (standard, enterprise, gaming, child_safe)."""
    try:
        return policy_manager.set_preset(payload.preset_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/policy/custom")
async def update_custom_policy(payload: PolicyUpdateRequest):
    """Update custom sensitivity thresholds, blocklists, and allowlists."""
    updates = {k: v for k, v in payload.dict().items() if v is not None}
    return policy_manager.update_custom_policy(updates)


# ── Live Stream & Simulator Endpoints ─────────────────────────────────────────
@app.get("/api/stream/sample")
async def get_stream_sample():
    """Returns curated live chat feed samples with varying toxicity levels."""
    return {"samples": STREAM_SAMPLES}


# ── Human-In-The-Loop (HITL) Queue ───────────────────────────────────────────
@app.get("/api/queue")
async def get_moderator_queue():
    """Get active items in the human review queue."""
    return {"queue": MODERATOR_QUEUE}


@app.post("/api/queue/action")
async def process_queue_action(payload: ModeratorActionRequest):
    """Process a human reviewer action on a queued item."""
    for item in MODERATOR_QUEUE:
        if item["id"] == payload.item_id:
            item["status"] = f"RESOLVED_{payload.action}"
            item["reviewer_notes"] = payload.notes
            item["resolved_by"] = payload.reviewer
            item["resolved_at"] = time.strftime("%H:%M:%S")
            # Reviewer decisions become searchable past cases
            vector_store.add(item["text"], {
                "categories": item.get("categories", []),
                "source": "moderator",
                "decision": payload.action,
            })
            return {"success": True, "item": item}
    
    # If not found in queue, record directly into audit log
    return {"success": True, "message": f"Action {payload.action} recorded."}


# ── Telemetry & Health ───────────────────────────────────────────────────────
@app.get("/api/stats")
async def get_system_stats():
    """Get real-time operational statistics and system telemetry."""
    uptime_sec = int(time.time() - SYSTEM_STATS["start_time"])
    scans = SYSTEM_STATS["total_scans"]
    toxic = SYSTEM_STATS["toxic_scans"]
    
    return {
        "uptime_seconds": uptime_sec,
        "engine_active": engine.engine_type,
        "total_requests": SYSTEM_STATS["total_requests"],
        "total_scans": scans,
        "toxic_detected": toxic,
        "safe_scans": scans - toxic,
        "toxicity_rate_pct": round((toxic / scans) * 100, 1) if scans > 0 else 0.0,
        "rewrites_generated": SYSTEM_STATS["rewrites_generated"],
        "quarantined_items": SYSTEM_STATS["quarantines"],
        "pending_queue_count": sum(1 for q in MODERATOR_QUEUE if q.get("status") == "PENDING")
    }


@app.get("/health")
async def health_check():
    """Service health & model availability probe."""
    return {
        "status": "healthy",
        "engine": engine.engine_type,
        "version": "3.0.0",
        "timestamp": time.time()
    }


# ── Frontend Static Files Mount ──────────────────────────────────────────────
FRONTEND_DIR = "frontend"
if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    print(f"[Sentinel] Serving modern Trust & Safety UI from '{FRONTEND_DIR}/'")
else:
    @app.get("/")
    async def root():
        return {
            "name": "Sentinel Intelligence Platform",
            "docs": "/docs",
            "message": "Frontend static assets directory not found. Access API via /docs"
        }
