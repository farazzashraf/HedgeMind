"""
FastAPI Application for Vetted.ai - Graduate Skill Assessment
Professional FastAPI structure with React Frontend Integration
"""

# CRITICAL: Add parent directory to path BEFORE any local imports
import sys
from pathlib import Path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

from agents import (
    LangGraphAgents,
    CandidateAssessmentState,
    ProjectAnalysisState,
)
from adalflow.core.types import Document
# Database imports
try:
    from database import get_qdrant_client
except ImportError:
    get_qdrant_client = None

import api.data_pipeline
from api.data_pipeline import count_tokens, MAX_EMBEDDING_TOKENS, DatabaseManager
from api.config import configs
from routes.client_dashboard_routes import router as client_router, matching_router
from routes.chat_routes import router as chat_ws_router
from routes.developer_routes import router as developer_router
from routes.auth_routes import router as auth_router
from routes.candidate_qa_routes import router as qa_router
from routes.job_routes import router as job_router
from routes.offer_routes import router as offer_router
from auth import router as auth_router_v2
from auth.dependencies import get_current_user
from pydantic import BaseModel, Field
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi import (
    FastAPI,
    HTTPException,
    WebSocket,
    WebSocketDisconnect,
    BackgroundTasks,
    Request,
    Depends,
)
from dotenv import load_dotenv
from typing import Any, Dict, List, Optional
from datetime import datetime
from contextlib import asynccontextmanager
import uuid
import time
import os
import logging
import json
import asyncio
from urllib.parse import urlparse

# Load environment variables
dotenv_path = Path(__file__).parent.parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path, override=True)
else:
    load_dotenv(override=True)

# Paths
BASE_DIR = Path(__file__).parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

# Logger setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class AnalyzePortfolioRequest(BaseModel):
    """Payload model from React frontend apiClient.ts"""
    user_id: str
    github_email: str
    repo_urls: List[str]

class AssessmentRequest(BaseModel):
    """Legacy/Alternative Request model"""
    repo_urls: List[str] = Field(..., min_length=1, max_length=5)
    candidate_name: Optional[str] = None
    candidate_emails: List[str]

# ============================================================================
# IN-MEMORY STORAGE & TRACKING
# ============================================================================

assessments: Dict[str, Dict[str, Any]] = {}
websocket_connections: Dict[str, List[WebSocket]] = {}
tasks: Dict[str, asyncio.Task] = {}
assessment_locks: Dict[str, asyncio.Lock] = {}

# ============================================================================
# FASTAPI APP SETUP
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Vetted.ai FastAPI Server Starting...")
    yield
    logger.info("👋 Vetted.ai FastAPI Server Shutting Down...")

app = FastAPI(
    title="Vetted.ai Assessment API",
    version="2.0.0",
    lifespan=lifespan,
)

_protected = [Depends(get_current_user)]

app.include_router(auth_router_v2)                                   # public: /api/auth/*
app.include_router(client_router, dependencies=_protected)
app.include_router(matching_router, dependencies=_protected)
app.include_router(chat_ws_router)                                   # WS auth handled in-router
app.include_router(developer_router, dependencies=_protected)
app.include_router(auth_router, dependencies=_protected)             # legacy github-revoke router
app.include_router(qa_router, dependencies=_protected)
app.include_router(job_router, dependencies=_protected)
app.include_router(offer_router, dependencies=_protected)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def add_log(assessment_id: str, message: str, level: str = "info", agent: str = None):
    if assessment_id in assessments:
        log_entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "level": level,
            "agent": agent,
            "message": message,
        }
        assessments[assessment_id]["logs"].append(log_entry)
        if len(assessments[assessment_id]["logs"]) > 200:
            assessments[assessment_id]["logs"] = assessments[assessment_id]["logs"][-200:]

async def run_assessment(assessment_id: str, repo_urls: List[str], candidate_id: str, github_email: str):
    """
    Background task running the Multi-Agent Assessment.
    Uses candidate_id (the Supabase Auth ID) to ensure DB persistence matches frontend polling.
    """
    try:
        assessments[assessment_id]["status"] = "running"
        total_projects = len(repo_urls)
        total_phases = (total_projects * 4) + 3 # Ingestion + 3 project agents (architect, investigator, reporter) + Bio + Encoder + Persistence
        assessments[assessment_id]["total_phases"] = total_phases

        def is_stopped():
            return assessments.get(assessment_id, {}).get("status") in ("stopped", "stopping")

        def update_progress():
            phases_done = assessments[assessment_id].get("phases_completed", 0)
            total = assessments[assessment_id].get("total_phases", 1)
            assessments[assessment_id]["progress"] = (phases_done / total) * 100

        add_log(assessment_id, f"🚀 Analysis Started for User: {candidate_id}", "info")
        
        # ====================================================================
        # 🧹 CLEAN SLATE PROTOCOL (Override Existing Data)
        # ====================================================================
        if get_qdrant_client:
            try:
                add_log(assessment_id, "🧹 Checking for previous data...", "processing", "System")
                qdrant = get_qdrant_client()
                # Delete old vector data to ensure fresh analysis
                qdrant.delete_candidate_embeddings(candidate_id)
                add_log(assessment_id, "✨ Previous vector data wiped (if any). Starting fresh.", "success", "System")
            except Exception as e:
                logger.warning(f"Cleanup warning: {e}")
                add_log(assessment_id, f"⚠️ Cleanup warning: {str(e)}", "warning", "System")
        
        # Initialize agents
        agents = LangGraphAgents()
        add_log(assessment_id, "LangGraph agents initialized ✓", "success")

        # Initialize global state with the Frontend User ID
        state = CandidateAssessmentState(
            candidate_id=candidate_id,
            repo_urls=repo_urls,
            current_phase="ingestion",
        )

        db = DatabaseManager()

        for idx, repo_url in enumerate(repo_urls):
            if is_stopped(): return

            assessments[assessment_id]["current_phase"] = "ingestion"
            assessments[assessment_id]["active_agent"] = "Ingestion"
            assessments[assessment_id]["current_project"] = idx + 1
            
            # Project ID generation
            parsed_path = urlparse(repo_url).path.strip("/").split("/")
            project_id = f"{parsed_path[0]}_{parsed_path[1]}" if len(parsed_path) >= 2 else f"project_{idx}"

            add_log(assessment_id, f"📦 Processing {repo_url}...", "info")
            
            # 1. Ingestion
            # NOTE: We set store_to_qdrant=True to actually save the new vectors
            docs = await asyncio.to_thread(
                db.prepare_database,
                repo_url_or_path=repo_url,
                repo_type="github",
                embedder_type="ollama",
                candidate_id=candidate_id,
                project_id=project_id,
                store_to_qdrant=True, 
                assessment_id=assessment_id,
                candidate_emails=None  # Skip email verification for faster analysis
            )
            assessments[assessment_id]["phases_completed"] += 1
            update_progress()

            # 2. Project Agents Loop (UPDATED: Now uses investigator instead of detective + analyst)
            project_state = ProjectAnalysisState(
                project_id=project_id, 
                repo_url=repo_url, 
                docs=docs,
                metadata={"candidate_id": candidate_id} 
            )

            phases = [
                ("architect", "Architect", "🏗️ Analyzing architecture...", agents.architect_node),
                ("investigator", "Investigator", "🔍 Investigating codebase claims...", agents.investigator_node),
                ("reporter", "Reporter", "📋 Writing report...", agents.reporter_node),
            ]

            for phase_key, phase_name, desc, func in phases:
                if is_stopped(): return
                assessments[assessment_id]["current_phase"] = phase_key
                assessments[assessment_id]["active_agent"] = phase_name
                add_log(assessment_id, desc, "processing", phase_name)
                
                project_state = await asyncio.to_thread(func, project_state)
                
                assessments[assessment_id]["phases_completed"] += 1
                update_progress()
            
            state.projects.append(project_state)
            add_log(assessment_id, f"✅ Project {idx + 1} complete!", "success")

        # 3. Global Synthesis
        if is_stopped(): return

        # Biographer
        assessments[assessment_id]["current_phase"] = "biographer"
        add_log(assessment_id, "✍️ Creating narrative...", "processing", "Biographer")
        state = await asyncio.to_thread(agents.biographer_node, state)
        assessments[assessment_id]["phases_completed"] += 1
        update_progress()

        # Encoder
        assessments[assessment_id]["current_phase"] = "encoder"
        add_log(assessment_id, "🔢 Extracting structured data...", "processing", "Encoder")
        state = await asyncio.to_thread(agents.encoder_node, state)
        assessments[assessment_id]["phases_completed"] += 1
        update_progress()

        # Persistence (Crucial for React Polling)
        assessments[assessment_id]["current_phase"] = "persistence"
        add_log(assessment_id, "💾 Saving results to your profile...", "processing", "Persistence")
        state = await asyncio.to_thread(agents.persistence_node, state)
        assessments[assessment_id]["phases_completed"] += 1
        update_progress()

        # Finalize
        assessments[assessment_id]["status"] = "complete"
        
        # 🚨 IMPORTANT: Populate result so frontend can display it
        assessments[assessment_id]["result"] = {
            "candidate_id": state.candidate_id,
            "biography": state.biography,
            "encoded_data": state.encoded_data, # Score, Tech stack, etc.
            "repo_urls": repo_urls,
            "projects": [
                {
                    "url": p.repo_url,
                    "report": p.report,
                    "blueprint": p.blueprint,
                    "questions": p.questions,
                    "evidence": p.evidence
                } for p in state.projects
            ]
        }
        add_log(assessment_id, "✅ Profile generated successfully", "success")

    except Exception as e:
        logger.error(f"Assessment error: {e}", exc_info=True)
        if assessment_id in assessments:
            assessments[assessment_id]["status"] = "error"
            assessments[assessment_id]["errors"].append(str(e))
            add_log(assessment_id, f"ERROR: {str(e)}", "error")

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.post("/analyze-portfolio")
async def analyze_portfolio(request: AnalyzePortfolioRequest, _user=Depends(get_current_user)):
    """Primary endpoint for React Frontend"""
    assessment_id = str(uuid.uuid4())[:8]
    
    assessments[assessment_id] = {
        "id": assessment_id,
        "status": "pending",
        "current_phase": "pending",
        "repo_urls": request.repo_urls,
        "start_time": time.time(),
        "projects_completed": 0,
        "total_projects": len(request.repo_urls),
        "phases_completed": 0,
        "progress": 0,
        "logs": [],
        "agent_timings": {},
        "api_calls": 0,
        "errors": []
    }

    task = asyncio.create_task(run_assessment(
        assessment_id, 
        request.repo_urls, 
        request.user_id, 
        request.github_email
    ))
    tasks[assessment_id] = task
    
    return {"assessment_id": assessment_id, "message": "Analysis started"}

# 🚨 CORRECTED: Only ONE endpoint definition for getting status
@app.get("/api/assessments/{assessment_id}")
async def get_assessment_status(assessment_id: str, _user=Depends(get_current_user)):
    """Get current assessment status including the final result."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    data = assessments[assessment_id]
    
    return {
        "assessment_id": assessment_id,
        "status": data["status"],
        "progress": data.get("progress", 0),
        "logs": data["logs"][-50:], # Last 50 logs
        "result": data.get("result"), # 👈 Crucial for frontend to stop polling
        "errors": data["errors"],
    }

@app.post("/api/assessments/{assessment_id}/stop")
async def stop_assessment(assessment_id: str, _user=Depends(get_current_user)):
    if assessment_id in tasks:
        tasks[assessment_id].cancel()
        assessments[assessment_id]["status"] = "stopped"
        return {"message": "Stopped"}
    raise HTTPException(status_code=404, detail="Task not running")

@app.get("/api/candidates/{candidate_id}/qdrant-content")
async def get_qdrant_content(candidate_id: str, _user=Depends(get_current_user)):
    """Retrieve all context from Qdrant for a candidate"""
    if not get_qdrant_client:
        raise HTTPException(status_code=500, detail="Qdrant client not available")
    
    try:
        qdrant = get_qdrant_client()
        content = qdrant.get_candidate_unified_profile(candidate_id)
        return {"candidate_id": candidate_id, "content": content}
    except Exception as e:
        logger.error(f"Failed to fetch Qdrant content: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Health Check / Root Endpoint
@app.get("/")
async def root():
    return {"message": "Vetted.ai API is running", "docs": "/docs"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)