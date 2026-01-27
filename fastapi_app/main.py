"""
FastAPI Application for Vetted.ai - Graduate Skill Assessment
Professional FastAPI structure with Jinja2 templates and static files
"""

# CRITICAL: Add parent directory to path BEFORE any local imports
from langgraph_agents import (
    # get_assessment_workflow,
    LangGraphAgents,
    CandidateAssessmentState,
    ProjectAnalysisState,
)
from adalflow.core.types import Document
import api.data_pipeline
from api.data_pipeline import count_tokens, MAX_EMBEDDING_TOKENS, DatabaseManager
# import api.routes as routes
from api.config import configs
from client_routes import router as client_router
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
import glob
import asyncio
import sys
from pathlib import Path
import importlib.util
from fastapi import Body
from urllib.parse import urlparse
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

# Standard library imports

# Third-party imports

# Local imports - these need parent directory in path
# --- CONFIGURATION ---
# load_dotenv()

logger = logging.getLogger(__name__)

# Load environment variables from the project root
from pathlib import Path
dotenv_path = Path(__file__).parent.parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path, override=True)
    logger.info(f"✅ Loaded environment from {dotenv_path}")
else:
    load_dotenv(override=True)  # Fallback to default search
    logger.warning(f"⚠️ .env not found at {dotenv_path}, falling back to default search")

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
# ENHANCED DOCUMENT READING WITH NOTEBOOK PARSING
# ============================================================================


def parse_ipynb(file_path):
    """Extract code and markdown cells from Jupyter notebooks."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            notebook = json.load(f)
        extracted = []
        for cell in notebook.get('cells', []):
            if cell.get('cell_type') in ['code', 'markdown']:
                source = cell.get('source', [])
                if isinstance(source, list):
                    extracted.append("".join(source))
                elif isinstance(source, str):
                    extracted.append(source)
        return "\n\n".join(extracted)
    except:
        return ""


# def enhanced_read_all_documents(path: str, embedder_type: str = None, is_ollama_embedder: bool = None,
#                                 excluded_dirs: List[str] = None, excluded_files: List[str] = None,
#                                 included_dirs: List[str] = None, included_files: List[str] = None):
#     """Recursively reads all documents with sophisticated filtering AND notebook parsing."""
#     if embedder_type is None and is_ollama_embedder is not None:
#         embedder_type = 'ollama' if is_ollama_embedder else None

#     documents = []

#     code_extensions = [".ipynb", ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", ".hpp",
#                        ".go", ".rs", ".jsx", ".tsx", ".html", ".css", ".php", ".swift", ".cs", ".sql"]
#     doc_extensions = [".md", ".txt", ".rst", ".json", ".yaml", ".yml"]

#     DEFAULT_EXCLUDED_DIRS = {
#         "node_modules", ".git", "venv", "__pycache__", ".venv",
#         "env", "dist", "build", ".next", ".cache"
#     }
#     DEFAULT_EXCLUDED_FILES = {
#         "package-lock.json", "yarn.lock", ".DS_Store"
#     }

#     use_inclusion_mode = (included_dirs is not None and len(included_dirs) > 0) or \
#         (included_files is not None and len(included_files) > 0)

#     if use_inclusion_mode:
#         final_included_dirs = set(included_dirs) if included_dirs else set()
#         final_included_files = set(included_files) if included_files else set()

#         logger.info(f"Using inclusion mode")
#         logger.info(f"Included directories: {list(final_included_dirs)}")
#         logger.info(f"Included files: {list(final_included_files)}")

#         included_dirs = list(final_included_dirs)
#         included_files = list(final_included_files)
#         excluded_dirs = []
#         excluded_files = []
#     else:
#         final_excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
#         final_excluded_files = set(DEFAULT_EXCLUDED_FILES)

#         try:
#             if "file_filters" in configs and "excluded_dirs" in configs["file_filters"]:
#                 final_excluded_dirs.update(
#                     configs["file_filters"]["excluded_dirs"])
#             if "file_filters" in configs and "excluded_files" in configs["file_filters"]:
#                 final_excluded_files.update(
#                     configs["file_filters"]["excluded_files"])
#         except:
#             pass

#         if excluded_dirs is not None:
#             final_excluded_dirs.update(excluded_dirs)
#         if excluded_files is not None:
#             final_excluded_files.update(excluded_files)

#         excluded_dirs = list(final_excluded_dirs)
#         excluded_files = list(final_excluded_files)
#         included_dirs = []
#         included_files = []

#         logger.info(f"Using exclusion mode")
#         logger.info(f"Excluded directories: {excluded_dirs}")
#         logger.info(f"Excluded files: {excluded_files}")

#     logger.info(f"Reading documents from {path}")

#     def should_process_file(file_path: str, use_inclusion: bool, included_dirs: List[str],
#                             included_files: List[str], excluded_dirs: List[str],
#                             excluded_files: List[str]) -> bool:
#         file_path_parts = os.path.normpath(file_path).split(os.sep)
#         file_name = os.path.basename(file_path)

#         if use_inclusion:
#             is_included = False

#             if included_dirs:
#                 for included in included_dirs:
#                     clean_included = included.strip("./").rstrip("/")
#                     if clean_included in file_path_parts:
#                         is_included = True
#                         break

#             if not is_included and included_files:
#                 for included_file in included_files:
#                     if file_name == included_file or file_name.endswith(included_file):
#                         is_included = True
#                         break

#             if not included_dirs and not included_files:
#                 is_included = True

#             return is_included
#         else:
#             is_excluded = False

#             for excluded in excluded_dirs:
#                 clean_excluded = excluded.strip("./").rstrip("/")
#                 if clean_excluded in file_path_parts:
#                     is_excluded = True
#                     break

#             if not is_excluded:
#                 for excluded_file in excluded_files:
#                     if file_name == excluded_file:
#                         is_excluded = True
#                         break

#             return not is_excluded

#     for ext in code_extensions:
#         files = glob.glob(f"{path}/**/*{ext}", recursive=True)
#         for file_path in files:
#             if not should_process_file(file_path, use_inclusion_mode, included_dirs,
#                                        included_files, excluded_dirs, excluded_files):
#                 continue

#             try:
#                 if file_path.endswith(".ipynb"):
#                     content = parse_ipynb(file_path)
#                 else:
#                     with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
#                         content = f.read()

#                 if not content.strip():
#                     continue

#                 relative_path = os.path.relpath(file_path, path)

#                 is_implementation = (
#                     not relative_path.startswith("test_")
#                     and not relative_path.startswith("app_")
#                     and "test" not in relative_path.lower()
#                 )

#                 try:
#                     token_count = count_tokens(content, embedder_type)
#                     max_tokens = MAX_EMBEDDING_TOKENS * 10
#                 except:
#                     token_count = len(content) // 4
#                     max_tokens = 8000

#                 if token_count > max_tokens:
#                     logger.warning(f"Skipping large file {relative_path}: "
#                                    f"Token count ({token_count}) exceeds limit")
#                     continue

#                 doc = Document(
#                     text=content,
#                     meta_data={
#                         "file_path": relative_path,
#                         "type": ext[1:],
#                         "is_code": True,
#                         "is_implementation": is_implementation,
#                         "title": relative_path,
#                         "token_count": token_count,
#                     },
#                 )
#                 documents.append(doc)

#             except Exception as e:
#                 logger.error(f"Error reading {file_path}: {e}")

#     for ext in doc_extensions:
#         files = glob.glob(f"{path}/**/*{ext}", recursive=True)
#         for file_path in files:
#             if not should_process_file(file_path, use_inclusion_mode, included_dirs,
#                                        included_files, excluded_dirs, excluded_files):
#                 continue

#             try:
#                 with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
#                     content = f.read()

#                 if not content.strip():
#                     continue

#                 relative_path = os.path.relpath(file_path, path)

#                 try:
#                     token_count = count_tokens(content, embedder_type)
#                     max_tokens = MAX_EMBEDDING_TOKENS
#                 except:
#                     token_count = len(content) // 4
#                     max_tokens = 125000

#                 if token_count > max_tokens:
#                     logger.warning(f"Skipping large file {relative_path}: "
#                                    f"Token count ({token_count}) exceeds limit")
#                     continue

#                 doc = Document(
#                     text=content,
#                     meta_data={
#                         "file_path": relative_path,
#                         "type": ext[1:],
#                         "is_code": False,
#                         "is_implementation": False,
#                         "title": relative_path,
#                         "token_count": token_count,
#                     },
#                 )
#                 documents.append(doc)

#             except Exception as e:
#                 logger.error(f"Error reading {file_path}: {e}")

#     logger.info(f"Found {len(documents)} documents")
#     return documents


# # Patch the api.data_pipeline module to use enhanced document reading
# api.data_pipeline.read_all_documents = enhanced_read_all_documents

# ============================================================================
# PYDANTIC MODELS
# ============================================================================


class AssessmentRequest(BaseModel):
    """Request model for starting an assessment."""

    repo_urls: List[str] = Field(
        ..., min_length=1, max_length=5, description="GitHub repository URLs"
    )
    candidate_name: Optional[str] = Field(
        None, description="Optional candidate name")
    candidate_emails: List[str] = Field(
        ..., description="List of candidate emails for authenticity verification")


class AssessmentStatus(BaseModel):
    """Model for assessment status response."""

    assessment_id: str
    status: str
    current_phase: str
    progress: float
    projects_completed: int
    total_projects: int
    elapsed_seconds: int
    logs: List[Dict[str, Any]]
    agent_timings: Dict[str, float]
    errors: List[str]


class JobRequest(BaseModel):
    job_text: str = Field(..., description="Free-text job posting")
    sql_constraints: Optional[Dict[str, Any]] = Field(None, description="Structured SQL-like constraints (min_score, tech_filter, etc.)")



# ============================================================================
# IN-MEMORY STORAGE
# ============================================================================

assessments: Dict[str, Dict[str, Any]] = {}
websocket_connections: Dict[str, List[WebSocket]] = {}
# Track background tasks and per-assessment locks for safe cancellation and concurrency
tasks: Dict[str, asyncio.Task] = {}
assessment_locks: Dict[str, asyncio.Lock] = {}

# ============================================================================
# LIFESPAN EVENTS
# ============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan event handler for startup and shutdown."""
    # Startup
    logger.info("🚀 Vetted.ai FastAPI Server Starting...")
    logger.info(f"📁 Templates directory: {TEMPLATES_DIR}")
    logger.info(f"📁 Static directory: {STATIC_DIR}")

    yield

    # Shutdown
    logger.info("👋 Vetted.ai FastAPI Server Shutting Down...")


# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(
    title="Vetted.ai Assessment API",
    description="AI-Powered Graduate Assessment using LangGraph Multi-Agent Workflow",
    version="2.0.0",
    lifespan=lifespan,
)

app.include_router(client_router)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Setup templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

# CORS middleware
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


def add_log(
    assessment_id: str, message: str, level: str = "info", agent: str = None
):
    """Add a log entry to an assessment."""
    if assessment_id in assessments:
        log_entry = {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "level": level,
            "agent": agent,
            "message": message,
        }
        assessments[assessment_id]["logs"].append(log_entry)
        # Keep only last 200 logs
        if len(assessments[assessment_id]["logs"]) > 200:
            assessments[assessment_id]["logs"] = assessments[assessment_id]["logs"][
                -200:
            ]


async def broadcast_to_websockets(assessment_id: str, data: dict):
    """Broadcast update to all connected WebSocket clients for an assessment."""
    if assessment_id in websocket_connections:
        dead_connections = []
        for ws in websocket_connections[assessment_id]:
            try:
                await ws.send_json(data)
            except Exception:
                dead_connections.append(ws)
        # Remove dead connections
        for ws in dead_connections:
            websocket_connections[assessment_id].remove(ws)


async def run_assessment(assessment_id: str, repo_urls: List[str], candidate_emails: List[str]):
    """Background task to run the assessment pipeline."""
    try:
        assessments[assessment_id]["status"] = "running"
        assessments[assessment_id]["phases_completed"] = 0

        # Total phases: per project (ingestion + 4 agents) + biographer + encoder = n*5 + 2
        total_projects = len(repo_urls)
        # 5 phases per project + 2 synthesis phases
        total_phases = total_projects * 5 + 2
        assessments[assessment_id]["total_phases"] = total_phases

        def is_stopped():
            """Check if assessment was stopped."""
            status = assessments.get(assessment_id, {}).get("status")
            return status in ("stopped", "stopping")

        def update_progress():
            """Update progress based on phases completed."""
            phases_done = assessments[assessment_id].get("phases_completed", 0)
            total = assessments[assessment_id].get("total_phases", 1)
            assessments[assessment_id]["progress"] = (
                phases_done / total) * 100

        add_log(assessment_id, "=" * 50, "info")
        add_log(
            assessment_id,
            f"Assessment Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "info",
        )
        add_log(
            assessment_id, f"Repositories to analyze: {len(repo_urls)}", "info"
        )

        for i, url in enumerate(repo_urls, 1):
            add_log(assessment_id, f"  [{i}] {url}", "info")

        add_log(assessment_id, "=" * 50, "info")
        add_log(
            assessment_id, "Initializing LangGraph agent pipeline...", "processing"
        )

        # Allow event loop to process other tasks (like stop requests)
        await asyncio.sleep(0.1)

        # Initialize agents
        agents = LangGraphAgents()
        add_log(assessment_id, "LangGraph agents initialized ✓", "success")
        assessments[assessment_id]["api_calls"] += 1

        # Check stop after initialization
        await asyncio.sleep(0.1)
        if is_stopped():
            add_log(assessment_id, "⛔ Assessment stopped by user", "warning")
            return
        
        import uuid
        
        unique_suffix = str(uuid.uuid4())[:8]
        real_candidate_id = f"candidate_{unique_suffix}"
        
        logger.info(f"👤 Generated New Candidate ID: {real_candidate_id}")

        # Initialize state
        state = CandidateAssessmentState(
            candidate_id=real_candidate_id,
            repo_urls=repo_urls,
            current_phase="ingestion",
        )

        total_projects = len(repo_urls)

        # Process each project
        for idx, repo_url in enumerate(repo_urls):
            # Check stop before each project
            if is_stopped():
                add_log(assessment_id, "⛔ Assessment stopped by user", "warning")
                return

            assessments[assessment_id]["current_phase"] = "ingestion"
            assessments[assessment_id]["active_agent"] = "Ingestion"
            assessments[assessment_id]["current_project"] = idx + \
                1  # Track which project we're on
            add_log(
                assessment_id,
                f"📦 Processing repository {idx + 1}/{total_projects}: {repo_url}",
                "info",
            )

            # Ingestion phase
            start_time = time.time()
            add_log(
                assessment_id, f"Cloning and indexing {repo_url}...", "processing", "Ingestion"
            )

            # Allow UI to update before blocking operation
            await asyncio.sleep(0.1)

            db = DatabaseManager()
            os.environ["GOOGLE_API_KEY"] = os.environ.get(
                "GOOGLE_API_KEY", "dummy")

            # Generate a unique numeric project_id for this repo (timestamp + index)
            parsed_path = urlparse(repo_url).path.strip("/").split("/")
            if len(parsed_path) >= 2:
                project_id = f"{parsed_path[0]}_{parsed_path[1]}" # e.g. farazzashraf_ecommerce
            else:
                project_id = f"project_{int(time.time())}_{idx}" # Fallback
            
            logger.info(f"📂 Project ID set to: {project_id}")

            # Run blocking ingestion in a thread to avoid blocking the event loop
            # prepare_database signature: (repo_url_or_path, repo_type, access_token, embedder_type, is_ollama_embedder,
            # excluded_dirs, excluded_files, included_dirs, included_files, candidate_id, project_id, store_to_qdrant)
            # docs = await asyncio.to_thread(
            #     db.prepare_database,
            #     repo_url,
            #     "github",
            #     None,
            #     "google",
            #     None,
            #     None,
            #     None,
            #     None,
            #     None,
            #     state.candidate_id,
            #     project_id,
            #     True,
            #     assessment_id,
            # )

            # 2. CALL DATABASE (Use Keyword Arguments for safety!)
            docs = await asyncio.to_thread(
                db.prepare_database,
                repo_url_or_path=repo_url,
                repo_type="github",
                access_token=None,
                embedder_type="google",
                candidate_id=state.candidate_id,  # ✅ Passing correct candidate ID
                project_id=project_id,            # ✅ Passing correct project ID
                store_to_qdrant=True,
                assessment_id=assessment_id,
                candidate_emails=candidate_emails    # ✅ Enforce authenticity check
            )

            duration = time.time() - start_time
            assessments[assessment_id]["agent_timings"]["Ingestion"] = duration
            assessments[assessment_id]["api_calls"] += 1
            assessments[assessment_id]["phases_completed"] += 1
            assessments[assessment_id]["active_agent"] = None
            update_progress()
            add_log(
                assessment_id,
                f"✓ Indexed {len(docs)} files in {duration:.1f}s",
                "success",
                "Ingestion",
            )

            # Initialize project state using the unique project_id
            # project_state = ProjectAnalysisState(
            #     project_id=project_id, repo_url=repo_url, docs=docs
            # )

            # 3. FIX AGENT STATE: Pass candidate_id in metadata
            project_state = ProjectAnalysisState(
                project_id=project_id, 
                repo_url=repo_url, 
                docs=docs,
                # 👇 THIS WAS MISSING! The agent needs this to search the DB.
                metadata={
                    "id": state.candidate_id 
                }
            )

            # Agent phases
            agent_phases = [
                (
                    "architect",
                    "Architect",
                    "🏗️ Analyzing project architecture...",
                    agents.architect_node,
                ),
                (
                    "detective",
                    "Detective",
                    "🕵️ Generating assessment questions...",
                    agents.detective_node,
                ),
                (
                    "analyst",
                    "Analyst",
                    "👨‍⚖️ Gathering evidence from codebase...",
                    agents.analyst_node,
                ),
                (
                    "reporter",
                    "Reporter",
                    "📋 Writing assessment report...",
                    agents.reporter_node,
                ),
            ]

            for phase_key, phase_name, description, agent_func in agent_phases:
                # Check if stopped - with async sleep to allow processing
                await asyncio.sleep(0.05)  # Allow UI to update
                if is_stopped():
                    add_log(assessment_id,
                            "⛔ Assessment stopped by user", "warning")
                    return

                # Update phase and active agent BEFORE running
                assessments[assessment_id]["current_phase"] = phase_key
                assessments[assessment_id]["active_agent"] = phase_name
                add_log(assessment_id, description, "processing", phase_name)

                # Force a small delay to let polling catch the new state
                await asyncio.sleep(0.1)

                start_time = time.time()
                project_state = agent_func(project_state)
                duration = time.time() - start_time

                # Clear active agent after completion
                assessments[assessment_id]["active_agent"] = None

                assessments[assessment_id]["agent_timings"][
                    f"{phase_name}_{idx}"
                ] = duration
                assessments[assessment_id]["api_calls"] += 1
                assessments[assessment_id]["phases_completed"] += 1
                update_progress()

                # Log what was produced
                if phase_name == "Architect":
                    add_log(
                        assessment_id,
                        f"✓ Generated blueprint ({len(project_state.blueprint)} chars)",
                        "success",
                        phase_name,
                    )
                elif phase_name == "Detective":
                    add_log(
                        assessment_id,
                        f"✓ Generated {len(project_state.questions)} questions",
                        "success",
                        phase_name,
                    )
                elif phase_name == "Analyst":
                    add_log(
                        assessment_id,
                        f"✓ Collected evidence from {len(project_state.files_used)} files",
                        "success",
                        phase_name,
                    )
                elif phase_name == "Reporter":
                    add_log(
                        assessment_id,
                        f"✓ Created report ({len(project_state.report)} chars)",
                        "success",
                        phase_name,
                    )

            # Save project
            state.projects.append(project_state)
            assessments[assessment_id]["projects_completed"] = len(
                state.projects)
            add_log(assessment_id, f"✅ Project {idx + 1} complete!", "success")

        # Check if stopped before synthesis
        await asyncio.sleep(0.1)
        if is_stopped():
            add_log(assessment_id, "⛔ Assessment stopped by user", "warning")
            return

        # Synthesis phase - Biographer
        assessments[assessment_id]["current_phase"] = "biographer"
        assessments[assessment_id]["active_agent"] = "Biographer"
        add_log(assessment_id, "🔄 Starting synthesis phase...", "info")
        add_log(
            assessment_id,
            "✍️ Creating professional narrative...",
            "processing",
            "Biographer",
        )

        # Allow UI to update
        await asyncio.sleep(0.1)

        start_time = time.time()
        state = agents.biographer_node(state)
        duration = time.time() - start_time
        assessments[assessment_id]["agent_timings"]["Biographer"] = duration
        assessments[assessment_id]["api_calls"] += 1
        assessments[assessment_id]["phases_completed"] += 1
        assessments[assessment_id]["active_agent"] = None
        update_progress()
        add_log(
            assessment_id,
            f"✓ Created narrative ({len(state.biography)} chars)",
            "success",
            "Biographer",
        )

        # Check stop before encoder
        await asyncio.sleep(0.1)
        if is_stopped():
            add_log(assessment_id, "⛔ Assessment stopped by user", "warning")
            return

        # Encoder phase
        assessments[assessment_id]["current_phase"] = "encoder"
        assessments[assessment_id]["active_agent"] = "Encoder"
        add_log(
            assessment_id, "🔢 Extracting structured data...", "processing", "Encoder"
        )

        # Allow UI to update
        await asyncio.sleep(0.1)

        start_time = time.time()
        state = agents.encoder_node(state)
        duration = time.time() - start_time
        assessments[assessment_id]["agent_timings"]["Encoder"] = duration
        assessments[assessment_id]["api_calls"] += 1
        assessments[assessment_id]["phases_completed"] += 1
        assessments[assessment_id]["active_agent"] = None
        update_progress()

        fields = len(state.encoded_data) if state.encoded_data else 0
        add_log(
            assessment_id,
            f"✓ Extracted {fields} data fields",
            "success",
            "Encoder",
        )

        # Check stop before persistence
        await asyncio.sleep(0.1)
        if is_stopped():
            add_log(assessment_id, "⛔ Assessment stopped by user", "warning")
            return

        # Persistence phase - Save to Supabase and Qdrant
        assessments[assessment_id]["current_phase"] = "persistence"
        assessments[assessment_id]["active_agent"] = "Persistence"
        add_log(
            assessment_id, "💾 Saving to databases (Supabase + Qdrant)...", "processing", "Persistence"
        )

        # Allow UI to update
        await asyncio.sleep(0.1)

        start_time = time.time()
        state = agents.persistence_node(state)
        duration = time.time() - start_time
        assessments[assessment_id]["agent_timings"]["Persistence"] = duration
        assessments[assessment_id]["phases_completed"] += 1
        assessments[assessment_id]["active_agent"] = None
        update_progress()

        persistence_status = state.metadata.get(
            "persistence_status", "unknown")
        persistence_errors = state.metadata.get("persistence_errors", [])
        
        if persistence_status == "success":
            add_log(
                assessment_id,
                f"✓ Data persisted to Supabase & Qdrant in {duration:.1f}s",
                "success",
                "Persistence",
            )
        elif persistence_status == "partial":
            add_log(
                assessment_id,
                f"⚠️ Partial save in {duration:.1f}s - Errors: {', '.join(persistence_errors)}",
                "warning",
                "Persistence",
            )
        elif persistence_status == "skipped":
            add_log(
                assessment_id,
                "⚠️ Persistence skipped - database not available",
                "warning",
                "Persistence",
            )
        else:
            add_log(
                assessment_id,
                f"⚠️ Persistence failed: {', '.join(persistence_errors) if persistence_errors else persistence_status}",
                "warning",
                "Persistence",
            )

        # Complete
        assessments[assessment_id]["current_phase"] = "complete"
        assessments[assessment_id]["status"] = "complete"
        assessments[assessment_id]["result"] = {
            "candidate_id": state.candidate_id,
            "biography": state.biography,
            "encoded_data": state.encoded_data,
            "projects": [
                {
                    "url": p.repo_url,
                    "blueprint": p.blueprint,
                    "questions": p.questions,
                    "evidence": p.evidence,
                    "report": p.report,
                    "files_used": list(p.files_used),
                }
                for p in state.projects
            ],
        }

        add_log(assessment_id, "=" * 50, "success")
        add_log(assessment_id, "✅ Assessment Complete!", "success")
        add_log(assessment_id, "=" * 50, "success")

    except asyncio.CancelledError:
        # Task was cancelled (stop requested)
        logger.info(f"Assessment {assessment_id} cancelled")
        if assessment_id in assessments:
            assessments[assessment_id]["status"] = "stopped"
            assessments[assessment_id]["errors"].append("cancelled")
            add_log(assessment_id, "⛔ Assessment cancelled", "warning")
        raise
    except Exception as e:
        logger.error(f"Assessment error: {e}", exc_info=True)
        if assessment_id in assessments:
            assessments[assessment_id]["status"] = "error"
            assessments[assessment_id]["errors"].append(str(e))
            add_log(assessment_id, f"ERROR: {str(e)}", "error")
    finally:
        # Cleanup task and lock tracking
        tasks.pop(assessment_id, None)
        assessment_locks.pop(assessment_id, None)


# ============================================================================
# WEB ROUTES
# ============================================================================


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})


# ============================================================================
# API ENDPOINTS
# ============================================================================


@app.post("/api/assessments", response_model=dict)
async def create_assessment(request: AssessmentRequest):
    """Start a new assessment."""
    assessment_id = str(uuid.uuid4())[:8]

    assessments[assessment_id] = {
        "id": assessment_id,
        "status": "pending",
        "current_phase": "pending",
        "active_agent": None,  # Currently running agent name
        "repo_urls": request.repo_urls,
        "candidate_name": request.candidate_name,
        "start_time": time.time(),
        "projects_completed": 0,
        "current_project": 0,  # Which project is currently being processed
        "total_projects": len(request.repo_urls),
        "phases_completed": 0,
        # 5 phases per project + 2 synthesis
        "total_phases": len(request.repo_urls) * 5 + 2,
        "progress": 0,
        "logs": [],
        "agent_timings": {},
        "api_calls": 0,
        "errors": [],
        "result": None,
    }

    # Create per-assessment lock and start background task (tracked)
    assessment_locks[assessment_id] = asyncio.Lock()
    task = asyncio.create_task(run_assessment(
        assessment_id, request.repo_urls, request.candidate_emails))
    tasks[assessment_id] = task

    return {"assessment_id": assessment_id, "message": "Assessment started"}


@app.get("/api/assessments/{assessment_id}")
async def get_assessment_status(assessment_id: str):
    """Get current assessment status."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    data = assessments[assessment_id]
    elapsed = int(time.time() - data["start_time"])

    # Use the tracked progress instead of calculating from projects_completed
    progress = data.get("progress", 0)

    return {
        "assessment_id": assessment_id,
        "status": data["status"],
        "current_phase": data["current_phase"],
        "active_agent": data.get("active_agent"),
        "progress": progress,
        "projects_completed": data["projects_completed"],
        "current_project": data.get("current_project", 0),
        "total_projects": data["total_projects"],
        "elapsed_seconds": elapsed,
        "logs": data["logs"][-50:],  # Last 50 logs
        "agent_timings": data["agent_timings"],
        "api_calls": data["api_calls"],
        "errors": data["errors"],
    }


@app.get("/api/assessments/{assessment_id}/result")
async def get_assessment_result(assessment_id: str):
    """Get completed assessment results."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    data = assessments[assessment_id]
    if data["status"] != "complete":
        raise HTTPException(status_code=400, detail="Assessment not complete")

    elapsed = int(time.time() - data["start_time"])

    return {
        "assessment_id": assessment_id,
        **data["result"],
        "metadata": {
            "total_projects": data["total_projects"],
            "assessment_engine": "LangGraph-6-Agent",
            "completion_time_seconds": elapsed,
            "api_calls": data["api_calls"],
            "agent_timings": data["agent_timings"],
        },
    }


# @app.post("/api/match_project")
# async def api_match_project(body: dict = Body(...)):
#     """Match a posted project to vetted candidates using the LangGraph agent."""
#     project_name = body.get("project_name", "")
#     description = body.get("project_description", "")
#     requirements = body.get("project_requirements", "")
#     skills = [s.strip() for s in requirements.splitlines() if s.strip()] or None

#     job_text = f"{project_name}\n\n{description}\n\nRequirements:\n{requirements}"

#     min_vetted = int(body.get("min_vetted_score", 50))
#     top_k = int(body.get("top_k", 10))
#     qdrant_per_candidate = int(body.get("qdrant_per_candidate", 10))

#     result = match_project(
#         job_text=job_text,
#         required_skills=skills,
#         min_vetted_score=min_vetted,
#         top_k=top_k,
#         qdrant_per_candidate=qdrant_per_candidate,
#     )

#     return JSONResponse(content=result)


# @app.post("/api/jobs/shortlist")
# async def api_jobs_shortlist(body: dict = Body(...)):
#     """Compatibility endpoint: forward legacy /api/jobs/shortlist to match_project."""
#     # Accept common legacy keys used by older clients
#     payload = {
#         "project_name": body.get("project_name") or body.get("title") or body.get("job_title", ""),
#         "project_description": body.get("project_description") or body.get("description") or body.get("job_text", ""),
#         "project_requirements": body.get("project_requirements") or body.get("requirements") or body.get("tech_filter", ""),
#         "min_vetted_score": body.get("min_vetted_score") or (body.get("sql_constraints") or {}).get("min_score", 50),
#         "top_k": body.get("top_k", 10),
#         "qdrant_per_candidate": body.get("qdrant_per_candidate", 10),
#     }

#     return await api_match_project(payload)


@app.get("/api/assessments/{assessment_id}/logs")
async def get_assessment_logs(assessment_id: str):
    """Get all assessment logs."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    return {"logs": assessments[assessment_id]["logs"]}


@app.post("/api/assessments/{assessment_id}/stop")
async def stop_assessment(assessment_id: str):
    """Stop a running assessment."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    data = assessments[assessment_id]
    if data["status"] == "running":
        # Get current agent info for feedback
        active_agent = data.get("active_agent", "Unknown")
        current_phase = data.get("current_phase", "unknown")

        data["status"] = "stopping"  # Intermediate state
        data["current_phase"] = "stopping"

        if active_agent:
            add_log(
                assessment_id, f"⏳ Stop requested - {active_agent} agent will finish current task...", "warning")
        else:
            add_log(
                assessment_id, "⏳ Stop requested - stopping after current operation...", "warning")

        # Attempt to cancel the background task if tracked
        task = tasks.get(assessment_id)
        if task and not task.done():
            task.cancel()
            add_log(
                assessment_id, "⏳ Stop requested - cancelling background task...", "warning")

        # Also attempt to kill any ongoing git clone subprocesses registered by data_pipeline
        try:
            api.data_pipeline.kill_clone_processes(assessment_id)
        except Exception:
            pass

        # Set to stopped (the background task may still perform cleanup)
        data["status"] = "stopped"
        add_log(assessment_id, "⛔ Assessment stopped by user", "warning")

        return {
            "message": "Assessment stopping",
            "active_agent": active_agent,
            "note": f"The {active_agent} agent will complete its current task before stopping." if active_agent else "Stopping after current operation."
        }
    elif data["status"] == "stopping":
        return {"message": "Assessment is already stopping", "status": "stopping"}
    else:
        raise HTTPException(
            status_code=400, detail=f"Assessment is not running (status: {data['status']})")


@app.delete("/api/assessments/{assessment_id}")
async def delete_assessment(assessment_id: str):
    """Delete an assessment."""
    if assessment_id not in assessments:
        raise HTTPException(status_code=404, detail="Assessment not found")

    # Cancel and cleanup any running task and lock
    task = tasks.pop(assessment_id, None)
    if task and not task.done():
        try:
            task.cancel()
        except Exception:
            pass
    assessment_locks.pop(assessment_id, None)
    del assessments[assessment_id]
    return {"message": "Assessment deleted"}


@app.get("/api/assessments")
async def list_assessments():
    """List all assessments."""
    return {
        "assessments": [
            {
                "id": data["id"],
                "status": data["status"],
                "current_phase": data["current_phase"],
                "total_projects": data["total_projects"],
                "projects_completed": data["projects_completed"],
            }
            for data in assessments.values()
        ]
    }

# ============================================================================
# WEBSOCKET
# ============================================================================


@app.websocket("/ws/{assessment_id}")
async def websocket_endpoint(websocket: WebSocket, assessment_id: str):
    """WebSocket endpoint for real-time updates."""
    await websocket.accept()

    if assessment_id not in websocket_connections:
        websocket_connections[assessment_id] = []
    websocket_connections[assessment_id].append(websocket)

    try:
        while True:
            # Send periodic updates
            if assessment_id in assessments:
                data = assessments[assessment_id]
                await websocket.send_json(
                    {
                        "type": "status",
                        "status": data["status"],
                        "current_phase": data["current_phase"],
                        "progress": (
                            data["projects_completed"] / data["total_projects"]
                        )
                        * 100
                        if data["total_projects"] > 0
                        else 0,
                        "logs": data["logs"][-10:],
                        "agent_timings": data["agent_timings"],
                    }
                )
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        if assessment_id in websocket_connections:
            websocket_connections[assessment_id].remove(websocket)
            
@app.get("/client", response_class=HTMLResponse)
async def client(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("client.html", {"request": request})


# ============================================================================
# RUN SERVER
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)