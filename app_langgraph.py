"""
Streamlit Application using LangGraph Multi-Agent Workflow
Vetted.ai: Graduate Skill Assessment with LangGraph Backend
Enhanced UI/UX with progress tracking, real-time updates, and professional dashboard
"""

# Standard library imports
import json
import logging
import os
import time
from datetime import datetime
from io import BytesIO
import threading
from typing import Dict, List, Any, Optional

# Third-party imports
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# Local imports
from api.data_pipeline import DatabaseManager
from adalflow.core.types import Document
from langgraph_agents import (
    get_assessment_workflow,
    CandidateAssessmentState,
    ProjectAnalysisState,
    LangGraphAgents
)
import api.data_pipeline
from api.data_pipeline import count_tokens, MAX_EMBEDDING_TOKENS
from api.config import configs
import glob

# --- CONFIGURATION ---
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Vetted.ai | LangGraph Edition",
    layout="wide",
    page_icon="🛡️",
    initial_sidebar_state="expanded"
)

# Logger setup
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


def enhanced_read_all_documents(path: str, embedder_type: str = None, is_ollama_embedder: bool = None,
                                excluded_dirs: List[str] = None, excluded_files: List[str] = None,
                                included_dirs: List[str] = None, included_files: List[str] = None):
    """Recursively reads all documents with sophisticated filtering AND notebook parsing."""
    if embedder_type is None and is_ollama_embedder is not None:
        embedder_type = 'ollama' if is_ollama_embedder else None

    documents = []

    code_extensions = [".ipynb", ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", ".hpp",
                       ".go", ".rs", ".jsx", ".tsx", ".html", ".css", ".php", ".swift", ".cs", ".sql"]
    doc_extensions = [".md", ".txt", ".rst", ".json", ".yaml", ".yml"]

    DEFAULT_EXCLUDED_DIRS = {
        "node_modules", ".git", "venv", "__pycache__", ".venv",
        "env", "dist", "build", ".next", ".cache"
    }
    DEFAULT_EXCLUDED_FILES = {
        "package-lock.json", "yarn.lock", ".DS_Store"
    }

    use_inclusion_mode = (included_dirs is not None and len(included_dirs) > 0) or \
        (included_files is not None and len(included_files) > 0)

    if use_inclusion_mode:
        final_included_dirs = set(included_dirs) if included_dirs else set()
        final_included_files = set(included_files) if included_files else set()

        logger.info(f"Using inclusion mode")
        logger.info(f"Included directories: {list(final_included_dirs)}")
        logger.info(f"Included files: {list(final_included_files)}")

        included_dirs = list(final_included_dirs)
        included_files = list(final_included_files)
        excluded_dirs = []
        excluded_files = []
    else:
        final_excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
        final_excluded_files = set(DEFAULT_EXCLUDED_FILES)

        try:
            if "file_filters" in configs and "excluded_dirs" in configs["file_filters"]:
                final_excluded_dirs.update(
                    configs["file_filters"]["excluded_dirs"])
            if "file_filters" in configs and "excluded_files" in configs["file_filters"]:
                final_excluded_files.update(
                    configs["file_filters"]["excluded_files"])
        except:
            pass

        if excluded_dirs is not None:
            final_excluded_dirs.update(excluded_dirs)
        if excluded_files is not None:
            final_excluded_files.update(excluded_files)

        excluded_dirs = list(final_excluded_dirs)
        excluded_files = list(final_excluded_files)
        included_dirs = []
        included_files = []

        logger.info(f"Using exclusion mode")
        logger.info(f"Excluded directories: {excluded_dirs}")
        logger.info(f"Excluded files: {excluded_files}")

    logger.info(f"Reading documents from {path}")

    def should_process_file(file_path: str, use_inclusion: bool, included_dirs: List[str],
                            included_files: List[str], excluded_dirs: List[str],
                            excluded_files: List[str]) -> bool:
        file_path_parts = os.path.normpath(file_path).split(os.sep)
        file_name = os.path.basename(file_path)

        if use_inclusion:
            is_included = False

            if included_dirs:
                for included in included_dirs:
                    clean_included = included.strip("./").rstrip("/")
                    if clean_included in file_path_parts:
                        is_included = True
                        break

            if not is_included and included_files:
                for included_file in included_files:
                    if file_name == included_file or file_name.endswith(included_file):
                        is_included = True
                        break

            if not included_dirs and not included_files:
                is_included = True

            return is_included
        else:
            is_excluded = False

            for excluded in excluded_dirs:
                clean_excluded = excluded.strip("./").rstrip("/")
                if clean_excluded in file_path_parts:
                    is_excluded = True
                    break

            if not is_excluded:
                for excluded_file in excluded_files:
                    if file_name == excluded_file:
                        is_excluded = True
                        break

            return not is_excluded

    for ext in code_extensions:
        files = glob.glob(f"{path}/**/*{ext}", recursive=True)
        for file_path in files:
            if not should_process_file(file_path, use_inclusion_mode, included_dirs,
                                       included_files, excluded_dirs, excluded_files):
                continue

            try:
                if file_path.endswith(".ipynb"):
                    content = parse_ipynb(file_path)
                else:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()

                if not content.strip():
                    continue

                relative_path = os.path.relpath(file_path, path)

                is_implementation = (
                    not relative_path.startswith("test_")
                    and not relative_path.startswith("app_")
                    and "test" not in relative_path.lower()
                )

                try:
                    token_count = count_tokens(content, embedder_type)
                    max_tokens = MAX_EMBEDDING_TOKENS * 10
                except:
                    token_count = len(content) // 4
                    max_tokens = 8000

                if token_count > max_tokens:
                    logger.warning(f"Skipping large file {relative_path}: "
                                   f"Token count ({token_count}) exceeds limit")
                    continue

                doc = Document(
                    text=content,
                    meta_data={
                        "file_path": relative_path,
                        "type": ext[1:],
                        "is_code": True,
                        "is_implementation": is_implementation,
                        "title": relative_path,
                        "token_count": token_count,
                    },
                )
                documents.append(doc)

            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

    for ext in doc_extensions:
        files = glob.glob(f"{path}/**/*{ext}", recursive=True)
        for file_path in files:
            if not should_process_file(file_path, use_inclusion_mode, included_dirs,
                                       included_files, excluded_dirs, excluded_files):
                continue

            try:
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                if not content.strip():
                    continue

                relative_path = os.path.relpath(file_path, path)

                try:
                    token_count = count_tokens(content, embedder_type)
                    max_tokens = MAX_EMBEDDING_TOKENS
                except:
                    token_count = len(content) // 4
                    max_tokens = 125000

                if token_count > max_tokens:
                    logger.warning(f"Skipping large file {relative_path}: "
                                   f"Token count ({token_count}) exceeds limit")
                    continue

                doc = Document(
                    text=content,
                    meta_data={
                        "file_path": relative_path,
                        "type": ext[1:],
                        "is_code": False,
                        "is_implementation": False,
                        "title": relative_path,
                        "token_count": token_count,
                    },
                )
                documents.append(doc)

            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")

    logger.info(f"Found {len(documents)} documents")
    return documents


# Patch the api.data_pipeline module to use enhanced document reading
api.data_pipeline.read_all_documents = enhanced_read_all_documents

# ============================================================================
# STYLING (Custom CSS)
# ============================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* Base Typography & Layout */
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: linear-gradient(135deg, #f0f4ff 0%, #ffffff 50%, #f9fafb 100%);
        color: #1e293b;
        line-height: 1.6;
    }

    /* Streamlit overrides for cleaner look */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Theme tokens */
    :root {
        --primary: #4f46e5;
        --primary-dark: #4338ca;
        --secondary: #10b981;
        --accent: #f59e0b;
        --muted: #64748b;
        --surface: #ffffff;
        --surface-alt: #f8fafc;
        --border: rgba(15, 23, 42, 0.1);
        --shadow: rgba(15, 23, 42, 0.08);
    }

    /* Containers */
    .glass-card {
        background: rgba(255, 255, 255, 0.85);
        backdrop-filter: blur(10px);
        border: 1px solid var(--border);
        box-shadow: 0 10px 40px var(--shadow);
        border-radius: 16px;
        padding: 20px;
    }

    /* Hero header - Modern & Clean */
    .hero {
        background: linear-gradient(135deg, #4f46e5 0%, #6366f1 50%, #8b5cf6 100%);
        color: white;
        padding: 32px 28px;
        border-radius: 20px;
        box-shadow: 0 20px 60px rgba(79, 70, 229, 0.3), 0 0 0 1px rgba(255,255,255,0.1) inset;
        margin-bottom: 24px;
    }
    .hero h1 { 
        margin: 8px 0 10px 0; 
        font-weight: 800; 
        font-size: 2.2em;
        letter-spacing: -0.02em;
    }
    .hero p { 
        margin: 0; 
        opacity: 0.95; 
        font-size: 1.05em;
        line-height: 1.5;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(255,255,255,0.2);
        backdrop-filter: blur(10px);
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8em;
        font-weight: 600;
        margin: 4px 6px 4px 0;
        border: 1px solid rgba(255,255,255,0.2);
    }

    /* Phase badges - Clear status indicators */
    .phase-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 10px 16px;
        border-radius: 12px;
        font-weight: 600;
        margin: 6px 4px;
        font-size: 0.9em;
        border: 1.5px solid;
        transition: all 0.2s ease;
    }
    .phase-completed { 
        background: #d1fae5; 
        color: #065f46; 
        border-color: #10b981;
    }
    .phase-active { 
        background: #fef3c7; 
        color: #78350f; 
        border-color: #f59e0b;
        animation: pulse 1.5s infinite; 
        box-shadow: 0 4px 12px rgba(245, 158, 11, 0.2);
    }
    .phase-pending { 
        background: #f1f5f9; 
        color: #475569; 
        border-color: #cbd5e1;
    }
    @keyframes pulse { 
        0%, 100% { opacity: 1; transform: scale(1); } 
        50% { opacity: 0.85; transform: scale(0.98); } 
    }

    /* Score and metrics */
    .score-excellent { color: #16a34a; font-weight: 800; font-size: 1.1em; }
    .score-strong { color: #2563eb; font-weight: 800; font-size: 1.1em; }
    .score-competent { color: #d97706; font-weight: 800; font-size: 1.1em; }
    .score-junior { color: #dc2626; font-weight: 800; font-size: 1.1em; }

    .metrics-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 16px;
        margin: 16px 0;
    }
    .metric-box {
        background: #ffffff;
        border-radius: 16px;
        padding: 20px 16px;
        text-align: center;
        box-shadow: 0 4px 16px var(--shadow);
        border: 1px solid var(--border);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    .metric-box:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .metric-value { 
        font-size: 28px; 
        font-weight: 800; 
        color: var(--primary);
        line-height: 1.2;
        margin-bottom: 4px;
    }
    .metric-label { 
        font-size: 11px; 
        color: var(--muted); 
        letter-spacing: 0.06em; 
        text-transform: uppercase;
        font-weight: 600;
    }

    /* Progress bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #4f46e5 0%, #10b981 100%);
        height: 8px;
    }

    /* Log console - Terminal style */
    .log-console {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #e2e8f0;
        font-family: 'SF Mono', 'Monaco', 'Consolas', 'Courier New', monospace;
        font-size: 13px;
        padding: 20px;
        border-radius: 14px;
        max-height: 450px;
        overflow-y: auto;
        border: 1px solid rgba(100, 116, 139, 0.3);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), inset 0 0 0 1px rgba(255,255,255,0.05);
    }
    .log-console::-webkit-scrollbar { width: 8px; }
    .log-console::-webkit-scrollbar-track { background: rgba(255,255,255,0.05); border-radius: 10px; }
    .log-console::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.15); border-radius: 10px; }
    .log-console::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.25); }
    
    .log-entry { margin: 4px 0; line-height: 1.6; }
    .log-success { color: #4ade80; font-weight: 500; }
    .log-error { color: #f87171; font-weight: 600; }
    .log-warning { color: #fbbf24; font-weight: 500; }
    .log-info { color: #60a5fa; }
    .log-processing { color: #c084fc; font-style: italic; }
    .log-timestamp { color: #94a3b8; margin-right: 8px; font-size: 0.9em; }

    /* Agent cards - Clear status visualization */
    .agent-card {
        background: #ffffff;
        border-radius: 14px;
        padding: 18px 20px;
        margin: 12px 0;
        border-left: 5px solid var(--primary);
        box-shadow: 0 4px 16px var(--shadow);
        border: 1px solid var(--border);
        border-left-width: 5px;
        transition: all 0.3s ease;
    }
    .agent-card:hover {
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
        transform: translateX(2px);
    }
    .agent-card-active { 
        border-left-color: #f59e0b; 
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 50%, #fffbeb 100%);
        box-shadow: 0 8px 24px rgba(245, 158, 11, 0.2);
    }
    .agent-card-complete { 
        border-left-color: #10b981; 
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 50%, #ecfdf5 100%);
    }

    /* Status indicator */
    .status-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
    .status-running { background-color: #f59e0b; animation: blink 1s infinite; }
    .status-complete { background-color: #10b981; }
    .status-error { background-color: #ef4444; }
    .status-pending { background-color: #9ca3af; }
    @keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

    /* Helper chips */
    .chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 12px;
        border-radius: 999px;
        background: #e0e7ff;
        color: #3730a3;
        font-weight: 600;
        font-size: 0.85em;
        margin-right: 6px;
    }

    /* Cards with borders */
    .border-card {
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 18px;
        background: var(--surface);
        box-shadow: 0 4px 16px var(--shadow);
        transition: all 0.2s ease;
    }
    .border-card:hover {
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }

    /* Section headers */
    .section-header {
        font-size: 1.4em;
        font-weight: 700;
        color: #1e293b;
        margin: 24px 0 12px 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }

    /* Info boxes */
    .info-box {
        background: #eff6ff;
        border-left: 4px solid #3b82f6;
        padding: 16px;
        border-radius: 8px;
        margin: 12px 0;
    }
    .success-box {
        background: #ecfdf5;
        border-left: 4px solid #10b981;
        padding: 16px;
        border-radius: 8px;
        margin: 12px 0;
    }
    .warning-box {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 16px;
        border-radius: 8px;
        margin: 12px 0;
    }

    /* Better typography */
    h1, h2, h3, h4, h5, h6 {
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    /* Streamlit native component overrides */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        transition: all 0.2s ease;
        border: 1px solid rgba(0,0,0,0.08);
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.3);
    }

    .stTextArea textarea {
        border-radius: 12px;
        border: 2px solid var(--border);
        font-family: inherit;
    }
    .stTextArea textarea:focus {
        border-color: var(--primary);
        box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1);
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 12px 20px;
        font-weight: 600;
    }

</style>
""", unsafe_allow_html=True)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def initialize_session_state() -> None:
    """Initialize Streamlit session state with default values."""
    if 'workflow' not in st.session_state:
        st.session_state.workflow = get_assessment_workflow()
    if 'assessment_state' not in st.session_state:
        st.session_state.assessment_state = None
    if 'start_time' not in st.session_state:
        st.session_state.start_time = None
    if 'phase_logs' not in st.session_state:
        st.session_state.phase_logs = []
    if 'live_logs' not in st.session_state:
        st.session_state.live_logs = []
    if 'agent_timings' not in st.session_state:
        st.session_state.agent_timings = {}
    if 'current_operation' not in st.session_state:
        st.session_state.current_operation = None
    if 'token_usage' not in st.session_state:
        st.session_state.token_usage = {
            'prompt': 0, 'completion': 0, 'total': 0}
    if 'api_calls' not in st.session_state:
        st.session_state.api_calls = 0
    if 'errors' not in st.session_state:
        st.session_state.errors = []


def add_live_log(message: str, level: str = "info", agent: str = None) -> None:
    """
    Add a live log entry with timestamp and optional agent context.

    Args:
        message: Log message to display
        level: Log level (info, success, error, warning, processing)
        agent: Optional agent name for context
    """
    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    log_entry = {
        'timestamp': timestamp,
        'message': message,
        'level': level,
        'agent': agent
    }
    st.session_state.live_logs.append(log_entry)
    # Keep only last 100 logs to prevent memory issues
    if len(st.session_state.live_logs) > 100:
        st.session_state.live_logs = st.session_state.live_logs[-100:]


def render_live_log_console() -> None:
    """Render the live log console with styled output."""
    if not st.session_state.live_logs:
        return

    log_html = '<div class="log-console">'
    for log in st.session_state.live_logs[-30:]:  # Show last 30 entries
        level_class = f"log-{log['level']}"
        agent_prefix = f"[{log['agent']}] " if log.get('agent') else ""
        log_html += f'<div class="log-entry"><span class="log-timestamp">[{log["timestamp"]}]</span> <span class="{level_class}">{agent_prefix}{log["message"]}</span></div>'
    log_html += '</div>'

    st.markdown(log_html, unsafe_allow_html=True)


def start_agent_timer(agent_name: str) -> float:
    """Start timing an agent's execution."""
    start = time.time()
    st.session_state.agent_timings[agent_name] = {
        'start': start, 'end': None, 'duration': None}
    st.session_state.current_operation = agent_name
    add_live_log(f"Starting {agent_name} agent...", "processing", agent_name)
    return start


def stop_agent_timer(agent_name: str) -> float:
    """Stop timing an agent and return duration."""
    end = time.time()
    if agent_name in st.session_state.agent_timings:
        start = st.session_state.agent_timings[agent_name]['start']
        duration = end - start
        st.session_state.agent_timings[agent_name]['end'] = end
        st.session_state.agent_timings[agent_name]['duration'] = duration
        add_live_log(f"Completed in {duration:.2f}s", "success", agent_name)
        return duration
    return 0.0


def render_agent_timing_card(agent_name: str, icon: str, status: str = "pending") -> None:
    """Render an agent timing card with status indicator."""
    timing = st.session_state.agent_timings.get(agent_name, {})
    duration = timing.get('duration')

    status_dot_class = {
        'complete': 'status-complete',
        'running': 'status-running',
        'error': 'status-error',
        'pending': 'status-pending'
    }.get(status, 'status-pending')

    duration_str = f"{duration:.1f}s" if duration else "—"

    html = f'''
    <div class="agent-card {'agent-card-active' if status == 'running' else 'agent-card-complete' if status == 'complete' else ''}">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <span class="status-dot {status_dot_class}"></span>
                <strong>{icon} {agent_name}</strong>
            </div>
            <div style="text-align: right;">
                <span style="font-size: 1.2em; font-weight: bold;">{duration_str}</span>
            </div>
        </div>
    </div>
    '''
    st.markdown(html, unsafe_allow_html=True)


def render_metrics_summary() -> None:
    """Render a metrics summary panel."""
    elapsed = time.time() - st.session_state.start_time if st.session_state.start_time else 0

    html = f'''
    <div class="metrics-grid">
        <div class="metric-box">
            <div class="metric-value">{int(elapsed)}s</div>
            <div class="metric-label">Total Time</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{st.session_state.api_calls}</div>
            <div class="metric-label">API Calls</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{len(st.session_state.agent_timings)}</div>
            <div class="metric-label">Agents Run</div>
        </div>
        <div class="metric-box">
            <div class="metric-value">{len(st.session_state.errors)}</div>
            <div class="metric-label">Errors</div>
        </div>
    </div>
    '''
    st.markdown(html, unsafe_allow_html=True)


def log_phase(phase_name: str, message: str, status: str = "info") -> str:
    """
    Add log entry with timestamp.

    Args:
        phase_name: Name of the phase
        message: Log message
        status: Status type (info, success, error, warning, processing)

    Returns:
        Formatted log entry
    """
    timestamp = datetime.now().strftime("%H:%M:%S")
    icon_map = {
        "success": "✅",
        "error": "❌",
        "warning": "⚠️",
        "info": "ℹ️",
        "processing": "⚙️"
    }
    icon = icon_map.get(status, "•")
    entry = f"[{timestamp}] {icon} [{phase_name}] {message}"
    st.session_state.phase_logs.append(entry)
    return entry


def render_phase_badge(phase_name: str, status: str):
    """Render colored phase badge"""
    status_class = {
        "completed": "phase-completed",
        "active": "phase-active",
        "pending": "phase-pending"
    }.get(status, "phase-pending")

    return f'<span class="phase-badge {status_class}">{phase_name}</span>'


def render_progress_timeline(phase: str, current_project: int = 0, total_projects: int = 1) -> None:
    """
    Render colored phase timeline with project progress.

    Args:
        phase: Current phase name
        current_project: Current project number (0-indexed)
        total_projects: Total number of projects
    """
    phases = [
        ("📥", "Ingestion", "ingestion"),
        ("🏗️", "Architect", "architect"),
        ("🕵️", "Detective", "detective"),
        ("👨‍⚖️", "Analyst", "analyst"),
        ("📋", "Reporter", "reporter"),
        ("✍️", "Biographer", "biographer"),
        ("🔢", "Encoder", "encoder"),
        ("📊", "Dashboard", "dashboard")
    ]

    current_index = next(
        (i for i, (_, _, key) in enumerate(phases) if key == phase), -1
    )

    # Progress bar for projects
    if total_projects > 1:
        st.write(f"📂 **Project {current_project}/{total_projects}**")
        st.progress(current_project / total_projects)

    # Phase timeline
    cols = st.columns(len(phases))
    for i, (icon, name, _) in enumerate(phases):
        with cols[i]:
            if i < current_index:
                st.markdown(
                    f"<div class='phase-badge phase-completed'>{icon} {name}</div>", unsafe_allow_html=True)
            elif i == current_index:
                st.markdown(
                    f"<div class='phase-badge phase-active'>{icon} {name}</div>", unsafe_allow_html=True)
            else:
                st.markdown(
                    f"<div class='phase-badge phase-pending'>{icon} {name}</div>", unsafe_allow_html=True)


def get_score_color(score: float) -> tuple:
    """
    Determine color coding for score visualization.

    Args:
        score: Score value (0-100)

    Returns:
        Tuple of (hex_color, label)
    """
    if score >= 90:
        return "#10b981", "Exceptional"
    elif score >= 75:
        return "#3b82f6", "Strong"
    elif score >= 60:
        return "#f59e0b", "Competent"
    else:
        return "#ef4444", "Developing"


def render_score_card(score: float, max_score: int = 100) -> None:
    """
    Render an attractive score card with progress bar.

    Args:
        score: Score value
        max_score: Maximum score value (default 100)
    """
    if isinstance(score, (int, float)):
        color, label = get_score_color(score)
        percentage = (score / max_score) * 100

        col1, col2 = st.columns([1, 3])
        with col1:
            st.metric("Score", f"{score:.0f}/{max_score}")
        with col2:
            st.progress(percentage / 100)
            st.caption(f"{label} • {percentage:.0f}% of max")
    else:
        st.warning("Score unavailable")


# --- MAIN UI ---

st.sidebar.title("🎓 Vetted.ai Assessment Engine")

# Initialize session
initialize_session_state()

# Sidebar info
with st.sidebar:
    st.markdown("---")
    st.subheader("📊 Assessment Status")

    if st.session_state.assessment_state:
        state = st.session_state.assessment_state

        # Current status with animation
        if state.current_phase != "complete":
            st.markdown(f"""
            <div style="background: linear-gradient(90deg, #f59e0b, #fbbf24); padding: 10px; border-radius: 8px; color: white; text-align: center;">
                <span class="status-dot status-running"></span>
                <strong>🔄 Processing...</strong>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.success("✅ **Complete!**")

        # Phase and project info
        phase = state.current_phase
        projects_done = len(state.projects)
        total_projects = len(state.repo_urls)

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Phase", phase.title())
        with col2:
            st.metric("Progress", f"{projects_done}/{total_projects}")

        # Elapsed time with live update
        if st.session_state.start_time:
            elapsed = time.time() - st.session_state.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            st.info(f"⏱️ **{minutes:02d}:{seconds:02d}** elapsed")

        # Current operation indicator
        if st.session_state.current_operation:
            st.markdown(f"""
            <div style="background: #fef3c7; padding: 8px; border-radius: 6px; border-left: 3px solid #f59e0b;">
                ⚙️ <strong>Running:</strong> {st.session_state.current_operation}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # Agent Timings Summary
        st.subheader("⏱️ Agent Timings")
        agent_order = ["Ingestion", "Architect", "Detective",
                       "Analyst", "Reporter", "Biographer", "Encoder"]
        for agent in agent_order:
            if agent in st.session_state.agent_timings:
                timing = st.session_state.agent_timings[agent]
                duration = timing.get('duration')
                if duration:
                    st.caption(f"✅ {agent}: **{duration:.1f}s**")
                else:
                    st.caption(f"⏳ {agent}: **running...**")

        # API Call counter
        if st.session_state.api_calls > 0:
            st.markdown("---")
            st.caption(f"🌐 API Calls: **{st.session_state.api_calls}**")

        # Error count
        if st.session_state.errors:
            st.error(f"⚠️ {len(st.session_state.errors)} error(s)")

    else:
        st.info("🟡 Ready for assessment")
        st.caption("Enter repository URLs to begin")

    st.markdown("---")

    # Live Log Panel (collapsible)
    with st.expander("📜 Live Logs", expanded=False):
        if st.session_state.live_logs:
            # Show last 15 log entries
            for log in st.session_state.live_logs[-15:]:
                icon = {"success": "✅", "error": "❌", "warning": "⚠️",
                        "info": "ℹ️", "processing": "⚙️"}.get(log['level'], "•")
                agent = f"[{log['agent']}]" if log.get('agent') else ""
                st.caption(
                    f"`{log['timestamp']}` {icon} {agent} {log['message']}")
        else:
            st.caption("No logs yet...")

    st.markdown("---")

    # Settings
    with st.expander("⚙️ Settings", expanded=False):
        st.caption("**Model Configuration**")
        st.info("Using OpenRouter API with primary + fallback models")
        st.caption("**Primary:** openai/gpt-oss-120b")
        st.caption("**Reasoning:** deepseek-r1t2-chimera")
        st.caption("**Fallback:** mistralai/devstral-2512")
        st.markdown("---")
        st.caption("**Embedder:** Google Semantic")

    st.markdown("---")

    if st.button("🔄 Reset Assessment", type="secondary", use_container_width=True):
        st.session_state.assessment_state = None
        st.session_state.start_time = None
        st.session_state.phase_logs = []
        st.session_state.live_logs = []
        st.session_state.agent_timings = {}
        st.session_state.current_operation = None
        st.session_state.api_calls = 0
        st.session_state.errors = []
        st.rerun()

    st.markdown("---")
    st.caption("© 2026 Vetted.ai • Powered by LangGraph")


st.markdown("""
<div class="hero">
  <div style="display:flex; flex-wrap:wrap; gap:18px; align-items:flex-start;">
    <div style="flex:3; min-width:260px;">
        <div class="pill">LangGraph 6-Agent</div>
        <div class="pill">Real-time telemetry</div>
        <h1 style="margin:6px 0 6px 0;">🛡️ Vetted.ai: Graduate Assessment</h1>
        <p>End-to-end portfolio vetting with clear visibility into every backend step. Architect → Detective → Analyst → Reporter → Biographer → Encoder.</p>
    </div>
    <div style="flex:2; min-width:240px; display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:10px;">
        <div class="border-card">
            <div class="metric-label">Live Telemetry</div>
            <div class="metric-value" style="font-size:18px;">Backend logs & timing</div>
        </div>
        <div class="border-card">
            <div class="metric-label">Agent Timeline</div>
            <div class="metric-value" style="font-size:18px;">Phase-by-phase updates</div>
        </div>
        <div class="border-card">
            <div class="metric-label">Structured Output</div>
            <div class="metric-value" style="font-size:18px;">Profiles • Reports • JSON</div>
        </div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

st.divider()


# ========================================
# PHASE 0: Input - Multiple Projects
# ========================================
if st.session_state.assessment_state is None:
    st.subheader("🚀 Upload Graduate Portfolio")
    st.markdown("Provide 2-5 GitHub repositories for a full-scope assessment.")

    with st.container(border=True):
        col1, col2 = st.columns([3, 2], gap="large")

        with col1:
            st.markdown("#### 📝 Repository URLs")
            repo_input = st.text_area(
                "Enter GitHub URLs",
                placeholder="https://github.com/graduate-name/project-1\nhttps://github.com/graduate-name/project-2\nhttps://github.com/graduate-name/project-3",
                height=150,
                help="One URL per line. Recommended: 3 repos for balanced coverage."
            )
            st.caption(
                "Tip: Include backend + frontend + tooling repos for a well-rounded profile.")

        with col2:
            st.markdown("#### 🔍 What you'll see")
            st.markdown("""
            - ✅ Multi-agent reasoning with live progress
            - 📜 Real-time backend logs and timings
            - 🧠 Biographer narrative + structured JSON
            - 📥 Downloadable reports per project
            """)
            st.markdown("#### 📋 Quick requirements")
            st.caption("• Public GitHub URLs (or accessible via your token)")
            st.caption("• 2-5 repositories (best results: 3)")
            st.caption("• Runtime: ~5-15 minutes depending on size")

    st.divider()

    # Start button
    urls = [url.strip() for url in repo_input.split('\n') if url.strip()]

    col_button, col_info = st.columns([2, 1])
    with col_button:
        start_disabled = not repo_input.strip() or len(urls) > 5
        start_button = st.button(
            "🚀 Start Assessment",
            type="primary",
            use_container_width=True,
            disabled=start_disabled
        )

        if start_button:
            if not urls:
                st.error("❌ Please enter at least one repository URL")
            elif len(urls) > 5:
                st.error("❌ Maximum 5 repositories allowed")
            else:
                # Initialize assessment state
                st.session_state.assessment_state = CandidateAssessmentState(
                    candidate_id=f"candidate_{int(time.time())}",
                    repo_urls=urls,
                    current_phase="ingestion"
                )
                st.session_state.start_time = time.time()
                st.session_state.phase_logs = []
                st.session_state.live_logs = []
                st.session_state.agent_timings = {}
                st.session_state.current_operation = None
                st.session_state.api_calls = 0
                st.session_state.errors = []

                # Initial log entries
                add_live_log("=" * 50, "info")
                add_live_log(
                    f"Assessment Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", "info")
                add_live_log(
                    f"Candidate ID: candidate_{int(time.time())}", "info")
                add_live_log(f"Repositories to analyze: {len(urls)}", "info")
                for i, url in enumerate(urls, 1):
                    add_live_log(f"  [{i}] {url}", "info")
                add_live_log("=" * 50, "info")
                add_live_log(
                    "Initializing LangGraph workflow...", "processing")

                log_phase(
                    "INIT", f"Starting assessment with {len(urls)} repositories", "info")
                st.rerun()

    with col_info:
        if len(urls) == 0:
            st.warning("Enter repository URLs above")
        elif len(urls) < 2:
            st.info(f"{len(urls)} URL(s)\nMin: 2 | Opt: 3")
        elif len(urls) <= 5:
            st.success(f"✅ {len(urls)} URLs ready")
        else:
            st.error(f"Too many! {len(urls)} > 5")


# ========================================
# ASSESSMENT IN PROGRESS
# ========================================
elif st.session_state.assessment_state and st.session_state.assessment_state.current_phase != "complete":
    state = st.session_state.assessment_state

    # Header section with real-time metrics
    st.divider()

    # Top metrics row
    col_progress, col_metrics, col_timer = st.columns([2, 2, 1])

    with col_progress:
        current_project = len(state.projects)
        total_projects = len(state.repo_urls)
        st.markdown(f"### 📂 Project {current_project + 1} of {total_projects}")
        st.progress((current_project) / total_projects)

    with col_metrics:
        render_metrics_summary()

    with col_timer:
        if st.session_state.start_time:
            elapsed = time.time() - st.session_state.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, #667eea, #764ba2); padding: 20px; border-radius: 10px; text-align: center; color: white;">
                <div style="font-size: 2em; font-weight: bold;">{minutes:02d}:{seconds:02d}</div>
                <div style="font-size: 0.8em;">ELAPSED</div>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

    # Progress timeline
    render_progress_timeline(
        state.current_phase, current_project, len(state.repo_urls))

    st.divider()

    # Main processing area with two columns: Process + Live Logs
    col_process, col_logs = st.columns([3, 2])

    with col_process:
        # Main processing
        with st.status(f"🔄 Processing Project {current_project + 1}/{len(state.repo_urls)}", expanded=True) as status:
            try:
                from langgraph_agents import LangGraphAgents
                agents = LangGraphAgents()
                add_live_log("Initialized LangGraph agent pipeline", "success")
                st.session_state.api_calls += 1

                total_projects = len(state.repo_urls)
                processed_count = len(state.projects)

                # ---------------------------------------------------------
                # STEP 1: Process Projects (One by One)
                # ---------------------------------------------------------
                if processed_count < total_projects:
                    current_idx = processed_count
                    repo_url = state.repo_urls[current_idx]

                    st.write(
                        f"### 📂 Project {current_idx + 1}/{total_projects}")
                    st.markdown(f"**Repository:** `{repo_url}`")
                    add_live_log(f"Processing repository: {repo_url}", "info")

                    # Agent Status Dashboard
                    st.markdown("#### 🤖 Agent Pipeline Status")

                    agent_status_container = st.container()

                    # --- Phase 2.1: Ingestion ---
                    with agent_status_container:
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            render_agent_timing_card(
                                "Ingestion", "📥", "running")
                        with col2:
                            start_agent_timer("Ingestion")
                            with st.spinner("🔄 Cloning repository and indexing files..."):
                                add_live_log(
                                    f"Cloning {repo_url}...", "processing", "Ingestion")
                                db = DatabaseManager()
                                os.environ["GOOGLE_API_KEY"] = os.environ.get(
                                    "GOOGLE_API_KEY", "dummy")
                                docs = db.prepare_database(
                                    repo_url, "github", embedder_type="google")
                                st.session_state.api_calls += 1
                            duration = stop_agent_timer("Ingestion")
                            add_live_log(
                                f"Indexed {len(docs)} files from repository", "success", "Ingestion")
                            st.success(
                                f"✅ Found **{len(docs)} files** in {duration:.1f}s")

                    # Initialize Project State
                    project_state = ProjectAnalysisState(
                        project_id=f"project_{current_idx}",
                        repo_url=repo_url,
                        docs=docs
                    )
                    add_live_log(
                        f"Created project state: project_{current_idx}", "info")

                    # --- Phases 2.2-2.5: Agent Chain ---
                    phases_data = [
                        ("🏗️", "Architect", "Analyzing project architecture and structure...",
                         agents.architect_node),
                        ("🕵️", "Detective", "Generating targeted assessment questions...",
                         agents.detective_node),
                        ("👨‍⚖️", "Analyst", "Gathering evidence from codebase...",
                         agents.analyst_node),
                        ("📋", "Reporter", "Writing comprehensive assessment report...",
                         agents.reporter_node),
                    ]

                    for icon, phase_name, desc, agent_func in phases_data:
                        with agent_status_container:
                            col1, col2 = st.columns([1, 4])
                            with col1:
                                render_agent_timing_card(
                                    phase_name, icon, "running")
                            with col2:
                                start_agent_timer(phase_name)
                                add_live_log(desc, "processing", phase_name)
                                with st.spinner(f"🔄 {desc}"):
                                    project_state = agent_func(project_state)
                                    st.session_state.api_calls += 1
                                duration = stop_agent_timer(phase_name)

                                # Show what was produced
                                if phase_name == "Architect":
                                    add_live_log(
                                        f"Generated blueprint ({len(project_state.blueprint)} chars)", "success", phase_name)
                                elif phase_name == "Detective":
                                    add_live_log(
                                        f"Generated {len(project_state.questions)} questions", "success", phase_name)
                                elif phase_name == "Analyst":
                                    add_live_log(
                                        f"Collected evidence from {len(project_state.files_used)} files", "success", phase_name)
                                elif phase_name == "Reporter":
                                    add_live_log(
                                        f"Created report ({len(project_state.report)} chars)", "success", phase_name)

                                st.success(
                                    f"✅ **{phase_name}** complete in {duration:.1f}s")

                    # SAVE PROJECT
                    state.projects.append(project_state)
                    st.session_state.assessment_state = state
                    add_live_log(
                        f"Saved project {current_idx + 1} analysis", "success")

                    st.divider()
                    st.success(
                        f"✅ **Project {current_idx + 1} Complete!** ({len(docs)} files analyzed)")
                    time.sleep(1)
                    st.rerun()

                # ---------------------------------------------------------
                # STEP 2: Synthesis (Once all projects are done)
                # ---------------------------------------------------------
                else:
                    st.markdown("### 🧠 Synthesis Phase")
                    st.info(
                        "All projects analyzed. Creating unified candidate profile...")
                    add_live_log("Starting synthesis phase", "info")

                    # --- Phase 3.1: Biographer ---
                    if state.current_phase != "encoder":
                        col1, col2 = st.columns([1, 4])
                        with col1:
                            render_agent_timing_card(
                                "Biographer", "✍️", "running")
                        with col2:
                            start_agent_timer("Biographer")
                            add_live_log(
                                "Creating professional narrative from all projects...", "processing", "Biographer")
                            with st.spinner("🔄 Writing professional narrative..."):
                                state = agents.biographer_node(state)
                                st.session_state.api_calls += 1
                            duration = stop_agent_timer("Biographer")
                            add_live_log(
                                f"Created narrative ({len(state.biography)} chars)", "success", "Biographer")
                            st.success(
                                f"✅ **Biographer** complete in {duration:.1f}s")

                        state.current_phase = "encoder"
                        st.session_state.assessment_state = state
                        time.sleep(0.5)

                    # --- Phase 3.2: Encoder ---
                    col1, col2 = st.columns([1, 4])
                    with col1:
                        render_agent_timing_card("Encoder", "🔢", "running")
                    with col2:
                        start_agent_timer("Encoder")
                        add_live_log(
                            "Extracting structured data for database...", "processing", "Encoder")
                        with st.spinner("🔄 Extracting structured data..."):
                            state = agents.encoder_node(state)
                            st.session_state.api_calls += 1
                        duration = stop_agent_timer("Encoder")
                        fields = len(
                            state.encoded_data) if state.encoded_data else 0
                        add_live_log(
                            f"Extracted {fields} data fields", "success", "Encoder")
                        st.success(
                            f"✅ **Encoder** complete in {duration:.1f}s")

                    # --- Phase 4: Complete ---
                    state.current_phase = "complete"
                    st.session_state.assessment_state = state
                    st.session_state.current_operation = None
                    add_live_log("Assessment complete!", "success")

                    status.update(label="✅ Assessment Complete!",
                                  state="complete")
                    time.sleep(1)
                    st.rerun()

            except Exception as e:
                logger.error(f"Assessment error: {e}")
                st.session_state.errors.append(str(e))
                add_live_log(f"ERROR: {str(e)}", "error")
                st.error(f"❌ Error: {str(e)}")
                with st.expander("📋 Debug Details", expanded=True):
                    st.code(str(e), language="text")
                    st.markdown("**Stack Trace:**")
                    import traceback
                    st.code(traceback.format_exc(), language="text")
                st.stop()

    with col_logs:
        # Live Log Console
        st.markdown("### 📜 Live Backend Logs")
        st.caption("Real-time view of backend operations")

        # Log level filter
        with st.expander("🔧 Log Settings"):
            show_info = st.checkbox("Show Info", value=True)
            show_processing = st.checkbox("Show Processing", value=True)
            show_success = st.checkbox("Show Success", value=True)

        # Render live logs
        if st.session_state.live_logs:
            render_live_log_console()
        else:
            st.info("Waiting for logs...")

        # Agent timing summary
        st.markdown("### ⏱️ Agent Execution Times")
        if st.session_state.agent_timings:
            for agent, timing in st.session_state.agent_timings.items():
                duration = timing.get('duration')
                if duration:
                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        # Max 30s for visual
                        st.progress(min(duration / 30, 1.0))
                    with col_b:
                        st.caption(f"**{duration:.1f}s**")
                    st.caption(f"{agent}")
        else:
            st.caption("No agents executed yet...")


# ========================================
# FINAL DASHBOARD
# ========================================
elif st.session_state.assessment_state and st.session_state.assessment_state.current_phase == "complete":
    state = st.session_state.assessment_state

    # Header with completion celebration
    st.markdown("---")

    # Success banner
    st.markdown("""
    <div style="background: linear-gradient(135deg, #10b981, #059669); padding: 20px; border-radius: 12px; text-align: center; color: white; margin-bottom: 20px;">
        <h2 style="margin: 0;">✅ Assessment Complete!</h2>
        <p style="margin: 5px 0 0 0; opacity: 0.9;">All projects have been analyzed successfully</p>
    </div>
    """, unsafe_allow_html=True)

    # Summary metrics row
    col_time, col_agents, col_api, col_projects = st.columns(4)

    with col_time:
        if st.session_state.start_time:
            elapsed = time.time() - st.session_state.start_time
            minutes = int(elapsed // 60)
            seconds = int(elapsed % 60)
            st.metric("⏱️ Total Time", f"{minutes}m {seconds}s")

    with col_agents:
        st.metric("🤖 Agents Run", len(st.session_state.agent_timings))

    with col_api:
        st.metric("🌐 API Calls", st.session_state.api_calls)

    with col_projects:
        st.metric("📂 Projects", len(state.projects))

    st.divider()

    # Key Metrics Dashboard
    st.subheader("📊 Graduate Assessment Summary")

    # Get score
    score = state.encoded_data.get('vetted_score', None)
    readiness = state.encoded_data.get('readiness_level', 'unknown')
    portfolio_quality = state.encoded_data.get('portfolio_quality', 'unknown')

    metric_cols = st.columns(4)

    with metric_cols[0]:
        st.metric("📂 Projects Analyzed", len(state.projects))

    with metric_cols[1]:
        if score:
            color, label = get_score_color(score)
            st.markdown(
                f"<div class='score-{label.lower()}'>{score:.0f}/100 • {label}</div>", unsafe_allow_html=True)
            st.metric("Vetted Score", "")
        else:
            st.metric("Vetted Score", "N/A")

    with metric_cols[2]:
        st.metric("Readiness", readiness.replace('_', ' ').title()
                  if isinstance(readiness, str) else 'N/A')

    with metric_cols[3]:
        st.metric("Portfolio Quality", portfolio_quality.title()
                  if isinstance(portfolio_quality, str) else 'N/A')

    st.divider()

    # Tabs for detailed information
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "👤 Professional Profile",
        "📝 Project Reports",
        "📂 Project Analysis",
        "🔢 Structured Data",
        "⚙️ Processing Logs",
        "📥 Export"
    ])

    with tab1:
        st.subheader("👤 Professional Narrative")
        st.markdown("*AI-synthesized professional profile across all projects*")

        col_text, col_download = st.columns([10, 1])
        with col_download:
            bio_buffer = BytesIO(state.biography.encode('utf-8'))
            st.download_button(
                label="📥",
                data=bio_buffer,
                file_name=f"profile_{int(time.time())}.md",
                mime="text/markdown",
                help="Download as Markdown"
            )

        st.markdown(state.biography)

    with tab2:
        st.subheader("📝 Individual Project Reports")
        st.markdown(
            "*Assessment reports from the Reporter Agent for each project*")

        for idx, project in enumerate(state.projects):
            col1, col2, col3 = st.columns([2, 2, 1])

            with col1:
                repo_name = project.repo_url.split('/')[-1][:30]
                st.markdown(f"### Project {idx+1}: {repo_name}")
            with col2:
                st.metric("Files Used", len(project.files_used))
            with col3:
                rep_buffer = BytesIO(project.report.encode('utf-8'))
                st.download_button(
                    label="📥",
                    data=rep_buffer,
                    file_name=f"project_{idx+1}_report.md",
                    mime="text/markdown",
                    key=f"download_report_{idx}",
                    help="Download Report"
                )

            with st.expander(f"📖 Read Report for Project {idx+1}", expanded=idx == 0):
                st.markdown(project.report)

    with tab3:
        st.subheader("📂 Detailed Project Analysis")
        st.markdown("*Blueprint, questions, and evidence for each project*")

        project_tabs = st.tabs([f"Project {i+1}: {state.projects[i].repo_url.split('/')[-1][:20]}"
                               for i in range(len(state.projects))])

        for idx, proj_tab in enumerate(project_tabs):
            with proj_tab:
                project = state.projects[idx]

                # Project metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    unique_files = len(
                        set([d.meta_data.get('file_path', '') for d in project.docs]))
                    st.metric("📄 Unique Files", unique_files)
                with col2:
                    st.metric("❓ Questions", len(project.questions))
                with col3:
                    st.metric("📋 Evidence Files", len(project.files_used))
                with col4:
                    st.metric("💬 Report Length",
                              f"{len(project.report)//100}00 chars")

                st.divider()

                # Analysis sections
                with st.expander("🏗️ Architecture Blueprint", expanded=False):
                    st.markdown(project.blueprint)

                with st.expander("🔍 Assessment Questions", expanded=False):
                    for i, q in enumerate(project.questions, 1):
                        st.write(f"**{i}.** {q}")
                    st.caption(
                        f"Total: {len(project.questions)} questions generated")

                with st.expander("👨‍⚖️ Evidence Analysis", expanded=False):
                    st.markdown(project.evidence)

    with tab4:
        st.subheader("🔢 Structured Candidate Data")
        st.markdown(
            "*Machine-readable data extracted for database and matching engines*")

        # Score visualization
        if score:
            col1, col2 = st.columns(2)
            with col1:
                render_score_card(score)
            with col2:
                col_r, col_p = st.columns(2)
                with col_r:
                    st.metric("Readiness Level",
                              readiness.replace('_', ' ').title())
                with col_p:
                    st.metric("Portfolio Quality", portfolio_quality.title())

        st.divider()

        # Tech Stack and Frameworks
        col_tech, col_frame, col_domain = st.columns(3)

        with col_tech:
            st.markdown("#### 🛠️ Tech Stack")
            for tech in state.encoded_data.get('tech_stack', []):
                st.code(tech, language="text")
            if not state.encoded_data.get('tech_stack'):
                st.caption("No tech stack extracted")

        with col_frame:
            st.markdown("#### 📚 Frameworks")
            for fw in state.encoded_data.get('frameworks', []):
                st.code(fw, language="text")
            if not state.encoded_data.get('frameworks'):
                st.caption("No frameworks extracted")

        with col_domain:
            st.markdown("#### 🎯 Domains")
            for domain in state.encoded_data.get('domains', []):
                st.code(domain, language="text")
            if not state.encoded_data.get('domains'):
                st.caption("No domains extracted")

        st.divider()

        # Strengths and Growth
        col_str, col_growth = st.columns(2)

        with col_str:
            st.markdown("#### 💪 Key Strengths")
            strengths = state.encoded_data.get('primary_strengths', [])
            if strengths:
                for i, strength in enumerate(strengths, 1):
                    st.write(f"**{i}.** {strength}")
            else:
                st.caption("No strengths extracted")

        with col_growth:
            st.markdown("#### 📈 Growth Areas")
            areas = state.encoded_data.get('growth_areas', [])
            if areas:
                for i, area in enumerate(areas, 1):
                    st.write(f"**{i}.** {area}")
            else:
                st.caption("No growth areas identified")

        st.divider()

        # Additional fields
        col_supervision, col_role = st.columns(2)
        with col_supervision:
            supervision = state.encoded_data.get(
                'supervision_level', 'unknown')
            st.markdown(
                f"**Supervision Level:** `{supervision.replace('_', ' ').title()}`")
        with col_role:
            role = state.encoded_data.get('ideal_team_role', 'Not specified')
            st.markdown(f"**Ideal Role:** `{role}`")

        st.divider()

        # Raw JSON
        st.markdown("#### 📄 Raw JSON Export")
        json_buffer = BytesIO(json.dumps(
            state.encoded_data, indent=2).encode('utf-8'))
        st.download_button(
            label="📥 Download JSON",
            data=json_buffer,
            file_name=f"encoded_data_{int(time.time())}.json",
            mime="application/json",
            use_container_width=True
        )

        with st.expander("View JSON Data"):
            st.code(json.dumps(state.encoded_data, indent=2), language="json")

    with tab5:
        st.subheader("⚙️ Processing Details & Logs")
        st.markdown(
            "*Complete visibility into backend operations during assessment*")

        # Processing Summary Cards
        st.markdown("#### 📊 Execution Summary")

        col_exec1, col_exec2, col_exec3, col_exec4 = st.columns(4)

        total_time = time.time() - st.session_state.start_time if st.session_state.start_time else 0

        with col_exec1:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{int(total_time)}s</div>
                <div class="metric-label">Total Runtime</div>
            </div>
            """, unsafe_allow_html=True)

        with col_exec2:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{len(st.session_state.agent_timings)}</div>
                <div class="metric-label">Agents Executed</div>
            </div>
            """, unsafe_allow_html=True)

        with col_exec3:
            st.markdown(f"""
            <div class="metric-box">
                <div class="metric-value">{st.session_state.api_calls}</div>
                <div class="metric-label">API Calls</div>
            </div>
            """, unsafe_allow_html=True)

        with col_exec4:
            error_count = len(st.session_state.errors)
            st.markdown(f"""
            <div class="metric-box" style="{'border: 2px solid #ef4444;' if error_count > 0 else ''}">
                <div class="metric-value" style="{'color: #ef4444;' if error_count > 0 else ''}">{error_count}</div>
                <div class="metric-label">Errors</div>
            </div>
            """, unsafe_allow_html=True)

        st.divider()

        # Agent Timing Breakdown
        st.markdown("#### ⏱️ Agent Execution Timeline")

        if st.session_state.agent_timings:
            # Create timing visualization
            agent_names = list(st.session_state.agent_timings.keys())
            durations = [st.session_state.agent_timings[a].get(
                'duration', 0) or 0 for a in agent_names]

            # Bar chart style display
            max_duration = max(durations) if durations else 1

            for agent, duration in zip(agent_names, durations):
                col_name, col_bar, col_time = st.columns([2, 5, 1])
                with col_name:
                    icon_map = {
                        "Ingestion": "📥", "Architect": "🏗️", "Detective": "🕵️",
                        "Analyst": "👨‍⚖️", "Reporter": "📋", "Biographer": "✍️", "Encoder": "🔢"
                    }
                    st.markdown(f"**{icon_map.get(agent, '🤖')} {agent}**")
                with col_bar:
                    st.progress(duration / max(max_duration, 0.1))
                with col_time:
                    st.caption(f"**{duration:.1f}s**")

            # Total time
            total_agent_time = sum(durations)
            st.info(
                f"⏱️ **Total Agent Processing Time:** {total_agent_time:.1f}s")
        else:
            st.caption("No timing data available")

        st.divider()

        # Complete Log History
        st.markdown("#### 📜 Complete Log History")

        if st.session_state.live_logs:
            # Export logs button
            log_export = "\n".join([
                f"[{log['timestamp']}] [{log.get('agent', 'SYSTEM')}] [{log['level'].upper()}] {log['message']}"
                for log in st.session_state.live_logs
            ])
            st.download_button(
                label="📥 Download Logs",
                data=log_export,
                file_name=f"assessment_logs_{int(time.time())}.txt",
                mime="text/plain"
            )

            # Render full log console
            render_live_log_console()

            st.caption(f"Total log entries: {len(st.session_state.live_logs)}")
        else:
            st.info("No logs recorded during this session")

        st.divider()

        # Error Details (if any)
        if st.session_state.errors:
            st.markdown("#### ❌ Error Details")
            for i, error in enumerate(st.session_state.errors, 1):
                with st.expander(f"Error #{i}", expanded=True):
                    st.error(error)

        # Session State Debug (collapsed)
        with st.expander("🔧 Debug: Session State", expanded=False):
            st.json({
                "candidate_id": state.candidate_id,
                "current_phase": state.current_phase,
                "repo_urls": state.repo_urls,
                "projects_count": len(state.projects),
                "api_calls": st.session_state.api_calls,
                "agent_timings": {k: v.get('duration', 0) for k, v in st.session_state.agent_timings.items()},
                "total_logs": len(st.session_state.live_logs),
                "errors": st.session_state.errors
            })

    with tab6:
        st.subheader("📥 Export Complete Assessment")
        st.markdown(
            "Download the complete assessment package for archival or external review")

        export_data = {
            "candidate_id": state.candidate_id,
            "assessment_date": datetime.now().isoformat(),
            "biography": state.biography,
            "encoded_data": state.encoded_data,
            "projects": [
                {
                    "url": project.repo_url,
                    "blueprint": project.blueprint,
                    "questions": project.questions,
                    "evidence": project.evidence,
                    "report": project.report,
                    "files_used": list(project.files_used)
                }
                for project in state.projects
            ],
            "metadata": {
                "total_projects": len(state.projects),
                "assessment_engine": "LangGraph-6-Agent",
                "completion_time_seconds": int(time.time() - st.session_state.start_time) if st.session_state.start_time else 0,
                "api_calls": st.session_state.api_calls,
                "agent_timings": {k: v.get('duration', 0) for k, v in st.session_state.agent_timings.items()},
                "errors": st.session_state.errors
            },
            "processing_logs": [
                {
                    "timestamp": log['timestamp'],
                    "level": log['level'],
                    "agent": log.get('agent'),
                    "message": log['message']
                }
                for log in st.session_state.live_logs
            ]
        }

        # Export buttons
        col1, col2, col3 = st.columns(3)

        with col1:
            export_buffer = BytesIO(json.dumps(
                export_data, indent=2).encode('utf-8'))
            st.download_button(
                label="📦 Complete Package (JSON)",
                data=export_buffer,
                file_name=f"assessment_{int(time.time())}.json",
                mime="application/json",
                use_container_width=True
            )

        with col2:
            csv_data = pd.DataFrame([{
                'field': k,
                'value': str(v)[:100]
            } for k, v in state.encoded_data.items()])
            csv_buffer = BytesIO(csv_data.to_csv(index=False).encode('utf-8'))
            st.download_button(
                label="📊 Data as CSV",
                data=csv_buffer,
                file_name=f"assessment_data_{int(time.time())}.csv",
                mime="text/csv",
                use_container_width=True
            )

        with col3:
            md_content = f"""# Assessment Report: {state.candidate_id}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Summary
- Projects: {len(state.projects)}
- Score: {score}/100
- Readiness: {readiness}

## Professional Profile
{state.biography}

## Encoded Data
```json
{json.dumps(state.encoded_data, indent=2)}
```
"""
            md_buffer = BytesIO(md_content.encode('utf-8'))
            st.download_button(
                label="📄 Report as Markdown",
                data=md_buffer,
                file_name=f"assessment_report_{int(time.time())}.md",
                mime="text/markdown",
                use_container_width=True
            )

        st.info(
            "✅ All assessment data is ready for download. Choose your preferred format above.")

    # Reset button
    st.divider()
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔄 Assess Another Graduate", use_container_width=True, type="secondary"):
            st.session_state.assessment_state = None
            st.session_state.start_time = None
            st.session_state.phase_logs = []
            st.session_state.live_logs = []
            st.session_state.agent_timings = {}
            st.session_state.current_operation = None
            st.session_state.api_calls = 0
            st.session_state.errors = []
            st.rerun()
