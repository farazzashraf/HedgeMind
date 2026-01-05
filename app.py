import streamlit as st
import os
import json
import logging
import glob
import time
from groq import Groq
from openai import OpenAI
from dotenv import load_dotenv
from io import BytesIO
from adalflow.core.types import Document
from typing import Dict, Any
from adalflow.core.types import Document, List
from api.config import configs

# --- IMPORTS ---
from api.data_pipeline import DatabaseManager
import api.data_pipeline
from agent_workflow import AgentWorkflow

logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
load_dotenv()
st.set_page_config(page_title="Vetted.ai | Agentic CTO",
                   layout="wide", page_icon="🛡️")

# --- UTILITY FUNCTIONS ---


def render_progress_timeline(current_phase):
    """Visual progress indicator using native Streamlit components"""
    phases = [
        ("📥", "Portfolio Scan", "ingestion"),
        ("🏗️", "Skills Analysis", "blueprint"),
        ("🕵️", "Deep Assessment", "questions"),
        ("👨‍⚖️", "Evidence Review", "evidence"),
        ("✍️", "Narrative Profile", "biography"),
        ("�", "Data Encoding", "encoder"),
        ("�📊", "Final Report", "final_report")
    ]

    current_index = next(
        (i for i, (_, _, key) in enumerate(phases) if key == current_phase), -1)

    # Use Streamlit columns for timeline
    cols = st.columns(len(phases))
    for i, (icon, name, _) in enumerate(phases):
        with cols[i]:
            if i < current_index:
                st.success(f"{icon}")
                st.caption(f"~~{name}~~")
            elif i == current_index:
                st.info(f"{icon}")
                st.caption(f"**{name}**")
            else:
                st.write(f"{icon}")
                st.caption(name)


def get_current_phase():
    """Determine which phase we're in"""
    if 'final_report' in st.session_state:
        return 'final_report'
    elif 'encoded_data' in st.session_state:
        return 'encoder'
    elif 'biography' in st.session_state:
        return 'biography'
    elif 'evidence' in st.session_state:
        return 'evidence'
    elif 'questions' in st.session_state:
        return 'questions'
    elif 'blueprint' in st.session_state:
        return 'blueprint'
    elif 'docs' in st.session_state:
        return 'ingestion'
    return None

# --- PATCHING (Keep existing logic) ---


def parse_ipynb(file_path):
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


api.data_pipeline.read_all_documents = enhanced_read_all_documents

# --- MAIN UI ---

st.sidebar.title("🎓 Graduate Assessment")
google_key = os.environ.get("GOOGLE_API_KEY")
groq_key = os.environ.get("GROQ_API_KEY")
openrouter_key = os.environ.get("OPENROUTER_API_KEY")

# Initialize OpenRouter client
if openrouter_key:
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=openrouter_key
    )
else:
    st.sidebar.error("⚠️ OPENROUTER_API_KEY not found in environment!")
    openrouter_client = None

# Sidebar info
with st.sidebar:
    st.subheader("📊 Assessment Status")
    if get_current_phase():
        st.success("✅ Analysis Running")

        # Show project progress if in multi-project mode
        if 'repo_urls' in st.session_state:
            total_projects = len(st.session_state.repo_urls)
            current_idx = st.session_state.get('current_project_index', 0)
            completed_projects = len(
                st.session_state.get('project_reports', {}))

            st.caption(
                f"**Project {completed_projects + 1} of {total_projects}**")
            if completed_projects < total_projects:
                st.caption(
                    f"URL: {st.session_state.repo_urls[current_idx][:50]}...")

        st.caption(
            f"Phase: **{get_current_phase().replace('_', ' ').title()}**")
    else:
        st.info("⏸️ Ready to assess")

    st.divider()

    if st.button("🔄 Reset Assessment", type="secondary", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    if get_current_phase():
        st.divider()
        st.subheader("📈 Progress")

        # Per-project phases
        per_project_phases = ['ingestion',
                              'blueprint', 'questions', 'evidence']
        # Synthesis phases (run once after all projects)
        synthesis_phases = ['biography', 'encoder', 'final_report']
        all_phases = per_project_phases + synthesis_phases

        current = get_current_phase()

        # Calculate overall progress
        if 'repo_urls' in st.session_state:
            total_projects = len(st.session_state.repo_urls)
            completed_projects = len(
                st.session_state.get('project_reports', {}))

            if current in synthesis_phases:
                # Synthesis phase - all projects done
                synthesis_index = synthesis_phases.index(current)
                per_project_progress = 1.0  # 100% of per-project phases
                synthesis_progress = (synthesis_index + 1) / \
                    len(synthesis_phases)
                combined_progress = (
                    per_project_progress + synthesis_progress) / 2
                progress = combined_progress
            else:
                # Per-project phase
                project_phase_index = per_project_phases.index(
                    current) if current in per_project_phases else 0
                project_progress = (project_phase_index + 1) / \
                    len(per_project_phases)
                overall_projects_progress = (
                    completed_projects + project_progress) / total_projects
                progress = overall_projects_progress
        else:
            progress = (all_phases.index(current) + 1) / \
                len(all_phases) if current in all_phases else 0

        st.progress(progress)
        st.caption(f"{int(progress * 100)}% Complete")

st.title("🛡️ Vetted.ai: Graduate Skill Assessment")
st.caption("AI-powered portfolio analysis for freelance talent matching")

# Show progress timeline if agents are running
if get_current_phase():
    st.divider()
    render_progress_timeline(get_current_phase())
    st.divider()

# ========================================
# PHASE 0: Repository Input (Multiple Projects)
# ========================================
if 'repo_urls' not in st.session_state:
    st.subheader("🚀 Analyze Graduate Portfolio")
    st.caption(
        "Enter 3 portfolio projects to comprehensively assess candidate capabilities")

    col1, col2 = st.columns([3, 1])

    with col1:
        repo_input = st.text_area(
            "Portfolio Project Repository URLs",
            placeholder="https://github.com/graduate-name/project-1\nhttps://github.com/graduate-name/project-2\nhttps://github.com/graduate-name/project-3\n\nEnter one URL per line (recommend 3 projects)",
            height=150,
            help="Enter GitHub repository URLs - one per line. Best results with 3 diverse projects showing different skills"
        )

    with col2:
        st.info("**Assessment Info**\n\n• Multiple projects\n• Public repos required\n• Per-project analysis\n• Synthesized candidate profile\n• 5-15 min analysis")

    if st.button("🚀 Start Assessment", type="primary", use_container_width=True, disabled=not repo_input.strip()):
        # Parse URLs
        urls = [url.strip() for url in repo_input.split('\n') if url.strip()]

        if len(urls) == 0:
            st.error("Please enter at least one repository URL")
        elif len(urls) > 5:
            st.error("Please enter no more than 5 repositories")
        else:
            st.session_state.repo_urls = urls
            st.session_state.project_reports = {}  # Store results per project
            st.session_state.current_project_index = 0
            st.session_state.start_time = time.time()
            st.rerun()

# ========================================
# PHASE 1: Gatekeeper (Ingestion) - Per Project Loop

# ========================================
elif 'repo_urls' in st.session_state and st.session_state.get('current_project_index', 0) < len(st.session_state.repo_urls):
    # Per-Project Processing Loop (Phase 2: Subphases 2.1-2.5)

    current_idx = st.session_state.current_project_index
    current_repo_url = st.session_state.repo_urls[current_idx]
    project_key = f"project_{current_idx}"

    # Initialize project storage if needed
    if project_key not in st.session_state:
        st.session_state[project_key] = {}

    project_data = st.session_state[project_key]

    # Display which project we're on
    st.info(
        f"📊 **Project {current_idx + 1} of {len(st.session_state.repo_urls)}** - {current_repo_url}")

    # ========================================
    # PHASE 2.1: Ingestion
    # ========================================
    if 'docs' not in project_data:
        st.subheader("📥 Phase 2.1: Ingestion")
        st.caption(f"Scanning project {current_idx + 1}...")

        with st.status("📥 Processing Portfolio...", expanded=True) as status:
            st.write("🔍 Cloning repository...")
            os.environ["GOOGLE_API_KEY"] = google_key
            if "OPENAI_API_KEY" not in os.environ:
                os.environ["OPENAI_API_KEY"] = "dummy"

            st.write("📚 Parsing files and generating embeddings...")
            db = DatabaseManager()

            progress_bar = st.progress(0)
            for i in range(100):
                time.sleep(0.02)
                progress_bar.progress(i + 1)

            docs = db.prepare_database(
                current_repo_url,
                "github",
                embedder_type="google"
            )

            project_data['docs'] = docs
            status.update(label="✅ Ingestion Complete!", state="complete")

            st.success(f"Successfully indexed **{len(docs)} files**")
            time.sleep(1)
            st.rerun()

    # ========================================
    # PHASE 2.2: Architect
    # ========================================
    elif 'blueprint' not in project_data:
        st.subheader("🏗️ Phase 2.2: Architect")
        st.caption(f"Analyzing project {current_idx + 1}...")

        docs = project_data['docs']

        # 1. Filter and Prepare Data

        config_files = [d for d in docs if d.meta_data.get(
            'type') in ['json', 'yaml', 'yml', 'toml', 'xml', 'env']]
        readme_obj = next(
            (d for d in docs if 'README' in d.meta_data['file_path']), None)

        # Context Inspector UI (Visual Only)
        with st.expander("👁️ See What the AI is Reading", expanded=True):
            total_tokens = sum([d.meta_data.get('token_count', 0)
                               for d in docs])

            unique_files = {d.meta_data['file_path'] for d in docs}
            unique_files_count = len(unique_files)

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Files", unique_files_count)
            c2.metric("Config Files", len(config_files))
            c3.metric("Readme Found", "Yes" if readme_obj else "No")

            st.caption(
                "The Architect is reading the File Tree, all Config files, and the README to build the blueprint.")

        with st.container(border=True):
            container = st.empty()

        file_tree = "\n".join([d.meta_data['file_path'] for d in docs])
        config = "\n".join(
            [f"--- {d.meta_data['file_path']} ---\n{d.text[:1000]}" for d in docs if d.meta_data.get('type') == 'config'])
        readme = next(
            (d.text for d in docs if 'README' in d.meta_data['file_path']), "No README")

        client = openrouter_client
        workflow = AgentWorkflow(client)

        project_data['blueprint'] = workflow.agent_architect(
            file_tree, config, readme, container)
        st.rerun()

    # ========================================
    # PHASE 2.3: Detective
    # ========================================
    elif 'questions' not in project_data:
        st.subheader("🕵️ Phase 2.3: Detective")
        st.caption(f"Analyzing project {current_idx + 1}...")

        docs = project_data['docs']
        blueprint = project_data['blueprint']

        with st.container(border=True):
            container = st.empty()

        client = openrouter_client
        workflow = AgentWorkflow(client)

        project_data['questions'] = workflow.agent_detective(
            blueprint, container)
        st.rerun()

    # ========================================
    # PHASE 2.4: Analyst
    # ========================================
    elif 'evidence' not in project_data:
        st.subheader("👨‍⚖️ Phase 2.4: Analyst")
        st.caption(f"Analyzing project {current_idx + 1}...")

        col_log, col_stream = st.columns([1, 2])

        with col_log:
            st.markdown("**🔍 Skill Analysis Log**")
            log_container = st.empty()

        with col_stream:
            st.markdown("**💭 Evaluation Process**")
            with st.container(border=True):
                stream_container = st.empty()

        client = openrouter_client
        workflow = AgentWorkflow(client)

        ev, files = workflow.agent_analyst(
            project_data['blueprint'],
            project_data['questions'],
            project_data['docs'],
            log_container,
            stream_container
        )

        project_data['evidence'] = ev
        project_data['files_used'] = files
        st.rerun()

    # ========================================
    # PHASE 2.5: Reporter (Per Project Assessment)
    # ========================================
    elif 'report' not in project_data:
        st.subheader("📋 Phase 2.5: Project Assessment Report")
        st.caption(f"Generating report for project {current_idx + 1}...")

        with st.container(border=True):
            container = st.empty()

        client = openrouter_client
        workflow = AgentWorkflow(client)

        # Generate per-project report
        project_data['report'] = workflow.agent_reporter(
            project_data['blueprint'],
            project_data['evidence'],
            container
        )

        # Move to next project or synthesis phases
        st.session_state.current_project_index += 1

        if st.session_state.current_project_index >= len(st.session_state.repo_urls):
            # All projects done - compile reports and move to synthesis
            st.session_state.project_reports = st.session_state.get(
                'project_reports', {})
            for idx, repo_url in enumerate(st.session_state.repo_urls):
                proj_key = f"project_{idx}"
                if proj_key in st.session_state:
                    st.session_state.project_reports[repo_url] = st.session_state[proj_key]

        st.rerun()

# ========================================
# PHASE 3.1: Biographer (Narrative Profile) - Multi-Project Synthesis
# ========================================
elif 'repo_urls' in st.session_state and st.session_state.get('current_project_index', 0) >= len(st.session_state.repo_urls) and 'biography' not in st.session_state:
    st.subheader("✍️ Phase 3.1: Biographer")
    st.caption("Synthesizing professional narrative from all project reports...")

    # Compile all per-project reports for biographer
    all_project_reports_text = []
    for idx, repo_url in enumerate(st.session_state.repo_urls):
        proj_key = f"project_{idx}"
        if proj_key in st.session_state:
            proj = st.session_state[proj_key]
            report = proj.get('report', '')
            if report:
                all_project_reports_text.append(
                    f"## Project {idx+1}: {repo_url}\n\n{report}"
                )

    with st.container(border=True):
        container = st.empty()

    client = openrouter_client
    workflow = AgentWorkflow(client)

    # Create a combined narrative from all project reports
    combined_reports = "\n\n---\n\n".join(all_project_reports_text)

    st.session_state.biography = workflow.agent_biographer(
        combined_reports,  # ← Only pass the combined project reports
        container
    )
    st.rerun()

# ========================================
# PHASE 3.2: Encoder (Data Extraction) - Multi-Project Synthesis
# ========================================
elif 'biography' in st.session_state and 'encoded_data' not in st.session_state:
    st.subheader("🔢 Phase 3.2: Encoder")
    st.caption("Extracting structured candidate data for matching engine...")

    with st.container(border=True):
        container = st.empty()

    client = openrouter_client
    workflow = AgentWorkflow(client)

    # Compile all evidence for encoder
    all_evidence = "\n\n---\n\n".join([
        f"## Project {i+1}:\n{st.session_state[f'project_{i}'].get(
            'evidence', '')}"
        for i in range(len(st.session_state.repo_urls))
        if f"project_{i}" in st.session_state
    ])

    st.session_state.encoded_data = workflow.agent_encoder(
        st.session_state.biography,
        all_evidence,
        container
    )
    st.rerun()

# ========================================
# PHASE 4: Final Dashboard
# ========================================
elif 'encoded_data' in st.session_state and 'final_report' not in st.session_state:
    st.subheader("📊 Phase 4: Dashboard Compilation")
    st.caption("Compiling client-facing skill assessment...")

    # Generate client-facing report from biography and all project evidence
    all_evidence = "\n\n---\n\n".join([
        f"## Project {i+1}:\n{st.session_state[f'project_{i}'].get(
            'evidence', '')}"
        for i in range(len(st.session_state.repo_urls))
        if f"project_{i}" in st.session_state
    ])

    with st.container(border=True):
        container = st.empty()

    client = openrouter_client
    workflow = AgentWorkflow(client)

    # Compile per-project reports into a comprehensive candidate report
    all_project_reports = "\n\n---\n\n".join([
        f"## Project {i+1}: {st.session_state.repo_urls[i]}\n\n{st.session_state[f'project_{i}'].get(
            'report', '')}"
        for i in range(len(st.session_state.repo_urls))
        if f"project_{i}" in st.session_state and 'report' in st.session_state[f'project_{i}']
    ])

    # Build readiness summary from encoded data
    encoded = st.session_state.get('encoded_data', {})
    readiness_summary = f"""
### Overall Readiness Assessment
- **Vetted Score**: {encoded.get('vetted_score', 'N/A')}/100
- **Readiness Level**: {encoded.get('readiness_level', 'N/A').replace('_', ' ').title()}
- **Supervision Needed**: {encoded.get('supervision_level', 'N/A').replace('_', ' ').title()}
- **Portfolio Quality**: {encoded.get('portfolio_quality', 'N/A').title()}

### Key Strengths
{chr(10).join([f"- {s}" for s in encoded.get('primary_strengths', [])])}

### Growth Areas
{chr(10).join([f"- {s}" for s in encoded.get('growth_areas', [])])}

### Ideal Role & Team Fit
**Best Role**: {encoded.get('ideal_team_role', 'N/A')}
**Best For**: {', '.join(encoded.get('best_for_projects', [])) if encoded.get('best_for_projects') else 'N/A'}
**Client Match Profile**: {encoded.get('client_match_profile', 'N/A')}
"""

    # Create final report with all project assessments and readiness summary
    st.session_state.final_report = f"""# Detailed Project Assessments

{all_project_reports}

## Candidate Readiness Summary
{readiness_summary}
"""

    st.session_state.end_time = time.time()
    st.rerun()

# ========================================
# ========================================
# FINAL DASHBOARD
# ========================================
elif 'final_report' in st.session_state:
    st.success("✅ **Graduate Assessment Complete!**")

    # Calculate elapsed time
    elapsed = st.session_state.get('end_time', time.time(
    )) - st.session_state.get('start_time', time.time())
    elapsed_str = f"{int(elapsed // 60)}m {int(elapsed % 60)}s"

    # Calculate multi-project metrics
    total_files = 0
    total_questions = 0
    total_files_reviewed = 0
    num_projects = len(st.session_state.repo_urls)

    for idx in range(num_projects):
        proj_key = f"project_{idx}"
        if proj_key in st.session_state:
            proj = st.session_state[proj_key]
            total_files += len(proj.get('docs', []))
            total_questions += len(proj.get('questions', []))
            total_files_reviewed += len(proj.get('files_used', set()))

    # Key Metrics
    st.subheader("📊 Graduate Skill Assessment")
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric("Projects Analyzed", num_projects)
    with c2:
        st.metric("Total Files", total_files)
    with c3:
        st.metric("Skills Assessed", total_questions)
    with c4:
        st.metric("Evidence Files", total_files_reviewed)
    with c5:
        st.metric("Analysis Time", elapsed_str)

    st.divider()

    # Main Content Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "👤 Professional Profile",
        "📝 Report",
        "📂 Project Details",
        "🏗️ Individual Reports",
        "🔢 Encoded Data",
        "📥 Export All"
    ])

    with tab1:
        st.subheader("👤 Professional Narrative")
        st.caption("Compelling story of who this engineer is and how they work")

        col_narrative, col_download = st.columns([4, 1])
        with col_download:
            biography_buffer = BytesIO(
                st.session_state.biography.encode('utf-8'))
            st.download_button(
                label="📥 Download",
                data=biography_buffer,
                file_name=f"professional_profile_{time.strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True
            )

        # Display biography with search
        search_term = st.text_input(
            "🔍 Search in profile", placeholder="Type to search...", key="bio_search")

        biography_text = st.session_state.biography
        if search_term:
            import re
            pattern = re.compile(f'({re.escape(search_term)})', re.IGNORECASE)
            matches = len(re.findall(pattern, st.session_state.biography))
            if matches > 0:
                st.info(f"Found {matches} matches for '{search_term}'")
                biography_text = pattern.sub(r'**\1**', biography_text)
            else:
                st.warning(f"No matches found for '{search_term}'")

        st.markdown(biography_text)

    with tab2:
        st.subheader("📄 Project Assessment Report")
        st.caption(
            "Detailed assessments of each project in the portfolio")

        col_report, col_download = st.columns([4, 1])
        with col_download:
            report_buffer = BytesIO(
                st.session_state.final_report.encode('utf-8'))
            st.download_button(
                label="📥 Download Report",
                data=report_buffer,
                file_name=f"candidate_assessment_{time.strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True
            )

        # Display report with search
        search_term = st.text_input(
            "🔍 Search in report", placeholder="Type to search...", key="report_search")

        report_text = st.session_state.final_report
        if search_term:
            import re
            pattern = re.compile(f'({re.escape(search_term)})', re.IGNORECASE)
            matches = len(re.findall(pattern, st.session_state.final_report))
            if matches > 0:
                st.info(f"Found {matches} matches for '{search_term}'")
                report_text = pattern.sub(r'**\1**', report_text)
            else:
                st.warning(f"No matches found for '{search_term}'")

        st.markdown(report_text)

    with tab3:
        st.subheader("� Project Analysis Breakdown")
        st.caption("Individual assessment for each portfolio project")

        # Create tabs for each project
        project_tabs = st.tabs(
            [f"Project {i+1}: {st.session_state.repo_urls[i][:40]}..." for i in range(len(st.session_state.repo_urls))])

        for idx, proj_tab in enumerate(project_tabs):
            with proj_tab:
                proj_key = f"project_{idx}"
                if proj_key in st.session_state:
                    proj = st.session_state[proj_key]

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        # Count unique files, not chunks
                        unique_files = len(
                            set([d.meta_data.get('file_path', '') for d in proj.get('docs', [])]))
                        st.metric("Unique Files Analyzed", unique_files)
                    with col2:
                        st.metric("Questions", len(proj.get('questions', [])))
                    with col3:
                        st.metric("Evidence Files", len(
                            proj.get('files_used', set())))

                    st.divider()

                    # Blueprint
                    with st.expander("🏗️ Project Blueprint", expanded=False):
                        st.markdown(
                            proj.get('blueprint', 'No blueprint available'))

                    # Questions
                    with st.expander("🔍 Assessment Questions", expanded=False):
                        questions = proj.get('questions', [])
                        for i, q in enumerate(questions, 1):
                            st.write(f"{i}. {q}")

                    # Evidence Summary
                    with st.expander("👨‍⚖️ Evidence Report", expanded=False):
                        st.markdown(proj.get('evidence', 'No evidence available')[
                                    :2000] + "...")

                    # Files reviewed
                    with st.expander("📂 Files Analyzed", expanded=False):
                        files = sorted(list(proj.get('files_used', set())))
                        for f in files[:20]:  # Show first 20
                            st.code(f, language="bash")
                        if len(files) > 20:
                            st.caption(f"... and {len(files) - 20} more files")

    with tab4:
        st.subheader("📝 Individual Project Reports")
        st.caption("Detailed assessment reports synthesized from evidence")

        # Create tabs for each project's report
        report_tabs = st.tabs(
            [f"Project {i+1}: {st.session_state.repo_urls[i][:40]}..." for i in range(len(st.session_state.repo_urls))])

        for idx, report_tab in enumerate(report_tabs):
            with report_tab:
                proj_key = f"project_{idx}"
                if proj_key in st.session_state:
                    proj = st.session_state[proj_key]
                    report_content = proj.get('report', '')

                    if report_content:
                        col_report, col_download = st.columns([4, 1])
                        with col_download:
                            report_buffer = BytesIO(
                                report_content.encode('utf-8'))
                            st.download_button(
                                label="📥 Download",
                                data=report_buffer,
                                file_name=f"project_{idx+1}_report_{time.strftime('%Y%m%d_%H%M%S')}.md",
                                mime="text/markdown",
                                use_container_width=True,
                                key=f"download_report_{idx}"
                            )

                        st.markdown(report_content)
                    else:
                        st.info("Report not yet generated for this project")

    with tab5:
        st.subheader("🔢 Structured Candidate Data")
        st.caption(
            "Machine-readable candidate profile for matching engine and database")

        if 'encoded_data' in st.session_state:
            encoded = st.session_state.encoded_data

            # Display key metrics
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                score = encoded.get('vetted_score')
                if score is not None:
                    # Color code the score
                    if score >= 90:
                        color = "🟢"
                    elif score >= 75:
                        color = "🟡"
                    elif score >= 60:
                        color = "🟠"
                    else:
                        color = "🔴"
                    st.metric("Vetted Score", f"{score}/100", delta=color)

            with col2:
                readiness = encoded.get('readiness_level', 'unknown')
                st.metric("Readiness", readiness.replace('_', ' ').title())

            with col3:
                portfolio_quality = encoded.get('portfolio_quality', 'unknown')
                st.metric("Portfolio", portfolio_quality.title())

            with col4:
                supervision = encoded.get('supervision_level', 'unknown')
                st.metric("Supervision", supervision.replace('_', ' ').title())

            st.divider()

            # Tech Stack and Frameworks
            col_tech, col_frame = st.columns(2)

            with col_tech:
                st.markdown("**🛠️ Tech Stack**")
                tech_stack = encoded.get('tech_stack', [])
                if tech_stack:
                    for tech in tech_stack:
                        st.code(tech, language="text")
                else:
                    st.caption("No tech stack extracted")

            with col_frame:
                st.markdown("**📚 Frameworks**")
                frameworks = encoded.get('frameworks', [])
                if frameworks:
                    for fw in frameworks:
                        st.code(fw, language="text")
                else:
                    st.caption("No frameworks extracted")

            st.divider()

            # Raw JSON download
            col_json, col_copy = st.columns([3, 1])

            with col_json:
                st.markdown("**📥 Export Structured Data**")

            with col_copy:
                json_buffer = BytesIO(json.dumps(
                    encoded, indent=2).encode('utf-8'))
                st.download_button(
                    label="📥 Download JSON",
                    data=json_buffer,
                    file_name=f"candidate_encoded_{time.strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json"
                )

            # Display raw JSON
            st.code(json.dumps(encoded, indent=2), language="json")
        else:
            st.warning("Encoded data not available yet")

    with tab6:
        st.subheader("📥 Export All Assessment Data")
        st.caption("Download complete assessment package")

        if st.button("💾 Export Complete Assessment", use_container_width=True):
            export_data = {
                "professional_narrative": st.session_state.biography,
                "encoded_data": st.session_state.get('encoded_data', {}),
                "final_report": st.session_state.final_report,
                "projects": [
                    {
                        "url": st.session_state.repo_urls[idx],
                        "blueprint": st.session_state.get(f"project_{idx}", {}).get('blueprint', ''),
                        "questions": st.session_state.get(f"project_{idx}", {}).get('questions', []),
                        "evidence": st.session_state.get(f"project_{idx}", {}).get('evidence', '')
                    }
                    for idx in range(len(st.session_state.repo_urls))
                ],
                "metadata": {
                    "total_projects": len(st.session_state.repo_urls),
                    "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
                }
            }
            export_buffer = BytesIO(json.dumps(
                export_data, indent=2).encode('utf-8'))
            st.download_button(
                label="📥 Download Full Assessment",
                data=export_buffer,
                file_name=f"candidate_assessment_complete_{time.strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
                use_container_width=True
            )

    with tab6:
        st.subheader("✅ Assessment Summary")
        st.caption("Quick reference of assessment results")

        st.success(
            f"✅ **All {len(st.session_state.repo_urls)} projects analyzed successfully!**")

        # Summary metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Projects", len(st.session_state.repo_urls))
        with col2:
            encoded = st.session_state.get('encoded_data', {})
            score = encoded.get('vetted_score')
            if score:
                st.metric("Vetted Score", f"{score}/100")
        with col3:
            readiness = encoded.get('readiness_level', 'N/A')
            st.metric("Readiness", readiness.replace('_', ' ').title())

        st.divider()
        st.info("✅ All assessment data has been compiled. Use the tabs above to review individual project details, the synthesized professional narrative, and structured data for your matching engine.")

    # ========================================
    # Action buttons at bottom
    # ========================================
    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🔄 Assess Another Graduate", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    with col2:
        st.button("📤 Send to Client Dashboard", use_container_width=True,
                  disabled=True, help="Coming soon - will add candidate to Top 5 shortlist")

    with col3:
        st.caption(
            "Ready to assess another candidate? Use the reset button to start over.")
