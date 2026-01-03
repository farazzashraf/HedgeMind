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
st.set_page_config(page_title="Vetted.ai | Agentic CTO", layout="wide", page_icon="🛡️")

# --- UTILITY FUNCTIONS ---

def render_progress_timeline(current_phase):
    """Visual progress indicator using native Streamlit components"""
    phases = [
        ("📥", "Portfolio Scan", "ingestion"),
        ("🏗️", "Skills Analysis", "blueprint"),
        ("🕵️", "Deep Assessment", "questions"),
        ("👨‍⚖️", "Evidence Review", "evidence"),
        ("📊", "Final Report", "final_report")
    ]
    
    current_index = next((i for i, (_, _, key) in enumerate(phases) if key == current_phase), -1)
    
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
                if isinstance(source, list): extracted.append("".join(source))
                elif isinstance(source, str): extracted.append(source)
        return "\n\n".join(extracted)
    except: return ""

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
                final_excluded_dirs.update(configs["file_filters"]["excluded_dirs"])
            if "file_filters" in configs and "excluded_files" in configs["file_filters"]:
                final_excluded_files.update(configs["file_filters"]["excluded_files"])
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
        st.caption(f"Current Phase: **{get_current_phase().replace('_', ' ').title()}**")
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
        phases_completed = ['ingestion', 'blueprint', 'questions', 'evidence', 'final_report']
        current = get_current_phase()
        progress = (phases_completed.index(current) + 1) / len(phases_completed) if current in phases_completed else 0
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
# PHASE 0: Repository Input
# ========================================
if 'repo_url' not in st.session_state:
    st.subheader("🚀 Analyze Graduate Portfolio")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        repo_input = st.text_area(
            "Portfolio Project Repository URL",
            placeholder="https://github.com/graduate-name/portfolio-project\n\nPaste the GitHub URL of the graduate's main portfolio project",
            height=120,
            help="Enter the GitHub repository URL of the graduate's portfolio project to assess their skills"
        )
    
    with col2:
        st.info("**Assessment Info**\n\n• Portfolio projects only\n• Public repos required\n• Analysis takes 2-5 min\n• Generates skill score & client report")
    
    if st.button("🚀 Start Assessment", type="primary", use_container_width=True, disabled=not repo_input):
        st.session_state.repo_url = repo_input
        st.session_state.start_time = time.time()
        st.rerun()

# ========================================
# PHASE 1: Gatekeeper (Ingestion)
# ========================================
elif 'docs' not in st.session_state:
    st.info("⚙️ **Phase 1: Portfolio Scan** - Scanning graduate's portfolio project...")
    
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
        
        st.session_state.docs = db.prepare_database(
            st.session_state.repo_url.split('\n')[0], 
            "github", 
            embedder_type="google"
        )
        
        st.session_state.ingestion_complete = True
        status.update(label="✅ Ingestion Complete!", state="complete")
        
        st.success(f"Successfully indexed **{len(st.session_state.docs)} files**")
        time.sleep(1)
        st.rerun()

# ========================================
# PHASE 2: Architect (Blueprint)
# ========================================
elif st.session_state.get('ingestion_complete') and 'blueprint' not in st.session_state:
    st.subheader("🏗️ Phase 2: Skills Analysis")
    st.caption("Analyzing technical capabilities and project complexity...")
    
    docs = st.session_state.docs
    
    # 1. Filter and Prepare Data
    config_files = [d for d in docs if d.meta_data.get('type') in ['json', 'yaml', 'yml', 'toml', 'xml', 'env']]
    readme_obj = next((d for d in docs if 'README' in d.meta_data['file_path']), None)
    
    # --- NEW: SAVE ARCHITECT CONTEXT FOR LATER ---
    st.session_state.architect_context = {
        "total_scanned": len(docs),
        "config_files_used": [d.meta_data['file_path'] for d in config_files],
        "readme_used": readme_obj.meta_data['file_path'] if readme_obj else "None",
        "file_tree_snapshot": [d.meta_data['file_path'] for d in docs]
    }
    
    # Context Inspector UI (Visual Only)
    with st.expander("👁️ See What the AI is Reading", expanded=True):
        total_tokens = sum([d.meta_data.get('token_count', 0) for d in docs])
        
        unique_files = {d.meta_data['file_path'] for d in st.session_state.docs}
        unique_files_count = len(unique_files)
        
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Files", unique_files_count)
        c2.metric("Config Files", len(config_files))
        c3.metric("Readme Found", "Yes" if readme_obj else "No")
        
        st.caption("The Architect is reading the File Tree, all Config files, and the README to build the blueprint.")
    
    with st.container(border=True):
        container = st.empty()
    
    file_tree = "\n".join([d.meta_data['file_path'] for d in docs])
    config = "\n".join([f"--- {d.meta_data['file_path']} ---\n{d.text[:1000]}" for d in docs if d.meta_data.get('type') == 'config'])
    readme = next((d.text for d in docs if 'README' in d.meta_data['file_path']), "No README")
    
    client = openrouter_client
    workflow = AgentWorkflow(client)
    
    st.session_state.blueprint = workflow.agent_architect(file_tree, config, readme, container)
    st.rerun()

# ========================================
# PHASE 3: Deep Assessment
# ========================================
elif 'blueprint' in st.session_state and 'questions' not in st.session_state:
    st.subheader("🕵️ Phase 3: Deep Assessment")
    st.caption("Generating targeted skill evaluation questions...")
    
    with st.container(border=True):
        container = st.empty()
    
    # client = Groq(api_key=groq_key)
    client = openrouter_client
    workflow = AgentWorkflow(client)
    
    st.session_state.questions = workflow.agent_detective(st.session_state.blueprint, container)
    st.rerun()

# ========================================
# PHASE 4: Evidence Review
# ========================================
elif 'questions' in st.session_state and 'evidence' not in st.session_state:
    st.subheader("👨‍⚖️ Phase 4: Evidence Review")
    st.caption("Finding proof of skills in the portfolio code...")
    
    col_log, col_stream = st.columns([1, 2])
    
    with col_log:
        st.markdown("**🔍 Skill Analysis Log**")
        log_container = st.empty()
        
    with col_stream:
        st.markdown("**💭 Evaluation Process**")
        with st.container(border=True):
            stream_container = st.empty()
    
    # client = Groq(api_key=groq_key)
    client = openrouter_client
    
    workflow = AgentWorkflow(client)
    
    ev, files = workflow.agent_analyst(
        st.session_state.blueprint, 
        st.session_state.questions, 
        st.session_state.docs, 
        log_container, 
        stream_container
    )
    
    st.session_state.evidence = ev
    st.session_state.files_used = files
    st.rerun()

# ========================================
# PHASE 5: Final Report
# ========================================
elif 'evidence' in st.session_state and 'final_report' not in st.session_state:
    st.subheader("📊 Phase 5: Final Report")
    st.caption("Compiling client-facing skill assessment...")
    
    with st.container(border=True):
        container = st.empty()
    
    # client = Groq(api_key=groq_key)
    client = openrouter_client
    
    workflow = AgentWorkflow(client)
    
    st.session_state.final_report = workflow.agent_reporter(
        st.session_state.blueprint, 
        st.session_state.evidence, 
        container
    )
    st.session_state.end_time = time.time()
    st.rerun()

# ========================================
# FINAL DASHBOARD
# ========================================
elif 'final_report' in st.session_state:
    st.success("✅ **Graduate Assessment Complete!**")
    
    # Calculate elapsed time
    elapsed = st.session_state.get('end_time', time.time()) - st.session_state.get('start_time', time.time())
    elapsed_str = f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
    
    unique_files = {d.meta_data['file_path'] for d in st.session_state.docs}
    unique_files_count = len(unique_files)
    
    # Key Metrics
    st.subheader("📊 Graduate Skill Assessment")
    c1, c2, c3, c4 = st.columns(4)
    
    with c1:
        st.metric("Portfolio Files", unique_files_count)
    with c2:
        st.metric("Skills Assessed", len(st.session_state.questions))
    with c3:
        st.metric("Code Files Reviewed", len(st.session_state.files_used))
    with c4:
        st.metric("Analysis Time", elapsed_str)
    
    st.divider()
    
    # Main Content Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Client Report", 
        "📂 Reviewed Files", 
        "🏗️ Skills Profile",
        "🔍 Assessment Questions"
    ])
    
    with tab1:
        st.subheader("📄 Candidate Assessment Report")
        st.caption("This report is what clients see when deciding to hire this graduate")
        
        col_report, col_download = st.columns([4, 1])
        with col_download:
            report_buffer = BytesIO(st.session_state.final_report.encode('utf-8'))
            st.download_button(
                label="📥 Download Report",
                data=report_buffer,
                file_name=f"candidate_assessment_{time.strftime('%Y%m%d_%H%M%S')}.md",
                mime="text/markdown",
                use_container_width=True
            )
        
        # Display report with search
        search_term = st.text_input("🔍 Search in report", placeholder="Type to search...")
        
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

    with tab2:
        st.subheader("🗂️ Audit Trail: Files Reviewed")
        st.caption("Transparency report on exactly which files were consumed by the AI agents.")
        
        # --- NEW SECTION: ARCHITECT'S VIEW ---
        if 'architect_context' in st.session_state:
            arch_ctx = st.session_state.architect_context
            
            with st.expander("🏗️ Phase 2: Architect's Scope (Structure & Config)", expanded=False):
                st.info(f"The Architect Agent scanned **{arch_ctx['total_scanned']} files** to understand the project structure.")
                
                # 1. High Level Context
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**⚙️ Configuration Files Read:**")
                    if arch_ctx['config_files_used']:
                        for f in arch_ctx['config_files_used']:
                            st.code(f, language="bash")
                    else:
                        st.caption("No specific config files identified.")
                
                with c2:
                    st.markdown("**📖 Documentation Read:**")
                    st.code(arch_ctx['readme_used'], language="bash")

                # 2. THE FULL FILE MAP (The Update You Asked For)
                st.divider()
                st.markdown("**📂 Full Architecture Map:**")
                st.caption("The exact file tree the Architect used to judge project complexity.")
                
                # Join the list into a single string for display
                full_tree_str = "\n".join(arch_ctx['file_tree_snapshot'])
                
                # Show inside a scrolling code block
                st.code(full_tree_str, language="text")
        # -------------------------------------

        st.divider()

        # --- EXISTING SECTION: ANALYST'S VIEW ---
        st.markdown("### 🕵️ Phase 4: Evidence Analyst's Deep Dive")
        st.caption("These files were specifically read to find proof for the assessment questions.")
        
        files = sorted(list(st.session_state.files_used))
        
        # File stats
        file_types = {}
        for f in files:
            ext = f.split('.')[-1] if '.' in f else 'unknown'
            file_types[ext] = file_types.get(ext, 0) + 1
        
        # Visual Badges
        cols = st.columns(min(len(file_types), 6))
        for i, (ext, count) in enumerate(sorted(file_types.items(), key=lambda x: x[1], reverse=True)[:6]):
            with cols[i]:
                st.metric(f".{ext}", count)
        
        # Full List
        with st.container(border=True):
            for f in files:
                st.code(f, language="bash")
        
        st.divider()
        
        st.subheader("📜 Raw Evidence Snippets")
        st.text_area(
            "Evidence Details", 
            st.session_state.evidence, 
            height=300,
            label_visibility="collapsed"
        )
        
    with tab3:
        st.subheader("🏗️ Technical Skills Profile")
        st.caption("Initial analysis of the graduate's technical capabilities")
        
        st.markdown(st.session_state.blueprint)
        
        # Download blueprint
        blueprint_buffer = BytesIO(st.session_state.blueprint.encode('utf-8'))
        st.download_button(
            label="📥 Download Skills Profile",
            data=blueprint_buffer,
            file_name=f"skills_profile_{time.strftime('%Y%m%d_%H%M%S')}.md",
            mime="text/markdown"
        )
    
    with tab4:
        st.subheader("🔍 Skill Assessment Questions")
        st.caption("Questions used to evaluate the graduate's capabilities")
        
        for i, q in enumerate(st.session_state.questions, 1):
            with st.expander(f"**Q{i}:** {q[:80]}{'...' if len(q) > 80 else ''}"):
                st.markdown(q)
        
        # Export questions
        questions_text = "\n\n".join([f"{i}. {q}" for i, q in enumerate(st.session_state.questions, 1)])
        questions_buffer = BytesIO(questions_text.encode('utf-8'))
        st.download_button(
            label="📥 Export Questions",
            data=questions_buffer,
            file_name=f"assessment_questions_{time.strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
    
    # Action buttons at bottom
    st.divider()
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🔄 Assess Another Graduate", use_container_width=True):
            for key in list(st.session_state.keys()): 
                del st.session_state[key]
            st.rerun()
    
    with col2:
        if st.button("💾 Export Complete Assessment", use_container_width=True):
            export_data = {
                "skills_profile": st.session_state.blueprint,
                "assessment_questions": st.session_state.questions,
                "skill_evidence": st.session_state.evidence,
                "client_report": st.session_state.final_report,
                "files_reviewed": list(st.session_state.files_used),
                "metadata": {
                    "total_files": len(st.session_state.docs),
                    "assessment_time": elapsed_str,
                    "timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
                }
            }
            export_buffer = BytesIO(json.dumps(export_data, indent=2).encode('utf-8'))
            st.download_button(
                label="📥 Download",
                data=export_buffer,
                file_name=f"graduate_assessment_{time.strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
    
    with col3:
        st.button("📤 Send to Client Dashboard", use_container_width=True, disabled=True, help="Coming soon - will add candidate to Top 5 shortlist")