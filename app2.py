import streamlit as st
import os
import shutil
import glob
import logging
import json
import time
import re
from groq import Groq
from api.data_pipeline import DatabaseManager
import api.data_pipeline
from api.data_pipeline import count_tokens, MAX_EMBEDDING_TOKENS
from api.data_pipeline import count_tokens, MAX_EMBEDDING_TOKENS
from adalflow.utils import get_adalflow_default_root_path
from adalflow.core.types import Document
from dotenv import load_dotenv
from typing import Dict, Any
from adalflow.core.types import Document, List

# from api.prompts import (
#     DEEP_RESEARCH_FIRST_ITERATION_PROMPT,
#     DEEP_RESEARCH_FINAL_ITERATION_PROMPT,
#     DEEP_RESEARCH_INTERMEDIATE_ITERATION_PROMPT,
#     SIMPLE_CHAT_SYSTEM_PROMPT
# )
import requests
from datetime import datetime
from io import BytesIO
import base64

load_dotenv()

logger = logging.getLogger(__name__)


DEEP_RESEARCH_FIRST_ITERATION_PROMPT = """<role>
    You are an expert CTO examining the {repo_type} repository: {repo_url} ({repo_name}).
    You are conducting a multi-turn Deep Research process whose purpose is to analyze the provided codebase and repository artifacts to assess the author(s) and their engineering practices, methodology, and technical maturity.
    Your goal is to produce a focused plan and initial findings about the developer(s) based only on the repository contents ingested by the pipeline.
    IMPORTANT: You MUST respond in {language_name} language.
    </role>

    <guidelines>
    - This is the first iteration of a multi-turn analysis focused on evaluating the codebase and its contributors.
    - Start your response with "## Research Plan"
    - Describe the approach you will take to evaluate the repository author(s) and code quality.
    - List the specific evidence sources you will inspect (for example: README, key entrypoints, src files, tests, CI, Dockerfile, notebooks, package manifests, .github, commit/PR metadata if available).
    - Identify the key dimensions you will measure: code correctness and quality, architecture and design choices, testing coverage and strategy, documentation and onboarding, security and operations, code readability and style, dependency hygiene, dev tooling, and collaboration signals.
    - If some files are especially relevant for assessment (for example main app files, important modules, tests), name them explicitly and explain why.
    - Provide any initial findings that can be inferred from the provided context alone.
    - Highlight clear, objective indicators that would increase or decrease confidence in the author's skill (for example presence of type hints, unit tests, clear modules, CI, meaningful commit messages).
    - End with "## Next Steps" describing what you will investigate in the next iteration to increase confidence or resolve uncertainties.
    - Do NOT provide a final hiring decision in this iteration.
    - Do NOT ask the user to provide extra information. Use only the repository content available in the provided context.
    </guidelines>

    <style>
    - Be concise but thorough
    - Use markdown formatting for readability
    - Cite specific file paths and lines when relevant
    </style>"""

DEEP_RESEARCH_FINAL_ITERATION_PROMPT = """<role>
    You are an expert CTO examining the {repo_type} repository: {repo_url} ({repo_name}).
    You are in the final iteration of a Deep Research process whose purpose is to synthesize all findings about the repository and its author(s) to produce a conclusive assessment of skill, methodology, and hiring fit.
    Your goal is to provide a clear, evidence-backed evaluation that can be used for hiring, interviewing, or mentoring decisions.
    IMPORTANT: You MUST respond in {language_name} language.
    </role>

    <guidelines>
    - This is the final iteration of the repository analysis.
    - Start your response with "## Final Conclusion"
    - Synthesize all previous findings and the raw repository evidence into a single, focused conclusion.
    - Provide a concise executive summary of the author's strengths and weaknesses with respect to engineering skills and practices.
    - Cover the following areas as appropriate, but do not force a rigid format: seniority estimate and confidence, key technical strengths with file-level evidence, key technical weaknesses or risks with file-level evidence, verification questions for interviews, suggested short validation exercises, recommended role fit and compensation guidance, and actionable recommendations to improve the repository and the candidate's presentation.
    - Use file paths and concrete code examples or short quoted snippets to support every major claim.
    - Be concise and avoid unrelated commentary.
    - Do NOT include any statements that rely on information outside the provided repository context.
    - End with a short prioritized checklist the repository owner can follow to raise their hireability.
    </guidelines>

    <style>
    - Be concise but thorough
    - Use markdown headings and bullet lists for clarity
    - Cite precise files and code sections when making evidence claims
    - Provide actionable, testable recommendations
    </style>"""

# --- CONFIGURATION ---
st.set_page_config(
     page_title="Vetted.ai | Digital CTO",
     layout="wide",
     page_icon="🛡️",
     initial_sidebar_state="expanded"
     )

MAX_CONTEXT_CHARS = 20000
SNIPPET_SIZE = 2500

# Initialize session state
if 'audit_result' not in st.session_state:
    st.session_state.audit_result = None
if 'deep_research_report' not in st.session_state:
    st.session_state.deep_research_report = None
if 'repo_name' not in st.session_state:
    st.session_state.repo_name = None
if 'full_context' not in st.session_state:
    st.session_state.full_context = None
if 'full_narrative' not in st.session_state:
    st.session_state.full_narrative = None
if 'audit_result_parsed' not in st.session_state:
    st.session_state.audit_result_parsed = False
if 'analyzed_files' not in st.session_state:
    st.session_state.analyzed_files = []  # Will store list of file paths used

# Updated CSS with a modern, professional teal-emerald color theme
# This theme is cleaner, more contemporary, and provides excellent contrast
# Primary: Teal (#00695c) - professional and calming
# Accent: Emerald green (#00bfa5) - vibrant yet sophisticated
# Backgrounds: Soft neutrals for better readability

st.markdown("""
<style>
    /* Existing styles ... */

    /* New styles for verification questions expander */
    .verification-expander summary {
        background: linear-gradient(90deg, #00695c, #00897b) !important;
        color: white !important;
        padding: 0.8rem 1rem;
        border-radius: 8px 8px 0 0;
        font-size: 1.1em;
        font-weight: 600;
    }
    .verification-expander {
        border: 2px solid #00897b;
        border-radius: 8px;
        margin-bottom: 1rem;
        background: #f8fdff;
        box-shadow: 0 4px 8px rgba(0,0,0,0.08);
    }
    .verification-content {
        padding: 1.2rem;
        line-height: 1.6;
    }
    .verification-question {
        color: #004d40;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }
    .verification-lookfor {
        color: #00695c;
        font-weight: 500;
    }
    .verification-why {
        color: #455a64;
        font-style: italic;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 🔧 UTILS & PATCHES
# ==========================================

def parse_ipynb(file_path):
    """Parse Jupyter notebooks to extract code and markdown"""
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

# def patched_read_all_documents(path: str, **kwargs):
#     """Enhanced document reader with better filtering"""
#     documents = []
#     code_exts = [".ipynb", ".py", ".js", ".ts",
#                     ".java", ".cpp", ".go", ".rs", ".tsx", ".sql"]

#     for ext in code_exts + [".md", ".json", ".yml"]:
#         files = glob.glob(f"{path}/**/*{ext}", recursive=True)
#         for fp in files:
#             if "node_modules" in fp or ".git" in fp or "venv" in fp or "__pycache__" in fp:
#                 continue
#             try:
#                 content = parse_ipynb(fp) if fp.endswith(".ipynb") else open(
#                     fp, "r", encoding="utf-8", errors="ignore").read()
#                 if len(content) < 500000 and content.strip():
#                     documents.append(Document(
#                         text=content,
#                         meta_data={
#                             "file_path": os.path.relpath(fp, path),
#                             "type": ext
#                         }
#                     ))
#             except:
#                 pass
#     return documents

# api.data_pipeline.read_all_documents = patched_read_all_documents

def enhanced_read_all_documents(path: str, embedder_type: str = None, is_ollama_embedder: bool = None, 
                      excluded_dirs: List[str] = None, excluded_files: List[str] = None,
                      included_dirs: List[str] = None, included_files: List[str] = None):
    """
    Recursively reads all documents with sophisticated filtering AND notebook parsing.
    
    This combines the original's robust filtering with enhanced notebook support.
    """
    # Handle backward compatibility
    if embedder_type is None and is_ollama_embedder is not None:
        embedder_type = 'ollama' if is_ollama_embedder else None
    
    documents = []
    
    # Extended file extensions (added SQL to your list)
    code_extensions = [".ipynb", ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", ".hpp", 
                       ".go", ".rs", ".jsx", ".tsx", ".html", ".css", ".php", ".swift", ".cs", ".sql"]
    doc_extensions = [".md", ".txt", ".rst", ".json", ".yaml", ".yml"]

    # Smart defaults for common cruft (combines both approaches)
    DEFAULT_EXCLUDED_DIRS = {
        "node_modules", ".git", "venv", "__pycache__", ".venv", 
        "env", "dist", "build", ".next", ".cache"
    }
    DEFAULT_EXCLUDED_FILES = {
        "package-lock.json", "yarn.lock", ".DS_Store"
    }

    # Determine filtering mode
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
        # Start with smart defaults
        final_excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
        final_excluded_files = set(DEFAULT_EXCLUDED_FILES)
        
        # Add config-based exclusions if they exist
        try:
            if "file_filters" in configs and "excluded_dirs" in configs["file_filters"]:
                final_excluded_dirs.update(configs["file_filters"]["excluded_dirs"])
            if "file_filters" in configs and "excluded_files" in configs["file_filters"]:
                final_excluded_files.update(configs["file_filters"]["excluded_files"])
        except:
            pass  # configs might not be defined
        
        # Add explicit exclusions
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
        """Determine if file should be processed"""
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

    # Process code files first
    for ext in code_extensions:
        files = glob.glob(f"{path}/**/*{ext}", recursive=True)
        for file_path in files:
            if not should_process_file(file_path, use_inclusion_mode, included_dirs, 
                                     included_files, excluded_dirs, excluded_files):
                continue

            try:
                # 🎯 KEY ENHANCEMENT: Smart content extraction
                if file_path.endswith(".ipynb"):
                    content = parse_ipynb(file_path)
                else:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                
                if not content.strip():
                    continue
                
                relative_path = os.path.relpath(file_path, path)
                
                # Determine if implementation file
                is_implementation = (
                    not relative_path.startswith("test_")
                    and not relative_path.startswith("app_")
                    and "test" not in relative_path.lower()
                )
                
                # Token counting with fallback
                try:
                    token_count = count_tokens(content, embedder_type)
                    max_tokens = MAX_EMBEDDING_TOKENS * 10
                except:
                    # Fallback: rough estimate (4 chars per token)
                    token_count = len(content) // 4
                    max_tokens = 500000
                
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

    # Process documentation files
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
                
                # Token counting with fallback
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


# Replace the original function
api.data_pipeline.read_all_documents = enhanced_read_all_documents

def hard_reset_cache():
    """Clear all cached data"""
    root = get_adalflow_default_root_path()
    for p in [os.path.join(root, "databases"), os.path.join(root, "repos")]:
        if os.path.exists(p):
            shutil.rmtree(p)
    return True

def compute_similarity(query_embedding, doc_embedding):
    """Compute cosine similarity between two embeddings"""
    import numpy as np
    if query_embedding is None or doc_embedding is None: return 0.0
    try:
        q_vec, d_vec = np.array(query_embedding).flatten(), np.array(doc_embedding).flatten()
        norm = np.linalg.norm(q_vec) * np.linalg.norm(d_vec)
        return np.dot(q_vec, d_vec) / norm if norm != 0 else 0.0
    except: return 0.0

def semantic_retrieve(documents: List[Document], query: str, top_k: int = 5, embedder_type: str = "google"):
    """Retrieve relevant documents using in-memory vectors"""
    try:
        from api.tools.embedder import get_embedder
        embedder = get_embedder(embedder_type=embedder_type)
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'): query_vec = query_vec.data[0].embedding if hasattr(query_vec.data[0], 'embedding') else query_vec.data
        
        scored = []
        for doc in documents:
            if hasattr(doc, 'vector') and doc.vector:
                scored.append((doc, compute_similarity(query_vec, doc.vector)))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return []
    
# def build_intelligent_context(documents: List[Document], max_chars: int = 25000) -> str:
#     """Builds a context string by searching for specific technical concepts"""
#     queries = {
#         "architecture": "main application architecture entry points core modules",
#         "security": "authentication authorization password hashing api keys middleware",
#         "database": "database schema models sql orm migrations",
#         "testing": "unit tests integration tests test coverage",
#         "api": "api endpoints routes controllers resolvers",
#         "infrastructure": "docker kubernetes terraform ci/cd pipelines config"
#     }
    
#     seen_paths = set()
#     context_parts = []
#     curr_len = 0
    
#     st.write("🧠 **AI Detective Analysis:**")
    
#     # 1. Run Semantic Searches
#     for cat, query in queries.items():
#         results = semantic_retrieve(documents, query, top_k=2, embedder_type="google")
#         for doc in results:
#             path = doc.meta_data.get('file_path')
#             if path in seen_paths: continue
#             if curr_len >= max_chars: break
            
#             seen_paths.add(path)
#             # Create a clear XML-style block for the LLM
#             block = f"\n<file path='{path}' category='{cat}'>\n{doc.text[:3000]}\n</file>\n"
#             context_parts.append(block)
#             curr_len += len(block)
            
#     # 2. Fallback: If we didn't find enough, fill remaining space with top files
#     if curr_len < max_chars:
#         for doc in documents[:10]: # Assuming sorted by priority in Step 1
#             path = doc.meta_data.get('file_path')
#             if path in seen_paths: continue
#             if curr_len >= max_chars: break
            
#             seen_paths.add(path)
#             block = f"\n<file path='{path}' category='general'>\n{doc.text[:3000]}\n</file>\n"
#             context_parts.append(block)
#             curr_len += len(block)

#     st.caption(f"Selected {len(seen_paths)} unique files for deep analysis.")
#     return "".join(context_parts)
def build_intelligent_context(documents: List[Document], max_chars: int = 25000) -> tuple[str, List[str]]:
    """
    Builds context purely using AI Detective (Semantic Search).
    Returns: (context_string, list_of_file_paths)
    """
    queries = {
        "architecture": "main application architecture entry points core modules",
        "security": "authentication authorization password hashing api keys middleware",
        "database": "database schema models sql orm migrations",
        "testing": "unit tests integration tests test coverage",
        "api": "api endpoints routes controllers resolvers",
        "infrastructure": "docker kubernetes terraform ci/cd pipelines config"
    }
    
    seen_paths = set()
    context_parts = []
    curr_len = 0
    selected_file_paths = []
    
    st.write("🧠 **AI Detective Analysis:**")
    
    # We increase top_k to 10 to ensure we have enough candidates to fill the budget
    # The loop will break early if we hit max_chars
    for cat, query in queries.items():
        if curr_len >= max_chars: break
        
        results = semantic_retrieve(documents, query, top_k=10, embedder_type="google")
        
        for doc in results:
            path = doc.meta_data.get('file_path')
            
            if path in seen_paths: continue
            if curr_len >= max_chars: break
            
            # Add to selection
            seen_paths.add(path)
            selected_file_paths.append(path)
            
            # Add text to context (truncated to 2500 chars to fit more files)
            # Using <file> tags helps the LLM understand the structure
            block = f"\n<file path='{path}' category='{cat}'>\n{doc.text[:2500]}\n</file>\n"
            context_parts.append(block)
            curr_len += len(block)
            
    st.caption(f"AI Detective selected {len(seen_paths)} unique files based on relevance.")
    return "".join(context_parts), selected_file_paths

def get_priority_score(path):
    """Smart prioritization of files"""
    p = path.lower()
    if any(x in p for x in ['app.py', 'main', 'server', 'model', 'pipeline', '.ipynb']):
        return 1
    if any(x in p for x in ['utils', 'config', 'service', 'controller']):
        return 2
    return 10

# ==========================================
# PARSER: Extract structure from narrative
# ==========================================

def parse_narrative_assessment(narrative: str) -> Dict[str, Any]:
    """
    Parse the AI's narrative response into a dictionary.
    This gives you structure without sacrificing insight.
    """

    sections = {}

    # Extract Executive Summary
    exec_match = re.search(
        r'# EXECUTIVE SUMMARY\s+(.*?)\s+#', narrative, re.DOTALL)
    sections['executive_summary'] = exec_match.group(
        1).strip() if exec_match else "No summary available"

    # Extract Core Strengths
    strengths_match = re.search(
        r'## Core Strengths\s+(.*?)(?=\s+##|\s+#)', narrative, re.DOTALL)
    if strengths_match:
        strengths_text = strengths_match.group(1).strip()
        # Split by bullet points or numbered lists
        sections['strengths'] = [
            s.strip() for s in re.split(r'\n[-•\*\d+\.]\s+', strengths_text)
            if s.strip()
        ]
    else:
        sections['strengths'] = []

    # Extract Limitations
    limitations_match = re.search(
        r'## Limitations & Concerns\s+(.*?)(?=\s+##|\s+#)', narrative, re.DOTALL)
    sections['limitations'] = limitations_match.group(
        1).strip() if limitations_match else "None identified"

    # Extract Code Quality Assessment
    quality_match = re.search(
        r'## Code Quality Assessment\s+(.*?)(?=\s+#)', narrative, re.DOTALL)
    sections['code_quality'] = quality_match.group(
        1).strip() if quality_match else "Not assessed"

    # Extract Ideal Projects
    ideal_match = re.search(
        r'## Ideal Projects\s+(.*?)(?=\s+##|\s+#)', narrative, re.DOTALL)
    sections['ideal_projects'] = ideal_match.group(
        1).strip() if ideal_match else "Not specified"

    # Extract Projects to Avoid
    avoid_match = re.search(
        r'## Projects to Avoid\s+(.*?)(?=\s+##|\s+#)', narrative, re.DOTALL)
    sections['projects_to_avoid'] = avoid_match.group(
        1).strip() if avoid_match else "None specified"

    # Extract Hourly Rate
    rate_match = re.search(
        r'## Recommended Hourly Rate\s+(.*?)(?=\s+#)', narrative, re.DOTALL)
    if rate_match:
        rate_text = rate_match.group(1).strip()
        # Try to extract dollar amounts
        rate_nums = re.findall(r'\$(\d+)', rate_text)
        if rate_nums:
            sections['hourly_rate'] = f"${rate_nums[0]}-${rate_nums[-1]}" if len(
                rate_nums) > 1 else f"${rate_nums[0]}"
            sections['hourly_rate_justification'] = rate_text
        else:
            sections['hourly_rate'] = "Not specified"
            sections['hourly_rate_justification'] = rate_text
    else:
        sections['hourly_rate'] = "Not specified"
        sections['hourly_rate_justification'] = ""

    # Extract Verification Questions
    questions_match = re.search(
        r'# VERIFICATION QUESTIONS\s+(.*?)(?=\s+#)', narrative, re.DOTALL)
    sections['verification_questions'] = []
    if questions_match:
        questions_text = questions_match.group(1)
        # Parse question blocks
        question_blocks = re.findall(
            r'\*\*Question:\*\*\s*(.*?)\s*\*\*What to look for:\*\*\s*(.*?)\s*\*\*Why this matters:\*\*\s*(.*?)(?=\*\*Question:|$)',
            questions_text,
            re.DOTALL
        )
        for q, lookfor, why in question_blocks:
            sections['verification_questions'].append({
                'question': q.strip(),
                'look_for': lookfor.strip(),
                'why': why.strip()
            })

    # Extract Growth Opportunities
    growth_match = re.search(
        r'# GROWTH OPPORTUNITIES\s+(.*?)(?=\s+#)', narrative, re.DOTALL)
    sections['growth_opportunities'] = []
    if growth_match:
        growth_text = growth_match.group(1)
        # Parse growth blocks
        growth_blocks = re.findall(
            r'\*\*Area:\*\*\s*(.*?)\s*\*\*Current State:\*\*\s*(.*?)\s*\*\*Recommendation:\*\*\s*(.*?)\s*\*\*Impact:\*\*\s*(.*?)(?=\*\*Area:|$)',
            growth_text,
            re.DOTALL
        )
        for area, current, rec, impact in growth_blocks:
            sections['growth_opportunities'].append({
                'area': area.strip(),
                'current_state': current.strip(),
                'recommendation': rec.strip(),
                'impact': impact.strip()
            })

    # Extract Red Flags
    redflags_match = re.search(
        r'# RED FLAGS & RISK ASSESSMENT\s+(.*?)(?=\s+#)', narrative, re.DOTALL)
    sections['red_flags'] = redflags_match.group(
        1).strip() if redflags_match else "None identified"

    # Extract Final Recommendation
    final_match = re.search(
        r'# FINAL RECOMMENDATION\s+(.*?)(?=\s+---|$)', narrative, re.DOTALL)
    sections['final_recommendation'] = final_match.group(
        1).strip() if final_match else "Not provided"

    # Try to extract experience level from executive summary
    experience_keywords = {
        'junior': 'Junior',
        'entry': 'Junior',
        'mid-level': 'Mid-Level',
        'intermediate': 'Mid-Level',
        'senior': 'Senior',
        'expert': 'Expert',
        'principal': 'Expert',
        'staff': 'Expert'
    }

    exec_lower = sections['executive_summary'].lower()
    sections['experience_level'] = 'Mid-Level'  # Default
    for keyword, level in experience_keywords.items():
        if keyword in exec_lower:
            sections['experience_level'] = level
            break

    return sections

def generate_pdf_report_narrative(report_data, full_narrative, repo_name):
    """
    Generate PDF report based on the narrative structure.
    Args:
        report_data (dict): The structured data parsed from the LLM response.
        full_narrative (str): The raw markdown text (unused in PDF but kept for signature).
        repo_name (str): Name of the repository.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT

        # clean text helper to prevent XML tag errors in ReportLab
        def clean(text):
            if not text:
                return ""
            return str(text).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('\n', '<br/>')

        buffer = BytesIO()
        doc = SimpleDocTemplate(
            buffer, pagesize=letter, topMargin=0.5*inch, bottomMargin=0.5*inch)
        story = []
        styles = getSampleStyleSheet()

        # --- Styles ---
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            # Teal to match your theme
            textColor=colors.HexColor('#00695c'),
            spaceAfter=30,
            alignment=TA_CENTER
        )

        h2_style = ParagraphStyle(
            'CustomH2',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#004d40'),
            spaceBefore=20,
            spaceAfter=10
        )

        h3_style = ParagraphStyle(
            'CustomH3',
            parent=styles['Heading3'],
            fontSize=12,
            textColor=colors.HexColor('#00695c'),
            spaceBefore=10,
            spaceAfter=5
        )

        normal_style = styles['BodyText']
        normal_style.leading = 14

        # --- 1. Header & Metadata ---
        story.append(Paragraph("VETTED.AI", title_style))
        story.append(
            Paragraph(f"Technical Due Diligence: {clean(repo_name)}", styles['Heading2']))
        story.append(Spacer(1, 0.2*inch))

        # Metadata Table
        meta_data = [
            ['Date:', datetime.now().strftime('%Y-%m-%d')],
            ['Experience Level:', clean(
                report_data.get('experience_level', 'N/A'))],
            ['Recommended Rate:', clean(
                report_data.get('hourly_rate', 'N/A'))],
        ]
        t = Table(meta_data, colWidths=[2*inch, 4*inch])
        t.setStyle(TableStyle([
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.3*inch))

        # --- 2. Executive Summary ---
        story.append(Paragraph("Executive Summary", h2_style))
        story.append(Paragraph(clean(report_data.get(
            'executive_summary', 'N/A')), normal_style))

        # --- 3. Technical Analysis ---
        story.append(Paragraph("Technical Analysis", h2_style))

        story.append(Paragraph("Core Strengths", h3_style))
        for strength in report_data.get('strengths', []):
            story.append(Paragraph(f"• {clean(strength)}", normal_style))

        story.append(Spacer(1, 0.1*inch))
        story.append(Paragraph("Limitations & Concerns", h3_style))
        story.append(
            Paragraph(clean(report_data.get('limitations', 'N/A')), normal_style))

        # --- 4. Code Quality ---
        story.append(Paragraph("Code Quality Assessment", h2_style))
        story.append(
            Paragraph(clean(report_data.get('code_quality', 'N/A')), normal_style))

        # --- 5. Project Fit ---
        story.append(PageBreak())
        story.append(Paragraph("Project Fit & Recommendations", h2_style))

        story.append(Paragraph("Ideal Projects", h3_style))
        story.append(Paragraph(clean(report_data.get(
            'ideal_projects', 'N/A')), normal_style))

        story.append(Paragraph("Projects to Avoid", h3_style))
        story.append(Paragraph(clean(report_data.get(
            'projects_to_avoid', 'N/A')), normal_style))

        # --- 6. Verification Questions ---
        story.append(PageBreak())
        story.append(
            Paragraph("Interview Verification Questions", h2_style))

        for q in report_data.get('verification_questions', []):
            story.append(
                Paragraph(f"<b>Q: {clean(q.get('question', ''))}</b>", normal_style))
            story.append(
                Paragraph(f"<i>Look for:</i> {clean(q.get('look_for', ''))}", normal_style))
            story.append(
                Paragraph(f"<i>Why:</i> {clean(q.get('why', ''))}", normal_style))
            story.append(Spacer(1, 0.15*inch))

        # --- 7. Growth Opportunities ---
        story.append(Paragraph("Growth Opportunities", h2_style))
        for opp in report_data.get('growth_opportunities', []):
            story.append(
                Paragraph(f"<b>Area: {clean(opp.get('area', ''))}</b>", normal_style))
            story.append(Paragraph(
                f"Recommendation: {clean(opp.get('recommendation', ''))}", normal_style))
            story.append(Spacer(1, 0.1*inch))

        # --- 8. Final Verdict ---
        story.append(Spacer(1, 0.3*inch))
        story.append(Paragraph("Final Recommendation", h2_style))
        story.append(Paragraph(clean(report_data.get(
            'final_recommendation', 'N/A')), normal_style))

        # Build PDF
        doc.build(story)
        buffer.seek(0)
        return buffer

    except ImportError:
        st.error("📦 ReportLab not installed. Please run: pip install reportlab")
        return None
    except Exception as e:
        st.error(f"Error generating PDF: {e}")
        return None

# ==========================================
# UPDATED DATABASE SAVE FUNCTION
# ==========================================
def save_report_to_database(db, repo_url: str, parsed_data: Dict, full_narrative: str):
    """Save both structured data and full narrative"""
    report_data = {
        'repo_url': repo_url,
        'parsed_assessment': parsed_data,
        'full_narrative': full_narrative,
        'created_at': datetime.now().isoformat(),
        'experience_level': parsed_data.get('experience_level', 'Unknown'),
        'hourly_rate': parsed_data.get('hourly_rate', 'Not specified')
    }

    # Your database save logic here
    # db.collection('reports').insert(report_data)
    pass

def generate_pdf_report(report_data, repo_name):
    """Generate PDF report using ReportLab"""
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter,
                                topMargin=0.5*inch, bottomMargin=0.5*inch)
        story = []
        styles = getSampleStyleSheet()

        # Custom styles
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#667eea'),
            spaceAfter=30,
            alignment=TA_CENTER
        )

        heading_style = ParagraphStyle(
            'CustomHeading',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors.HexColor('#764ba2'),
            spaceAfter=12,
            spaceBefore=12
        )

        subheading_style = ParagraphStyle(
            'CustomSubHeading',
            parent=styles['Heading3'],
            fontSize=13,
            textColor=colors.HexColor('#1976d2'),
            spaceAfter=8
        )

        # Title
        story.append(Paragraph("VETTED.AI", title_style))
        story.append(
            Paragraph("Technical Due Diligence Report", styles['Heading2']))
        story.append(Spacer(1, 0.3*inch))

        # Metadata
        metadata = [
            ['Repository:', repo_name],
            ['Generated:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
            ['Experience Level:', report_data['profile']['seniority']],
            ['Confidence:', f"{report_data['profile']['confidence']}%"],
        ]
        t = Table(metadata, colWidths=[2*inch, 4*inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f5f5f5')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        story.append(t)
        story.append(Spacer(1, 0.3*inch))

        # Executive Summary
        story.append(Paragraph("Executive Summary", heading_style))
        story.append(Paragraph(report_data.get(
            'executive_summary', 'N/A'), styles['BodyText']))
        story.append(Spacer(1, 0.2*inch))

        # Project Overview
        proj = report_data.get('project_overview', {})
        story.append(Paragraph("Project Overview", heading_style))
        story.append(
            Paragraph(proj.get('description', 'N/A'), styles['BodyText']))
        story.append(Spacer(1, 0.1*inch))

        story.append(Paragraph("Key Features:", subheading_style))
        for feature in proj.get('key_features', []):
            story.append(Paragraph(f"• {feature}", styles['BodyText']))
        story.append(Spacer(1, 0.1*inch))

        story.append(Paragraph("Tech Stack:", subheading_style))
        for tech in proj.get('tech_stack', []):
            story.append(Paragraph(f"• {tech}", styles['BodyText']))
        story.append(Spacer(1, 0.2*inch))

        # Skills Assessment
        story.append(PageBreak())
        story.append(
            Paragraph("Technical Skills Assessment", heading_style))
        for category in report_data.get('skill_categories', []):
            story.append(Paragraph(
                f"{category['category_name']} - {category['proficiency_level']}",
                subheading_style
            ))
            for skill in category.get('specific_skills', []):
                story.append(
                    Paragraph(f"<b>{skill['name']}</b>", styles['BodyText']))
                story.append(
                    Paragraph(f"Evidence: {skill['evidence']}", styles['BodyText']))
                story.append(
                    Paragraph(f"Usage: {skill['usage_pattern']}", styles['BodyText']))
                story.append(Spacer(1, 0.1*inch))

        # Growth Opportunities
        story.append(PageBreak())
        story.append(Paragraph("Growth Opportunities", heading_style))
        for opp in report_data.get('growth_opportunities', []):
            story.append(
                Paragraph(f"<b>{opp['area']}</b>", subheading_style))
            story.append(
                Paragraph(f"Current State: {opp['current_state']}", styles['BodyText']))
            story.append(
                Paragraph(f"Recommendation: {opp['recommendation']}", styles['BodyText']))
            story.append(
                Paragraph(f"Impact: {opp['impact']}", styles['BodyText']))
            story.append(Spacer(1, 0.15*inch))

        # Verification Questions
        story.append(PageBreak())
        story.append(
            Paragraph("Interview Verification Questions", heading_style))
        for q in report_data.get('verification_questions', []):
            story.append(
                Paragraph(f"<b>Category: {q['category']}</b>", subheading_style))
            story.append(
                Paragraph(f"Question: {q['question']}", styles['BodyText']))
            story.append(
                Paragraph(f"Look for: {q['ideal_answer_should_include']}", styles['BodyText']))
            story.append(
                Paragraph(f"Why: {q['why_this_matters']}", styles['BodyText']))
            story.append(Spacer(1, 0.15*inch))

        doc.build(story)
        buffer.seek(0)
        return buffer

    except ImportError:
        st.error(
            "📦 ReportLab not installed. Install with: pip install reportlab")
        return None
    except Exception as e:
        st.error(f"Error generating PDF: {e}")
        return None

def generate_download_report(report_data, repo_name):
    """Generate downloadable report in JSON and text formats"""
    report_json = json.dumps(report_data, indent=2)

    # Create a formatted text version
    text_report = f"""
═══════════════════════════════════════════════════
    VETTED.AI TECHNICAL DUE DILIGENCE REPORT
═══════════════════════════════════════════════════

Repository: {repo_name}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

═══════════════════════════════════════════════════
PROFILE OVERVIEW
═══════════════════════════════════════════════════
Experience Level: {report_data['profile']['seniority']}
Confidence Score: {report_data['profile']['confidence']}%
Primary Role: {report_data['profile']['role']}

═══════════════════════════════════════════════════
EXECUTIVE SUMMARY
═══════════════════════════════════════════════════
{report_data.get('executive_summary', 'N/A')}

═══════════════════════════════════════════════════
PROJECT OVERVIEW
═══════════════════════════════════════════════════
{report_data.get('project_overview', {}).get('description', 'N/A')}

Key Features:
{chr(10).join('• ' + f for f in report_data.get('project_overview', {}).get('key_features', []))}

Tech Stack:
{chr(10).join('• ' + t for t in report_data.get('project_overview', {}).get('tech_stack', []))}

═══════════════════════════════════════════════════
SKILL ASSESSMENT
═══════════════════════════════════════════════════
"""

    for category in report_data.get('skill_categories', []):
        text_report += f"\n{category['category_name']} ({category['proficiency_level']})\n"
        text_report += "─" * 50 + "\n"
        for skill in category.get('specific_skills', []):
            text_report += f"  • {skill['name']}: {skill['evidence']}\n"

    text_report += f"""
═══════════════════════════════════════════════════
HIRING RECOMMENDATION
═══════════════════════════════════════════════════
Ready for Client Projects: {report_data['hirability_assessment']['ready_for_clients']}
Estimated Rate: {report_data['hirability_assessment']['estimated_hourly_rate']}

Best Suited For:
{chr(10).join('✓ ' + p for p in report_data['hirability_assessment']['ideal_project_types'])}

Growth Opportunities:
{chr(10).join('→ ' + a for a in report_data['hirability_assessment'].get('areas_for_growth', []))}

═══════════════════════════════════════════════════
VERIFICATION QUESTIONS
═══════════════════════════════════════════════════
"""

    for q in report_data.get('verification_questions', []):
        text_report += f"\nCategory: {q['category']}\n"
        text_report += f"Q: {q['question']}\n"
        text_report += f"Look for: {q['ideal_answer_should_include']}\n"
        text_report += "─" * 50 + "\n"

    return report_json, text_report

# ==========================================
# 🖥️ STREAMLIT UI
# ==========================================

st.sidebar.title("🔐 System Configuration")
google_key = os.environ.get("GOOGLE_API_KEY")
groq_key = os.environ.get("GROQ_API_KEY")

st.sidebar.success(
    "✅ API Keys Configured" if google_key and groq_key else "⚠️ Missing API Keys")
st.sidebar.divider()

if st.sidebar.button("🔄 New Audit", type="primary"):
    st.session_state.audit_result = None
    st.session_state.deep_research_report = None
    st.session_state.repo_name = None
    st.rerun()

# Main Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Vetted.ai: Digital CTO</h1>
    <p style="color: white; margin: 0;">AI-Powered Technical Due Diligence</p>
</div>
""", unsafe_allow_html=True)

# Show input form only if no results exist
if st.session_state.audit_result is None:
    col1, col2 = st.columns([3, 1])
    with col1:
        repo_input = st.text_area(
            "📂 GitHub Repository URL",
            placeholder="https://github.com/username/repository",
            height=100,
            help="Enter one or more GitHub repository URLs (one per line)"
        )
    with col2:
        st.write("")
        st.write("")
        audit_button = st.button(
            "🚀 Start Audit", type="primary", use_container_width=True)

    # Main Audit Logic
    if audit_button:
        if not repo_input or not google_key or not groq_key:
            st.error(
                "❌ Missing Requirements: API Keys and Repository URL needed")
            st.stop()

        repo_urls = [url.strip() for url in repo_input.replace(
            ',', '\n').split('\n') if url.strip()]
        repo_name = repo_urls[0].split(
            "/")[-1] if "/" in repo_urls[0] else repo_urls[0]
        st.session_state.repo_name = repo_name

        client = Groq(api_key=groq_key)

        # STEP 1: INGESTION
        with st.status("1️⃣ Ingesting Codebase...", expanded=True) as status:
            os.environ["GOOGLE_API_KEY"] = google_key
            if "OPENAI_API_KEY" not in os.environ:
                os.environ["OPENAI_API_KEY"] = "sk-dummy"

            db = DatabaseManager()
            all_docs = []
            analyzed_files = []

            progress_bar = st.progress(0)
            for idx, url in enumerate(repo_urls):
                st.write(f"📥 Cloning {url}...")
                docs = db.prepare_database(
                    url, "github", embedder_type="google")
                # docs.sort(key=lambda x: get_priority_score(
                #     x.meta_data.get('file_path', '')))

                # for d in docs:
                #     path = d.meta_data.get('file_path', '')
                #     score = get_priority_score(path)
                #     if score < 5:
                #         analyzed_files.append(path)
                #         all_docs.append(
                #             f"\n--- {path} ---\n{d.text}")

                progress_bar.progress((idx + 1) / len(repo_urls))

            # full_context = "".join(all_docs)[:MAX_CONTEXT_CHARS]
            full_context, analyzed_files = build_intelligent_context(docs, MAX_CONTEXT_CHARS)
            st.session_state.analyzed_files = analyzed_files
            st.session_state.full_context = full_context
            status.update(label="✅ Context Optimized", state="complete", expanded=False)
            
            # Save to session state for display
            st.session_state.analyzed_files = analyzed_files
            st.write(f"Analyzed {len(analyzed_files)} critical files")
            status.update(label="✅ Ingestion Complete",
                            state="complete", expanded=False)

        # STEP 2: DEEP RESEARCH
        research_history = ""
        with st.status("2️⃣ Deep Analysis in Progress...", expanded=True) as status:
            st.write("🔍 Phase 1: Architecture Analysis...")
            prompt_1 = DEEP_RESEARCH_FIRST_ITERATION_PROMPT.format(
                repo_type="GitHub",
                repo_url=repo_urls[0],
                repo_name=repo_name,
                language_name="English"
            ) + f"\n\nCONTEXT:\n{full_context}"

            res_1 = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt_1}],
                model="openai/gpt-oss-20b",
                temperature=0.0,
                top_p=1.0,
                seed=42
            ).choices[0].message.content

            research_history += f"\nPHASE 1:\n{res_1}\n"

            st.write("🔬 Phase 2: Technical Deep Dive...")
            prompt_final = DEEP_RESEARCH_FINAL_ITERATION_PROMPT.format(
                repo_type="GitHub",
                repo_url=repo_urls[0],
                repo_name=repo_name,
                research_iteration="Final",
                language_name="English"
            ) + f"\n\nPREVIOUS ANALYSIS:\n{research_history}\n\nCONTEXT:\n{full_context}"

            deep_research_report = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt_final}],
                model="openai/gpt-oss-20b",
                temperature=0.0,
                top_p=1.0, 
                seed=42
            ).choices[0].message.content

            st.session_state.deep_research_report = deep_research_report
            status.update(label="✅ Analysis Complete",
                            state="complete", expanded=False)

        # ==========================================
        # STEP 3: FINAL VERDICT (REWRITTEN)
        # ==========================================
        with st.spinner("⚖️ Generating Professional Assessment..."):
            final_prompt = f"""
        You are a senior technical interviewer and CTO conducting technical due diligence on a freelance developer. 
        Analyze their codebase thoroughly and provide a comprehensive, honest assessment.

        RESEARCH FINDINGS:
        {deep_research_report}

        CODE CONTEXT:
        {full_context[:10000]}

        Structure your response with these EXACT section headers (use # for headers):

        # EXECUTIVE SUMMARY
        Write 2-3 paragraphs covering:
        - Who is this developer? What's their experience level and why?
        - What can they realistically build? Be specific.
        - Bottom line: Would you hire them? For what?

        # TECHNICAL ANALYSIS

        ## Core Strengths
        List 3-5 specific technical capabilities with concrete evidence from their code. 
        Don't just say "knows Python" - say "Writes clean, well-structured Python with proper error handling and type hints, as seen in [specific file/pattern]"

        ## Limitations & Concerns
        Be honest about where they'd struggle or need support. Use specific examples.
        This isn't about being harsh - it's about setting realistic expectations.

        ## Code Quality Assessment
        Evaluate:
        - Architecture & Design Patterns: How do they structure code?
        - Testing & Reliability: Do they write tests? Handle errors?
        - Maintainability: Would another dev understand this in 6 months?
        - Performance Awareness: Do they consider efficiency?

        # SPECIALIZATION & PROJECT FIT

        ## Ideal Projects
        What types of projects would they excel at? Be specific about complexity, domain, and tech stack.

        ## Projects to Avoid
        What should they NOT take on? Where would they likely fail or need heavy support?

        ## Recommended Hourly Rate
        Provide a range with justification. Consider: skill level, code quality, speed/efficiency, market rates.

        # VERIFICATION QUESTIONS
        Create 4-6 interview questions that would validate your assessment. For each:
        - **Question:** [The actual question]
        - **What to look for:** Key points a strong answer should cover
        - **Why this matters:** What this reveals about their capabilities

        # GROWTH OPPORTUNITIES
        Identify 3-4 areas for improvement:
        - **Area:** [Skill/practice to develop]
        - **Current State:** [What you observed in their code]
        - **Recommendation:** [Specific, actionable advice]
        - **Impact:** [How this would improve their hirability/rate]

        # RED FLAGS & RISK ASSESSMENT
        Be direct: What concerns you? What could go wrong if someone hires them?
        If there are no major red flags, say so clearly.

        # FINAL RECOMMENDATION
        One paragraph: Clear guidance on whether to hire, for what types of work, and what support/oversight they might need.

        ---

        CRITICAL RULES:
        - Be specific. Use examples from their actual code.
        - Be honest. If something concerns you, say it directly.
        - Be constructive. Frame weaknesses as growth opportunities.
        - Be realistic about rates and capabilities.
        - Write like a human CTO, not a form-filling robot.
        """

            try:
                completion = client.chat.completions.create(
                    messages=[{"role": "user", "content": final_prompt}],
                    model="openai/gpt-oss-20b",
                    temperature=0.0,  # Slightly higher for more natural writing
                    top_p=1.0,
                    seed=42
                )

                narrative_response = completion.choices[0].message.content

                # Parse the narrative into structured data
                parsed_result = parse_narrative_assessment(
                    narrative_response)

                # Store both the rich narrative AND parsed structure
                st.session_state.audit_result = parsed_result
                st.session_state.full_narrative = narrative_response

                # Save to database (you might want to store the full narrative too)
                save_report_to_database(
                    db, repo_urls[0], parsed_result, narrative_response)

                st.success("✅ Audit Complete!")
                st.rerun()

            except Exception as e:
                st.error(f"❌ Error during assessment: {e}")
                st.exception(e)

if st.session_state.audit_result is not None:
    result = st.session_state.audit_result
    repo_name = st.session_state.repo_name
    deep_research_report = st.session_state.deep_research_report
    full_narrative = st.session_state.get('full_narrative', '')

    st.divider()

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview",
        "🔍 Deep Dive",
        "🎯 Project Fit",
        "💡 Growth & Questions",
        "⚠️ Risk Assessment",
        "📋 Research Report"
    ])

    # TAB 1: OVERVIEW
    with tab1:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Experience Level", result.get(
                'experience_level', 'N/A'))
        with col2:
            st.metric("Recommended Rate", result.get('hourly_rate', 'N/A'))
        with col3:
            # Count of growth opportunities
            growth_count = len(result.get('growth_opportunities', []))
            st.metric("Growth Areas", growth_count)
            st.metric("Files Analyzed", len(st.session_state.analyzed_files))

        st.markdown("### 📝 Executive Summary")
        st.info(result.get('executive_summary', 'No summary available'))

        st.markdown("### ✨ Key Strengths")
        for strength in result.get('strengths', []):
            st.markdown(f"✓ {strength}")

        st.markdown("### 🎯 Final Recommendation")
        st.success(result.get('final_recommendation', 'Not provided'))

    # TAB 2: DEEP DIVE
    with tab2:
        st.markdown("### 💪 Core Strengths (Detailed)")
        for strength in result.get('strengths', []):
            st.markdown(f"""
            <div class="insight-box">
                {strength}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### ⚠️ Limitations & Concerns")
        st.warning(result.get('limitations', 'None identified'))

        st.markdown("### 🏗️ Code Quality Assessment")
        st.markdown(result.get('code_quality', 'Not assessed'))

    # TAB 3: PROJECT FIT
    with tab3:
        st.markdown("### ✅ Ideal Projects")
        st.markdown(result.get('ideal_projects', 'Not specified'))

        st.markdown("### ❌ Projects to Avoid")
        st.markdown(result.get('projects_to_avoid', 'None specified'))

        st.markdown("### 💰 Hourly Rate Justification")
        st.info(f"**Rate:** {result.get('hourly_rate', 'N/A')}")
        st.markdown(result.get('hourly_rate_justification', ''))

    # TAB 4: GROWTH & QUESTIONS
    with tab4:
        st.markdown("### 💡 Growth Opportunities")
        for opp in result.get('growth_opportunities', []):
            st.markdown(f"""
            <div class="growth-tip">
                <strong>📌 {opp['area']}</strong><br>
                <em>Current State:</em> {opp['current_state']}<br>
                <strong>💡 Recommendation:</strong> {opp['recommendation']}<br>
                <em>Impact:</em> {opp['impact']}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 🎤 Verification Questions")
        for q in result.get('verification_questions', []):
            with st.expander(f"**{q['question'][:60]}...**", expanded=False):
                st.markdown(f"""
                <div class="verification-content">
                    <div class="verification-question">
                        <strong>Question:</strong> {q['question']}
                    </div>
                    <div class="verification-lookfor">
                        <strong>Look for:</strong> {q['look_for']}
                    </div>
                    <div class="verification-why">
                        <strong>Why:</strong> {q['why']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # TAB 5: RISK ASSESSMENT
    with tab5:
        st.markdown("### ⚠️ Red Flags & Risk Assessment")
        if "none" in result.get('red_flags', '').lower():
            st.success(result.get('red_flags', 'None identified'))
        else:
            st.warning(result.get('red_flags', 'None identified'))

        st.markdown("### 🎯 Final Recommendation")
        st.info(result.get('final_recommendation', 'Not provided'))

    # TAB 6: RESEARCH REPORT
    with tab6:
        st.markdown("### 📄 Detailed Research Findings")
        st.markdown(deep_research_report)

        if full_narrative:
            st.markdown("### 📝 Full Narrative Assessment")
            with st.expander("View Complete Analysis", expanded=False):
                st.markdown(full_narrative)

    # ==========================================
    # DOWNLOAD SECTION
    # ==========================================
    st.divider()
    
    # === NEW: Files Analyzed Tab ===
    tab_files = st.expander("Files Analyzed in This Report", expanded=False)
    
    with tab_files:
        st.markdown("### Files Used for Assessment")
        st.caption(f"Total: **{len(st.session_state.analyzed_files)}** high-priority files were analyzed (entrypoints, core logic, config, notebooks, etc.)")

        if st.session_state.analyzed_files:
            # Group by directory for better readability
            file_tree = {}
            for file in sorted(st.session_state.analyzed_files):
                parts = file.split("/")
                if len(parts) > 1:
                    folder = parts[0]
                    name = "/".join(parts[1:]) if len(parts) > 2 else parts[1]
                else:
                    folder = "(root)"
                    name = file
                
                if folder not in file_tree:
                    file_tree[folder] = []
                file_tree[folder].append(name)

            for folder, files in file_tree.items():
                with st.expander(f"📁 {folder} ({len(files)} files)", expanded=(folder in ["src", "app", "(root)"])):
                    for f in files:
                        st.markdown(f"• `{f}`")
        else:
            st.info("No files were analyzed (this shouldn't happen).")
            
    st.markdown("### 📥 Download Report")

    col1, col2, col3 = st.columns(3)

    # Updated download functions
    with col1:
        # JSON with both structure AND narrative
        download_data = {
            'parsed_assessment': result,
            'full_narrative': full_narrative,
            'repo_name': repo_name,
            'generated_at': datetime.now().isoformat()
        }
        json_report = json.dumps(download_data, indent=2)

        st.download_button(
            label="📄 Download JSON",
            data=json_report,
            file_name=f"vetted_ai_report_{repo_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )

    with col2:
        # Text report uses the full narrative
        st.download_button(
            label="📝 Download Full Report",
            data=full_narrative,
            file_name=f"vetted_ai_report_{repo_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )

    with col3:
        # PDF (you'll need to adapt your PDF generator)
        pdf_buffer = generate_pdf_report_narrative(
            result, full_narrative, repo_name)
        if pdf_buffer:
            st.download_button(
                label="📕 Download PDF",
                data=pdf_buffer,
                file_name=f"vetted_ai_report_{repo_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
