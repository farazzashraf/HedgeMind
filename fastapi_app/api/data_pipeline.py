import adalflow as adal
from adalflow.core.types import Document, List
from adalflow.components.data_process import TextSplitter, ToEmbeddings
import os
import subprocess
import json
import tiktoken
import logging
import base64
import glob
from adalflow.utils import get_adalflow_default_root_path
from api.config import configs, DEFAULT_EXCLUDED_DIRS, DEFAULT_EXCLUDED_FILES
from api.ollama_patch import OllamaDocumentProcessor
from urllib.parse import urlparse, urlunparse, quote
import requests
from requests.exceptions import RequestException
import signal
from api.tools.embedder import get_embedder

# Configure logging
logger = logging.getLogger(__name__)

# Database imports for vector storage
try:
    from database import get_qdrant_client
    QDRANT_AVAILABLE = True
    logger.info("✅ Qdrant client available for vector storage")
except ImportError as e:
    QDRANT_AVAILABLE = False
    logger.warning(
        f"Qdrant client not available - repo documents will not be persisted to vector DB: {e}")

# Maximum token limit for OpenAI embedding models
MAX_EMBEDDING_TOKENS = 8192

# Track clone subprocess PIDs per assessment so they can be terminated on cancel
clone_processes = {}


def register_clone_pid(assessment_id: str, pid: int):
    if not assessment_id:
        return
    clone_processes.setdefault(assessment_id, []).append(pid)


def clear_clone_pids(assessment_id: str):
    try:
        clone_processes.pop(assessment_id, None)
    except Exception:
        pass


def kill_clone_processes(assessment_id: str):
    pids = clone_processes.get(assessment_id) or []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
    clear_clone_pids(assessment_id)


def count_tokens(text: str, embedder_type: str = None, is_ollama_embedder: bool = None) -> int:
    """
    Count the number of tokens in a text string using tiktoken.
    """
    try:
        # Handle backward compatibility
        if embedder_type is None and is_ollama_embedder is not None:
            embedder_type = 'ollama' if is_ollama_embedder else None

        # Determine embedder type if not specified
        if embedder_type is None:
            from api.config import get_embedder_type
            embedder_type = get_embedder_type()

        # Choose encoding based on embedder type
        if embedder_type == 'ollama':
            # Ollama typically uses cl100k_base encoding
            encoding = tiktoken.get_encoding("cl100k_base")
        # elif embedder_type == 'google':
        #     # Google uses similar tokenization to GPT models for rough estimation
        #     encoding = tiktoken.get_encoding("cl100k_base")
        # else:  # OpenAI or default
        #     # Use OpenAI embedding model encoding
        #     encoding = tiktoken.encoding_for_model("text-embedding-3-small")
            

        return len(encoding.encode(text))
    except Exception as e:
        # Fallback to a simple approximation if tiktoken fails
        logger.warning(f"Error counting tokens with tiktoken: {e}")
        # Rough approximation: 4 characters per token
        return len(text) // 4


def download_repo(repo_url: str, local_path: str, repo_type: str = None, access_token: str = None, assessment_id: str = None) -> str:
    """
    Downloads a Git repository (GitHub, GitLab, or Bitbucket) to a specified local path.
    """
    try:
        # Check if Git is installed
        logger.info(f"Preparing to clone repository to {local_path}")
        subprocess.run(
            ["git", "--version"],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Check if repository already exists
        if os.path.exists(local_path) and os.listdir(local_path):
            # Directory exists and is not empty
            logger.warning(
                f"Repository already exists at {local_path}. Using existing repository.")
            return f"Using existing repository at {local_path}"

        # Ensure the local path exists
        os.makedirs(local_path, exist_ok=True)

        # Prepare the clone URL with access token if provided
        clone_url = repo_url
        if access_token:
            parsed = urlparse(repo_url)
            # URL-encode the token to handle special characters
            encoded_token = quote(access_token, safe='')
            # Determine the repository type and format the URL accordingly
            if repo_type == "github":
                # Format: https://{token}@{domain}/owner/repo.git
                clone_url = urlunparse(
                    (parsed.scheme, f"{encoded_token}@{parsed.netloc}", parsed.path, '', '', ''))
            elif repo_type == "gitlab":
                # Format: https://oauth2:{token}@gitlab.com/owner/repo.git
                clone_url = urlunparse(
                    (parsed.scheme, f"oauth2:{encoded_token}@{parsed.netloc}", parsed.path, '', '', ''))
            elif repo_type == "bitbucket":
                # Format: https://x-token-auth:{token}@bitbucket.org/owner/repo.git
                clone_url = urlunparse(
                    (parsed.scheme, f"x-token-auth:{encoded_token}@{parsed.netloc}", parsed.path, '', '', ''))

            logger.info("Using access token for authentication")

        # Clone the repository using Popen so we can capture the PID and allow external termination
        # 🚨 removed --depth=1 to allow full history verification
        logger.info(f"Cloning repository from {repo_url} to {local_path} (full history)")
        process = subprocess.Popen(
            ["git", "clone", "--single-branch", clone_url, local_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        # Register pid for potential cancellation
        try:
            register_clone_pid(assessment_id, process.pid)
        except Exception:
            pass

        stdout, stderr = process.communicate()

        # Clear registered pid after completion
        try:
            if assessment_id:
                pids = clone_processes.get(assessment_id, [])
                if process.pid in pids:
                    pids.remove(process.pid)
        except Exception:
            pass

        if process.returncode != 0:
            error_msg = stderr.decode(
                'utf-8') if isinstance(stderr, bytes) else str(stderr)
            # Sanitize error message to remove any tokens
            if access_token:
                error_msg = error_msg.replace(access_token, "***TOKEN***")
                encoded_token = quote(access_token, safe='')
                error_msg = error_msg.replace(encoded_token, "***TOKEN***")
            raise ValueError(f"Error during cloning: {error_msg}")

        logger.info("Repository cloned successfully")
        return stdout.decode("utf-8")

    except subprocess.CalledProcessError as e:
        error_msg = e.stderr.decode('utf-8')
        # Sanitize error message to remove any tokens
        if access_token:
            error_msg = error_msg.replace(access_token, "***TOKEN***")
            encoded_token = quote(access_token, safe='')
            error_msg = error_msg.replace(encoded_token, "***TOKEN***")
        raise ValueError(f"Error during cloning: {error_msg}")
    except Exception as e:
        raise ValueError(f"An unexpected error occurred: {str(e)}")


# Alias for backward compatibility
download_github_repo = download_repo


def verify_repo_authenticity(repo_path: str, candidate_emails: List[str]):
    """
    Verifies if any of the candidate's emails appear in the git commit history.
    """
    if not candidate_emails:
        logger.warning("No candidate emails provided for verification. Skipping.")
        return

    logger.info(f"Adding authenticity verification for {candidate_emails} in {repo_path}")
    
    try:
        # Get all commit author emails
        result = subprocess.run(
            ["git", "log", "--all", "--format=%ae"],
            cwd=repo_path,
            capture_output=True,
            text=True,
            check=True
        )
        emails = set(email.strip().lower() for email in result.stdout.splitlines())
        
        if any(email.lower() in emails for email in candidate_emails):
            logger.info("✅ Authenticity Verified: Candidate email found in commit logs.")
            return

        # 2. .ipynb Exception: If the repo contains notebooks, we bypass the error
        notebook_found = any(f.endswith(".ipynb") for f in os.listdir(repo_path))
        if notebook_found:
             logger.warning("⚠️ Authenticity Verification Skipped: Repository contains .ipynb files.")
             return

        # Failure Case
        found_list = list(emails)
        logger.error(f"❌ Authenticity Failed: None of {candidate_emails} found in {len(emails)} commit authors.")
        logger.info(f"Found authors: {found_list[:10]}...") 
        
        raise ValueError(f"Authenticity Check Failed: None of {candidate_emails} found in repo. Found authors: {found_list[:5]}...")

    except subprocess.CalledProcessError as e:
        logger.warning(f"Could not run git log for verification: {e}")
        if "not a git repository" in str(e):
             raise ValueError("Target is not a valid git repository.")
    except Exception as e:
        logger.error(f"Error during authenticity check: {e}")
        raise


# def read_all_documents(path: str, embedder_type: str = None, is_ollama_embedder: bool = None,
#                        excluded_dirs: List[str] = None, excluded_files: List[str] = None,
#                        included_dirs: List[str] = None, included_files: List[str] = None):
#     """
#     Recursively reads all documents in a directory and its subdirectories.
#     """
#     # Handle backward compatibility
#     if embedder_type is None and is_ollama_embedder is not None:
#         embedder_type = 'ollama' if is_ollama_embedder else None
#     documents = []
#     # File extensions to look for, prioritizing code files
#     code_extensions = [".ipynb", ".py", ".js", ".ts", ".java", ".cpp", ".c", ".h", ".hpp", ".go", ".rs",
#                        ".jsx", ".tsx", ".html", ".css", ".php", ".swift", ".cs"]
#     doc_extensions = [".md", ".txt", ".rst", ".json", ".yaml", ".yml"]

#     # Determine filtering mode: inclusion or exclusion
#     use_inclusion_mode = (included_dirs is not None and len(included_dirs) > 0) or (
#         included_files is not None and len(included_files) > 0)

#     if use_inclusion_mode:
#         final_included_dirs = set(included_dirs) if included_dirs else set()
#         final_included_files = set(included_files) if included_files else set()
        
#         included_dirs = list(final_included_dirs)
#         included_files = list(final_included_files)
#         excluded_dirs = []
#         excluded_files = []
#         logger.info(f"Using inclusion mode: dirs={len(included_dirs)}, files={len(included_files)}")
#     else:
#         final_excluded_dirs = set(DEFAULT_EXCLUDED_DIRS)
#         final_excluded_files = set(DEFAULT_EXCLUDED_FILES)

#         # Add exclusions from config
#         if "file_filters" in configs and "excluded_dirs" in configs["file_filters"]:
#             final_excluded_dirs.update(configs["file_filters"]["excluded_dirs"])
#         if "file_filters" in configs and "excluded_files" in configs["file_filters"]:
#             final_excluded_files.update(configs["file_filters"]["excluded_files"])

#         if excluded_dirs is not None:
#             final_excluded_dirs.update(excluded_dirs)
#         if excluded_files is not None:
#             final_excluded_files.update(excluded_files)

#         excluded_dirs = list(final_excluded_dirs)
#         excluded_files = list(final_excluded_files)
#         included_dirs = []
#         included_files = []
#         logger.info(f"Using exclusion mode: dirs={len(excluded_dirs)}, files={len(excluded_files)}")

#     logger.info(f"Reading documents from {path}")

#     def should_process_file(file_path: str, use_inclusion: bool, included_dirs: List[str], included_files: List[str],
#                             excluded_dirs: List[str], excluded_files: List[str]) -> bool:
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
#             elif not included_dirs and included_files:
#                 pass
#             elif included_dirs and not included_files:
#                 pass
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

#     # Process code files
#     for ext in code_extensions:
#         files = glob.glob(f"{path}/**/*{ext}", recursive=True)
#         for file_path in files:
#             if not should_process_file(file_path, use_inclusion_mode, included_dirs, included_files, excluded_dirs, excluded_files):
#                 continue
#             try:
#                 with open(file_path, "r", encoding="utf-8") as f:
#                     content = f.read()
#                     relative_path = os.path.relpath(file_path, path)
#                     is_implementation = (
#                         not relative_path.startswith("test_")
#                         and not relative_path.startswith("app_")
#                         and "test" not in relative_path.lower()
#                     )
#                     token_count = count_tokens(content, embedder_type)
#                     if token_count > MAX_EMBEDDING_TOKENS * 10:
#                         logger.warning(f"Skipping large file {relative_path}: {token_count} tokens")
#                         continue

#                     doc = Document(
#                         text=content,
#                         meta_data={
#                             "file_path": relative_path,
#                             "type": ext[1:],
#                             "is_code": True,
#                             "is_implementation": is_implementation,
#                             "title": relative_path,
#                             "token_count": token_count,
#                         },
#                     )

#                     documents.append(doc)
#             except Exception as e:
#                 logger.error(f"Error reading {file_path}: {e}")

#     # Process doc files
#     for ext in doc_extensions:
#         files = glob.glob(f"{path}/**/*{ext}", recursive=True)
#         for file_path in files:
#             if not should_process_file(file_path, use_inclusion_mode, included_dirs, included_files, excluded_dirs, excluded_files):
#                 continue
#             try:
#                 with open(file_path, "r", encoding="utf-8") as f:
#                     content = f.read()
#                     relative_path = os.path.relpath(file_path, path)
#                     token_count = count_tokens(content, embedder_type)
#                     if token_count > MAX_EMBEDDING_TOKENS:
#                         logger.warning(f"Skipping large file {relative_path}: {token_count} tokens")
#                         continue

#                     doc = Document(
#                         text=content,
#                         meta_data={
#                             "file_path": relative_path,
#                             "type": ext[1:],
#                             "is_code": False,
#                             "is_implementation": False,
#                             "title": relative_path,
#                             "token_count": token_count,
#                         },
#                     )
#                     documents.append(doc)
#             except Exception as e:
#                 logger.error(f"Error reading {file_path}: {e}")

#     logger.info(f"Found {len(documents)} documents")
#     return documents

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
    
import json

# def parse_ipynb(file_path):
#     """Extract code, markdown, AND outputs from Jupyter notebooks."""
#     try:
#         with open(file_path, 'r', encoding='utf-8') as f:
#             notebook = json.load(f)
        
#         extracted = []
        
#         for cell in notebook.get('cells', []):
#             cell_type = cell.get('cell_type')
            
#             # --- 1. Extract Cell Source (Code or Markdown) ---
#             source = cell.get('source', [])
#             if isinstance(source, list):
#                 source_text = "".join(source)
#             else:
#                 source_text = str(source)
            
#             if cell_type == 'markdown':
#                 extracted.append(f"--- [MARKDOWN] ---\n{source_text}")
            
#             elif cell_type == 'code':
#                 extracted.append(f"--- [CODE] ---\n{source_text}")
                
#                 # --- 2. Extract Cell Outputs ---
#                 outputs = cell.get('outputs', [])
#                 for output in outputs:
#                     output_type = output.get('output_type')
#                     output_text = ""
                    
#                     # Case A: text stream (e.g., print outputs)
#                     if output_type == 'stream':
#                         text = output.get('text', [])
#                         output_text = "".join(text) if isinstance(text, list) else str(text)
                        
#                     # Case B: calculated results or data (e.g., df.head() or returned variables)
#                     elif output_type in ['execute_result', 'display_data']:
#                         data = output.get('data', {})
#                         # We prioritize plain text representation
#                         if 'text/plain' in data:
#                             text = data['text/plain']
#                             output_text = "".join(text) if isinstance(text, list) else str(text)
                    
#                     # Case C: Errors (tracebacks)
#                     elif output_type == 'error':
#                         ename = output.get('ename', 'Error')
#                         evalue = output.get('evalue', '')
#                         output_text = f"Error: {ename} - {evalue}"
#                         # Note: 'traceback' field is also available in 'output' if needed
                    
#                     if output_text.strip():
#                         extracted.append(f"--- [OUTPUT] ---\n{output_text}")

#         return "\n\n".join(extracted)

#     except Exception as e:
#         print(f"Error parsing {file_path}: {e}")
#         return ""

def read_all_documents(path: str, embedder_type: str = None, is_ollama_embedder: bool = None,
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



def prepare_data_pipeline(embedder_type: str = None, is_ollama_embedder: bool = None):
    from api.config import get_embedder_config, get_embedder_type
    if embedder_type is None and is_ollama_embedder is not None:
        embedder_type = 'ollama' if is_ollama_embedder else None
    if embedder_type is None:
        embedder_type = get_embedder_type()

    splitter = TextSplitter(**configs["text_splitter"])
    embedder_config = get_embedder_config()
    embedder = get_embedder(embedder_type=embedder_type)

    if embedder_type == 'ollama':
        embedder_transformer = OllamaDocumentProcessor(embedder=embedder)
    else:
        batch_size = embedder_config.get("batch_size", 500)
        embedder_transformer = ToEmbeddings(embedder=embedder, batch_size=batch_size)

    data_transformer = adal.Sequential(splitter, embedder_transformer)
    return data_transformer


def transform_and_embed_documents(
    documents: List[Document],
    embedder_type: str = None,
    candidate_id: str = None,
    project_id: str = None
) -> List[Document]:
    data_transformer = prepare_data_pipeline(embedder_type)
    logger.info(f"Transforming {len(documents)} documents...")
    transformed_docs = data_transformer(documents)
    logger.info(f"Transformed into {len(transformed_docs)} chunks with embeddings")

    if candidate_id and project_id and QDRANT_AVAILABLE:
        # Check against string 'True' as well, just in case specific logic failed elsewhere
        if str(project_id) == "True":
             logger.error("❌ Blocking Qdrant storage: project_id is 'True'.")
        else:
             stored_count = store_documents_to_qdrant(transformed_docs, candidate_id, project_id)
             logger.info(f"📦 Stored {stored_count} documents to Qdrant")
    elif not QDRANT_AVAILABLE:
        logger.warning("⚠️ Qdrant not available - embeddings not persisted")

    return transformed_docs


def store_documents_to_qdrant(
    documents: List[Document],
    candidate_id: str,
    project_id: str
) -> int:
    if not QDRANT_AVAILABLE:
        return 0
    
    # Extra safety check against boolean project_id
    if project_id is True or str(project_id) == "True":
        logger.error(f"❌ Failed to store: project_id is invalid ({project_id})")
        return 0

    try:
        vector_db = get_qdrant_client()
        doc_data = []
        embeddings = []

        for doc in documents:
            if not hasattr(doc, 'vector') or doc.vector is None:
                continue
            doc_data.append({
                "file_path": doc.meta_data.get("file_path", ""),
                "text": doc.text,
                "file_type": doc.meta_data.get("type", ""),
                "is_code": doc.meta_data.get("is_code", True)
            })
            embeddings.append(doc.vector)

        if not doc_data:
            return 0

        batch_size = 100
        total_stored = 0
        for i in range(0, len(doc_data), batch_size):
            batch_docs = doc_data[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            stored = vector_db.store_repo_documents_batch(
                candidate_id=candidate_id,
                project_id=project_id,
                documents=batch_docs,
                embeddings=batch_embeddings
            )
            total_stored += stored

        logger.info(f"Stored {total_stored} documents to Qdrant for project: {project_id}")
        return total_stored
    except Exception as e:
        logger.error(f"Failed to store documents to Qdrant: {e}")
        return 0


# ============================================================================
# MAIN PIPELINE CLASS
# ============================================================================

class DatabaseManager:
    def __init__(self):
        self.repo_url_or_path = None
        self.repo_paths = None
        self.fraud_analysis = {}

    def prepare_database(self, repo_url_or_path: str, repo_type: str = None, access_token: str = None,
                         embedder_type: str = None, is_ollama_embedder: bool = None,
                         excluded_dirs: List[str] = None, excluded_files: List[str] = None,
                         included_dirs: List[str] = None, included_files: List[str] = None,
                         candidate_emails: List[str] = None, candidate_id: str = None, project_id: str = None,
                         store_to_qdrant: bool = True, assessment_id: str = None) -> List[Document]:
        
        # --- 🚨 CRITICAL FIX: ARGUMENT MISMATCH PROTECTION ---
        # This catches the case where `db.prepare_database(url, type, token, True)` is called
        # causing `project_id` to absorb the `store_to_qdrant` boolean.
        if project_id is True or project_id is False:
            logger.error(f"❌ CRITICAL: 'project_id' received boolean {project_id}. Fixing mismatch.")
            # Recover intent
            real_store_to_qdrant_intent = project_id
            
            # Generate valid project_id from URL
            extracted_id = self._extract_repo_name_from_url(repo_url_or_path, repo_type)
            logger.warning(f"⚠️ Auto-correcting project_id to '{extracted_id}'")
            
            project_id = extracted_id
            store_to_qdrant = real_store_to_qdrant_intent
        # -----------------------------------------------------

        # Handle backward compatibility
        if embedder_type is None and is_ollama_embedder is not None:
            embedder_type = 'ollama' if is_ollama_embedder else None

        self.reset_database()
        self._create_repo(repo_url_or_path, repo_type, access_token, assessment_id=assessment_id, candidate_emails=candidate_emails)

        # Prepare database and store
        documents = self.prepare_db_index(
            embedder_type=embedder_type,
            excluded_dirs=excluded_dirs,
            excluded_files=excluded_files,
            included_dirs=included_dirs,
            included_files=included_files,
            candidate_id=candidate_id,
            project_id=project_id,
            store_to_qdrant=store_to_qdrant
        )

        return documents

    def reset_database(self):
        self.repo_url_or_path = None
        self.repo_paths = None

    def _extract_repo_name_from_url(self, repo_url_or_path: str, repo_type: str) -> str:
        url_parts = repo_url_or_path.rstrip('/').split('/')
        if repo_type in ["github", "gitlab", "bitbucket"] and len(url_parts) >= 5:
            owner = url_parts[-2]
            repo = url_parts[-1].replace(".git", "")
            repo_name = f"{owner}_{repo}"
        else:
            repo_name = url_parts[-1].replace(".git", "")
        return repo_name

    def _create_repo(self, repo_url_or_path: str, repo_type: str = None, access_token: str = None, assessment_id: str = None, candidate_emails: List[str] = None) -> None:
        logger.info(f"Preparing repo storage for {repo_url_or_path}...")
        try:
            if assessment_id:
                self.assessment_id = assessment_id

            repo_url_or_path = repo_url_or_path.strip()
            root_path = get_adalflow_default_root_path()
            os.makedirs(root_path, exist_ok=True)

            if repo_url_or_path.startswith("https://") or repo_url_or_path.startswith("http://"):
                repo_name = self._extract_repo_name_from_url(repo_url_or_path, repo_type)
                save_repo_dir = os.path.join(root_path, "repos", repo_name)
                if not (os.path.exists(save_repo_dir) and os.listdir(save_repo_dir)):
                    download_repo(repo_url_or_path, save_repo_dir, repo_type, access_token, assessment_id=assessment_id)
                else:
                    logger.info(f"Repository already exists at {save_repo_dir}")
            else:
                repo_name = os.path.basename(repo_url_or_path)
                save_repo_dir = repo_url_or_path
            
            # 🔍 Verify Authenticity Logic - DISABLED FOR FASTER ANALYSIS
            # Skip email verification to speed up portfolio analysis
            # if candidate_emails:
            #     verify_repo_authenticity(save_repo_dir, candidate_emails)

            save_db_file = os.path.join(root_path, "databases", f"{repo_name}.pkl")
            os.makedirs(save_repo_dir, exist_ok=True)
            os.makedirs(os.path.dirname(save_db_file), exist_ok=True)

            self.repo_paths = {
                "save_repo_dir": save_repo_dir,
                "save_db_file": save_db_file,
            }
            self.repo_url_or_path = repo_url_or_path
        except Exception as e:
            logger.error(f"Failed to create repository structure: {e}")
            raise

    def prepare_db_index(self, embedder_type: str = None, is_ollama_embedder: bool = None,
                         excluded_dirs: List[str] = None, excluded_files: List[str] = None,
                         included_dirs: List[str] = None, included_files: List[str] = None,
                         candidate_id: str = None, project_id: str = None,
                         store_to_qdrant: bool = True) -> List[Document]:
        if embedder_type is None and is_ollama_embedder is not None:
            embedder_type = 'ollama' if is_ollama_embedder else None

        logger.info(f"Reading documents from {self.repo_paths['save_repo_dir']}...")
        documents = read_all_documents(
            self.repo_paths["save_repo_dir"],
            embedder_type=embedder_type,
            excluded_dirs=excluded_dirs,
            excluded_files=excluded_files,
            included_dirs=included_dirs,
            included_files=included_files
        )
        logger.info(f"Read {len(documents)} documents from repo")

        transformed_docs = transform_and_embed_documents(
            documents,
            embedder_type=embedder_type,
            candidate_id=candidate_id,
            project_id=project_id
        )
        return transformed_docs

    # --- 🚨 FIXED PREPARE_RETRIEVER WRAPPER ---
    def prepare_retriever(self, repo_url_or_path: str, repo_type: str = None, access_token: str = None, **kwargs):
        """
        Prepare the retriever for a repository.
        Accepts **kwargs to pass critical IDs like candidate_id and project_id.
        """
        # Ensure we pass all arguments to prepare_database
        return self.prepare_database(
            repo_url_or_path=repo_url_or_path, 
            repo_type=repo_type, 
            access_token=access_token,
            **kwargs
        )