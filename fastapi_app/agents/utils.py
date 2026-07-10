import logging
import sys
from typing import Any, Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# ============================================================================
# IMPORTS & CLIENT INITIALIZATION
# ============================================================================

try:
    from api.tools.embedder import get_embedder
except ImportError as e:
    logger.critical(f"CRITICAL: Could not import embedder. Error: {e}")
    sys.exit(1)

# Database imports
try:
    from database import get_supabase_client, get_qdrant_client
    DATABASE_AVAILABLE = True
    logger.info("✅ Database clients available (Supabase + Qdrant)")
except ImportError as e:
    logger.warning(f"Database clients not available: {e}. Data will not be persisted.")
    DATABASE_AVAILABLE = False


def setup_task_logger(name: str, log_file: str):
    """Sets up a specific logger for agent traces."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False # Prevent double logging to root

    # Clear existing handlers to prevent duplicate lines if node runs twice
    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s | %(name)s | \n%(message)s\n' + '-'*80)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

# Global cache for database clients to avoid redundant connection/index checks
_QDRANT_CLIENT_CACHE = None
_GP_EMBEDDER_CACHE = None

def qdrant_retrieve(
    query: str,
    candidate_id: Optional[str] = None,
    project_id: Optional[str] = None,
    top_k: int = 5, 
    score_threshold: float = 0.1, 
    file_type: Optional[str] = None,
    task_type: str = "search_query"
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity."""
    global _QDRANT_CLIENT_CACHE, _GP_EMBEDDER_CACHE
    try:
        if not DATABASE_AVAILABLE:
            return []

        if _GP_EMBEDDER_CACHE is None:
             _GP_EMBEDDER_CACHE = get_embedder(embedder_type="ollama")

        prefixed_query = f"{task_type}: {query}"
        query_vec = _GP_EMBEDDER_CACHE(query)
        
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(query_vec.data[0], 'embedding') else query_vec.data

        if _QDRANT_CLIENT_CACHE is None:
            _QDRANT_CLIENT_CACHE = get_qdrant_client()
            
        results = _QDRANT_CLIENT_CACHE.search_repo_documents(
            query_embedding=query_vec,
            limit=top_k,
            score_threshold=score_threshold,
            candidate_id=candidate_id,
            project_id=project_id,
            file_type=file_type
        )
        return results
    except Exception as e:
        logger.error(f"Qdrant retrieval error: {e}")
        return []
