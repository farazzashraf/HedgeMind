"""
Database package for Vetted.ai

Supabase: Structured data (candidates, projects, skills, etc.)
Qdrant: Vector embeddings for semantic search
"""

from .supabase_client import SupabaseClient, get_supabase_client
from .qdrant_client import QdrantVectorDB, get_qdrant_client, SemanticSearch, get_semantic_search

__all__ = [
    "SupabaseClient",
    "get_supabase_client",
    "QdrantVectorDB",
    "get_qdrant_client",
    "SemanticSearch",
    "get_semantic_search"
]
