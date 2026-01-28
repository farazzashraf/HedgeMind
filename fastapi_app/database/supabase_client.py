"""
Supabase Database Client for Vetted.ai
Handles STRUCTURED data only - scores, levels, comma-separated lists
Unstructured data (biography, blueprints, reports) stored in Qdrant
"""

import os
import logging
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from supabase import create_client, Client

load_dotenv()

logger = logging.getLogger(__name__)


class SupabaseClient:
    """
    Supabase client for Vetted.ai - stores structured candidate data only
    """

    def __init__(self):
        """Initialize Supabase client"""
        self.supabase_url = os.getenv("SUPABASE_URL")
        self.supabase_key = os.getenv("SUPABASE_SERVICE_KEY")

        if not self.supabase_url or not self.supabase_key:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_KEY must be set")

        self.client: Client = create_client(
            self.supabase_url, self.supabase_key)
        logger.info("Supabase client initialized")

    # Inside SupabaseClient class...

    def execute_query(self, query: str) -> List[Dict[str, Any]]:
        """
        Executes a raw SQL query safely via the 'exec_sql' RPC.
        Enforces Read-Only logic.
        """
        # 1. Python-side Guardrail (Basic check)
        query = query.strip().rstrip(';')
        query_lower = query.lower()
        if not query_lower.startswith("select") and not query_lower.startswith("with"):
             raise ValueError("Security Alert: Agent attempted a non-SELECT query.")

        try:
            # 2. Call the Secure RPC
            # We pass the raw query; the SQL function handles the json wrapping
            response = self.client.rpc('exec_sql', {'query': query}).execute()
            
            # 3. Handle Empty Results
            if not response.data:
                return []
                
            return response.data

        except Exception as e:
            # Propagate error so Agent knows it failed
            logger.error(f"SQL Execution Failed: {e}")
            raise Exception(f"Database returned error: {str(e)}")

    # =========================================================================
    # CANDIDATE OPERATIONS
    # =========================================================================

    def create_candidate(self, candidate_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create candidate with structured data only.
        Arrays stored as PostgreSQL native arrays (TEXT[]).

        Args:
            candidate_data: Encoded candidate data from assessment

        Returns:
            Created candidate record
        """
        try:
            # Build record with assessment-derived data only
            record = {
                "id": candidate_data.get("id"),

                # Scores (from assessment)
                "vetted_score": candidate_data.get("vetted_score"),
                "readiness_level": candidate_data.get("readiness_level"),
                "supervision_level": candidate_data.get("supervision_level"),
                "portfolio_quality": candidate_data.get("portfolio_quality"),

                # Professional info (from assessment)
                "estimated_hourly_rate": candidate_data.get("estimated_hourly_rate"),

                # PostgreSQL arrays
                "tech_stack": self._to_array(candidate_data.get("tech_stack")),
                "frameworks": self._to_array(candidate_data.get("frameworks")),
                "domains": self._to_array(candidate_data.get("domains")),
                "best_for_projects": self._to_array(candidate_data.get("best_for_projects")),
                "repo_urls": self._to_array(candidate_data.get("repo_urls")),

                # Metadata
                "project_count": candidate_data.get("project_count", 0),

                # --- FIX: ADD THIS LINE ---
                "primary_strengths": self._to_array(candidate_data.get("primary_strengths")), 
                # --------------------------
            }

            result = self.client.table("candidates").upsert(record).execute()
            logger.info(f"Created candidate: {record['id']}")
            return result.data[0]

        except Exception as e:
            logger.error(f"Failed to create candidate: {e}")
            raise

    def _to_array(self, items: Optional[List[str]]) -> Optional[List[str]]:
        """Convert to list for PostgreSQL array, return None if empty"""
        if not items:
            return None
        # Filter out empty/None items and return as list
        return [str(item) for item in items if item]

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Get candidate by candidate_id"""
        try:
            result = self.client.table("candidates").select(
                "*").eq("id", candidate_id).execute()
            return result.data[0] if result.data else None
        except Exception as e:
            logger.error(f"Failed to get candidate: {e}")
            return None

    def update_candidate(self, candidate_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Update candidate record"""
        try:
            # Ensure arrays are properly formatted
            for key in ["tech_stack", "frameworks", "domains", "best_for_projects", "repo_urls"]:
                if key in updates:
                    updates[key] = self._to_array(updates[key])

            result = self.client.table("candidates").update(
                updates).eq("id", candidate_id).execute()
            return result.data[0] if result.data else None
        except Exception as e:
            logger.error(f"Failed to update candidate: {e}")
            return None

    def delete_candidate(self, candidate_id: str) -> bool:
        """Delete candidate by candidate_id"""
        try:
            self.client.table("candidates").delete().eq(
                "id", candidate_id).execute()
            logger.info(f"Deleted candidate: {candidate_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete candidate: {e}")
            return False

    # =========================================================================
    # SEARCH OPERATIONS
    # =========================================================================

    def search_candidates(
        self,
        min_score: int = 0,
        max_score: int = 100,
        readiness_level: Optional[str] = None,
        tech_filter: Optional[List[str]] = None,
        domain_filter: Optional[List[str]] = None,
        limit: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Search candidates with filters.
        Uses PostgreSQL array operators for precise matching.

        Args:
            min_score: Minimum vetted score
            max_score: Maximum vetted score  
            readiness_level: Filter by readiness level
            tech_filter: List of techs to search (e.g., ["Python", "React"])
            domain_filter: List of domains to search (e.g., ["Machine Learning"])
            limit: Max results
        """
        try:
            query = self.client.table("candidates").select("*")

            # Score filters
            query = query.gte("vetted_score", min_score).lte(
                "vetted_score", max_score)

            # Enum filter
            if readiness_level:
                query = query.eq("readiness_level", readiness_level)

            # Array contains filter (precise - "Java" won't match "JavaScript")
            if tech_filter:
                query = query.contains("tech_stack", tech_filter)

            if domain_filter:
                query = query.contains("domains", domain_filter)

            query = query.order("vetted_score", desc=True).limit(limit)

            result = query.execute()
            return result.data

        except Exception as e:
            logger.error(f"Failed to search candidates: {e}")
            return []

    def get_all_candidates(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get all candidates ordered by score"""
        try:
            result = self.client.table("candidates").select(
                "*").order("vetted_score", desc=True).limit(limit).execute()
            return result.data
        except Exception as e:
            logger.error(f"Failed to get candidates: {e}")
            return []


# ============================================================================
# HELPER FUNCTION
# ============================================================================

def get_supabase_client() -> SupabaseClient:
    """Get Supabase client instance"""
    return SupabaseClient()
