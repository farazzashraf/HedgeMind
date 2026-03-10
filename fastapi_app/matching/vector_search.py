"""
Vector Search - Stage 1B of Matching Pipeline
Semantic similarity search across Qdrant unified collection
"""

import logging
import asyncio
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from openai import AsyncOpenAI
import os

logger = logging.getLogger(__name__)


@dataclass
class VectorMatch:
    """Represents a candidate with vector similarity scores"""
    candidate_id: str
    
    # Individual content type scores
    blueprint_score: float = 0.0
    evidence_score: float = 0.0
    report_score: float = 0.0
    biography_score: float = 0.0
    skills_score: float = 0.0
    repo_score: float = 0.0
    
    # Aggregated vector score (weighted)
    vector_score: float = 0.0
    
    # Highlights from each content type
    highlights: Dict[str, str] = field(default_factory=dict)
    
    # Best matching snippet
    best_match_type: Optional[str] = None
    best_match_text: Optional[str] = None


class VectorSearch:
    """
    Unified semantic search using 2 Qdrant collections:
    1. Unified Collection (biography, evidence, blueprints, reports, skills)
    2. Repo Documents Collection (code files)
    
    Weights:
    - Blueprints: 30% - Architecture similarity
    - Evidence: 30% - Code patterns similarity  
    - Skills: 15% - Tech profile
    - Reports: 15% - Assessment summary
    - Biography: 10% - Professional narrative
    """
    
    WEIGHTS = {
        'blueprints': 0.30,
        'evidence': 0.30,
        'skills': 0.15,
        'reports': 0.15,
        'biography': 0.10,
    }
    
    def __init__(self):
        """Initialize with Qdrant client and embedder"""
        try:
            from database.qdrant_client import QdrantVectorDB
            from api.tools.embedder import get_embedder
            from api.config import get_embedder_type
            
            self.qdrant = QdrantVectorDB()
            
            # Smart embedder detection with fallback
            e_type = get_embedder_type()
            if e_type == 'openai':
                if os.getenv("OPENAI_API_KEY"):
                    pass 
                # elif os.getenv("GOOGLE_API_KEY"):
                #     logger.warning("⚠️ OPENAI_API_KEY not found. Falling back to 'google' embeddings.")
                #     e_type = 'google'
                else:
                    logger.warning("⚠️ No Cloud API Keys found. Falling back to local 'ollama' embeddings.")
                    e_type = 'ollama'
            
            self.embedder = get_embedder(embedder_type=e_type)
            logger.info("✅ Vector Search initialized")
            
        except Exception as e:
            logger.error(f"Vector Search init failed: {e}")
            raise
    
    def search_similar_projects(
        self,
        project_description: str,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 15,
        min_similarity: float = 0.05
    ) -> List[VectorMatch]:
        """
        Search for candidates with similar past projects
        
        Args:
            project_description: Client's project description
            candidate_ids: Filter to only these candidates (from SQL)
            top_k: Number of results
            min_similarity: Minimum similarity threshold
        
        Returns:
            List of VectorMatch ranked by similarity
        """
        logger.info(f"🔍 Vector search: '{project_description[:80]}...'")
        
        # Embed query
        try:
            output = self.embedder(project_description)
            
            if hasattr(output, 'data') and output.data:
                query_embedding = output.data[0].embedding
            elif hasattr(output, 'embedding'): 
                query_embedding = output.embedding
            elif isinstance(output, list):
                query_embedding = output
            else:
                logger.error(f"Unknown embedder output: {type(output)}")
                return []
                 
            logger.debug(f"   Embedding dim: {len(query_embedding)}")
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            return []
        
        # ============================================================
        # SINGLE UNIFIED SEARCH (all content types)
        # ============================================================
        search_limit = top_k * 3
        
        try:
            unified_results = self.qdrant.search_unified(
                query_embedding=query_embedding,
                limit=search_limit,
                score_threshold=min_similarity,
                content_types=["blueprint", "evidence", "report", "biography", "skills"]
            )
            
            # Filter by candidate_ids if provided
            if candidate_ids:
                unified_results = [
                    r for r in unified_results 
                    if r.get('candidate_id') in candidate_ids
                ]
            
            logger.info(f"   Unified: {len(unified_results)} results")
            
        except Exception as e:
            logger.error(f"Unified search failed: {e}")
            return []
        
        # ============================================================
        # AGGREGATE SCORES PER CANDIDATE
        # ============================================================
        candidate_scores = self._aggregate_unified_results(unified_results)
        
        # Filter by minimum similarity
        filtered = [
            match for match in candidate_scores.values()
            if match.vector_score >= min_similarity
        ]
        
        # Sort and return top K
        filtered.sort(key=lambda x: x.vector_score, reverse=True)
        top_matches = filtered[:top_k]
        
        logger.info(f"✅ Found {len(top_matches)} candidates above threshold")
        if top_matches:
            logger.info(f"   Top: {top_matches[0].candidate_id} (score: {top_matches[0].vector_score:.2f})")
        
        return top_matches
    
    def _aggregate_unified_results(
        self,
        results: List[Dict[str, Any]]
    ) -> Dict[str, VectorMatch]:
        """
        Aggregate results from unified collection by content_type
        
        Each result has:
        - candidate_id
        - content_type: "blueprint" | "evidence" | "report" | "biography" | "skills"
        - score: float (similarity)
        - text: str (snippet)
        """
        candidate_matches: Dict[str, VectorMatch] = {}
        
        def get_match(c_id):
            if c_id not in candidate_matches:
                candidate_matches[c_id] = VectorMatch(candidate_id=c_id)
            return candidate_matches[c_id]
        
        # Process each result
        for result in results:
            cand_id = result.get('candidate_id')
            if not cand_id:
                continue
            
            content_type = result.get('content_type', '')
            score = result.get('score', 0.0)
            text = result.get('text', '')[:300]
            
            match = get_match(cand_id)
            
            # Map content_type to score field
            if content_type == 'blueprint':
                if score > match.blueprint_score:
                    match.blueprint_score = score
                    match.highlights['blueprints'] = text
                    if not match.best_match_type:
                        match.best_match_type = 'blueprint'
                        match.best_match_text = text
            
            elif content_type == 'evidence':
                if score > match.evidence_score:
                    match.evidence_score = score
                    match.highlights['evidence'] = text
            
            elif content_type == 'report':
                if score > match.report_score:
                    match.report_score = score
                    match.highlights['reports'] = text
            
            elif content_type == 'biography':
                if score > match.biography_score:
                    match.biography_score = score
                    match.highlights['biography'] = text
            
            elif content_type == 'skills':
                if score > match.skills_score:
                    match.skills_score = score
                    match.highlights['skills'] = text
        
        # Calculate weighted vector score for each candidate
        for match in candidate_matches.values():
            match.vector_score = (
                match.blueprint_score * self.WEIGHTS['blueprints'] +
                match.evidence_score * self.WEIGHTS['evidence'] +
                match.skills_score * self.WEIGHTS['skills'] +
                match.report_score * self.WEIGHTS['reports'] +
                match.biography_score * self.WEIGHTS['biography']
            )
            
            # Normalize to 0-100 scale
            match.vector_score = round(match.vector_score * 100, 2)
        
        return candidate_matches
    
    # ================================================================
    # HELPER METHODS FOR AGENTIC RANKER (backward compatible)
    # ================================================================
    
    def _search_blueprints(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search blueprints in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["blueprint"], 
            limit
        )
    
    def _search_evidence(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search evidence in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["evidence"], 
            limit
        )
    
    def _search_reports(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search reports in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["report"], 
            limit
        )
    
    def _search_biography(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search biography in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["biography"], 
            limit
        )
    
    def _search_skills(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search skills in unified collection"""
        return self._search_unified_by_type(
            query_embedding, 
            candidate_ids, 
            ["skills"], 
            limit
        )
    
    def _search_unified_by_type(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        content_types: List[str],
        limit: int
    ) -> List[Dict[str, Any]]:
        """
        Generic search in unified collection by content_type
        Used by agentic_ranker.py for tool calling
        """
        try:
            results = self.qdrant.search_unified(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.05,
                content_types=content_types
            )
            
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Unified search failed for {content_types}: {e}")
            return []


# Convenience function
async def search(
    project_description: str,
    candidate_ids: Optional[List[str]] = None,
    top_k: int = 15,
    mode: str = 'fast',
    **kwargs
) -> List[VectorMatch]:
    """
    Async search wrapper
    
    Mode:
    - 'fast' (default): Basic semantic search
    """
    vs = VectorSearch()
    return await asyncio.to_thread(
        vs.search_similar_projects, 
        project_description, 
        candidate_ids, 
        top_k
    )