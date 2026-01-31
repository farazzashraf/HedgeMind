"""
Hybrid Search - Stage 1
Combines SQL filtering with Vector semantic search using RRF
"""

import logging
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class HybridMatch:
    """Unified search result from SQL + Vector fusion"""
    candidate_id: str
    
    # RRF scoring
    rrf_score: float
    sql_rank: int
    vector_rank: int
    
    # Metadata from SQL
    vetted_score: float = 0
    tech_stack: List[str] = field(default_factory=list)
    frameworks: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    readiness_level: str = "Unknown"
    portfolio_quality: str = "Unknown"
    estimated_hourly_rate: Optional[float] = None
    project_count: int = 0
    
    # Vector highlights
    vector_highlights: Dict[str, str] = field(default_factory=dict)
    best_match_text: str = ""
    best_match_type: str = ""
    
    # Combined score (will be set by downstream stages)
    combined_score: float = 0.0


class HybridSearch:
    """
    SQL + Vector hybrid search with Reciprocal Rank Fusion
    
    RRF Formula: score(item) = Σ [1 / (k + rank_i)]
    Where k=60 (standard constant from research)
    """
    
    def __init__(self):
        try:
            from database import get_supabase_client
            from matching.vector_search import VectorSearch
            
            self.db = get_supabase_client()
            self.vector_search = VectorSearch()
            
            logger.info("✅ Hybrid Search initialized")
        except Exception as e:
            logger.error(f"Hybrid Search init failed: {e}")
            raise
    
    async def search(
        self,
        project_description: str,
        required_tech: List[str] = None,
        required_domains: List[str] = None,
        min_vetted_score: int = 50,
        top_k: int = 50,
        rrf_k: int = 60
    ) -> List[HybridMatch]:
        """
        Hybrid search with RRF fusion
        
        Args:
            project_description: Job description
            required_tech: Must-have technologies (SQL filter)
            required_domains: Must-have domains (SQL filter)
            min_vetted_score: Minimum quality threshold
            top_k: Number of results to return
            rrf_k: RRF constant (default 60 from research)
        
        Returns:
            List of HybridMatch ranked by RRF score
        """
        logger.info(f"🔍 Hybrid search: {top_k} candidates")
        
        # ============================================================
        # STEP 1: SQL Search (Hard filters)
        # ============================================================
        sql_results = self._sql_search(
            required_tech=required_tech,
            required_domains=required_domains,
            min_score=min_vetted_score,
            limit=100  # Get more for fusion
        )
        
        logger.info(f"   📊 SQL: {len(sql_results)} candidates")
        
        # ============================================================
        # STEP 2: Vector Search (Semantic similarity)
        # ============================================================
        vector_results = self.vector_search.search_similar_projects(
            project_description=project_description,
            candidate_ids=None,  # Search all
            top_k=100
        )
        
        logger.info(f"   🎯 Vector: {len(vector_results)} candidates")
        
        # ============================================================
        # STEP 3: Reciprocal Rank Fusion
        # ============================================================
        fused = self._reciprocal_rank_fusion(
            sql_results=sql_results,
            vector_results=vector_results,
            k=rrf_k
        )
        
        # Sort and return top K
        fused.sort(key=lambda x: x.rrf_score, reverse=True)
        top_matches = fused[:top_k]
        
        logger.info(f"✅ Hybrid Search: {len(top_matches)} final candidates")
        if top_matches:
            logger.info(f"   Top: {top_matches[0].candidate_id} (RRF: {top_matches[0].rrf_score:.4f})")
        
        return top_matches
    
    def _sql_search(
        self,
        required_tech: List[str],
        required_domains: List[str],
        min_score: int,
        limit: int
    ) -> List[Dict[str, Any]]:
        """SQL search with filters"""
        try:
            query = self.db.client.table('candidates').select('*')
            
            if min_score:
                query = query.gte('vetted_score', min_score)
            
            if required_tech:
                query = query.overlaps('tech_stack', required_tech)
            
            if required_domains:
                query = query.overlaps('domains', required_domains)
            
            query = query.order('vetted_score', desc=True).limit(limit)
            
            response = query.execute()
            return response.data if response.data else []
            
        except Exception as e:
            logger.error(f"SQL search failed: {e}")
            return []
    
    def _reciprocal_rank_fusion(
        self,
        sql_results: List[Dict],
        vector_results: List,  # List[VectorMatch]
        k: int = 60
    ) -> List[HybridMatch]:
        """
        RRF algorithm: score = Σ [1 / (k + rank)]
        """
        # Build rank dictionaries (1-indexed)
        sql_ranks = {r['id']: idx + 1 for idx, r in enumerate(sql_results)}
        
        # FIX: VectorMatch objects from vector_search
        vector_ranks = {v.candidate_id: idx + 1 for idx, v in enumerate(vector_results)}
        
        # All unique candidates
        all_candidate_ids = set(sql_ranks.keys()) | set(vector_ranks.keys())
        
        # Lookups
        sql_lookup = {r['id']: r for r in sql_results}
        vector_lookup = {v.candidate_id: v for v in vector_results}
        
        # Calculate RRF scores
        results = []
        for cand_id in all_candidate_ids:
            sql_rank = sql_ranks.get(cand_id, 1000)
            vec_rank = vector_ranks.get(cand_id, 1000)
            
            # RRF formula
            rrf_score = (1 / (k + sql_rank)) + (1 / (k + vec_rank))
            
            # Get metadata
            sql_data = sql_lookup.get(cand_id, {})
            vec_data = vector_lookup.get(cand_id)  # This is a VectorMatch object
            
            match = HybridMatch(
                candidate_id=cand_id,
                rrf_score=rrf_score,
                sql_rank=sql_rank,
                vector_rank=vec_rank,
                vetted_score=sql_data.get('vetted_score', 0),
                tech_stack=sql_data.get('tech_stack', []),
                frameworks=sql_data.get('frameworks', []),
                domains=sql_data.get('domains', []),
                readiness_level=sql_data.get('readiness_level', 'Unknown'),
                portfolio_quality=sql_data.get('portfolio_quality', 'Unknown'),
                estimated_hourly_rate=sql_data.get('estimated_hourly_rate'),
                project_count=sql_data.get('project_count', 0),
                
                # FIX: Use correct VectorMatch attributes
                vector_highlights=vec_data.highlights if vec_data else {},
                best_match_text=vec_data.best_match_text if vec_data else '',
                best_match_type=vec_data.best_match_type if vec_data else ''
            )
            results.append(match)
        
        return results