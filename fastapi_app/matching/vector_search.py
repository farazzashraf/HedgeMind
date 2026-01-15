"""
Vector Search - Stage 2 of Matching Pipeline
Semantic similarity search across Qdrant collections to find candidates
who have built similar projects (not just have matching tech stack)
"""

import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from matching.models import CandidateMatch

logger = logging.getLogger(__name__)


@dataclass
class VectorMatch:
    """Represents a candidate with vector similarity scores"""
    candidate_id: str
    
    # Individual collection scores
    blueprint_score: float = 0.0
    evidence_score: float = 0.0
    report_score: float = 0.0
    repo_score: float = 0.0
    
    # Aggregated vector score (weighted)
    vector_score: float = 0.0
    
    # Highlights from each collection
    highlights: Dict[str, str] = field(default_factory=dict)
    
    # Best matching project details (legacy/convenience)
    best_project_id: Optional[str] = None
    best_match_type: Optional[str] = None
    best_match_text: Optional[str] = None
    
    # Metadata from SQL filter (if available)
    sql_score: float = 0.0
    vetted_score: int = 0
    tech_stack: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)


class VectorSearch:
    """
    Multi-collection semantic search using Qdrant
    
    Searches across:
    - project_blueprints (40% weight) - Architecture similarity
    - project_evidence (30% weight) - Code patterns similarity  
    - project_reports (20% weight) - Assessment similarity
    - repo_documents (10% weight) - Implementation details
    
    Usage:
        vector_search = VectorSearch()
        matches = vector_search.search_similar_projects(
            project_description="Build a REST API with FastAPI",
            candidate_ids=["cand_1", "cand_2", "cand_3"]
        )
    """
    
    # Collection weights (must sum to 1.0)
    WEIGHTS = {
        'blueprints': 0.40,
        'evidence': 0.30,
        'reports': 0.20,
        'repo_documents': 0.10
    }
    
    def __init__(self):
        """Initialize Vector Search with Qdrant client and embedder"""
        try:
            # Import existing infrastructure
            from database.qdrant_client import QdrantVectorDB
            from api.tools.embedder import get_embedder
            
            self.qdrant = QdrantVectorDB()
            
            # Smart embedder detection
            from api.config import get_embedder_type
            e_type = get_embedder_type()
            
            if e_type == 'openai' and not get_embedder_type(): 
                # Check for explicit override or fallback
                # If we don't have OPENAI_API_KEY, try Google
                import os
                if not os.getenv("OPENAI_API_KEY") and os.getenv("GOOGLE_API_KEY"):
                    e_type = 'google'
            
            self.embedder = get_embedder(embedder_type=e_type)
            
            logger.info("Vector Search initialized with Qdrant and embedder")
            
        except Exception as e:
            logger.error(f"Failed to initialize Vector Search: {e}")
            raise
    
    def search_similar_projects(
        self,
        project_description: str,
        candidate_ids: Optional[List[str]] = None,
        top_k: int = 15,
        min_similarity: float = 0.5
    ) -> List[VectorMatch]:
        """
        Search for candidates with similar past projects
        
        Args:
            project_description: Client's project description
            candidate_ids: Filter to only these candidates (from SQL filter)
            top_k: Number of top matches to return
            min_similarity: Minimum similarity threshold (0.0-1.0)
        
        Returns:
            List of VectorMatch objects ranked by similarity
        
        Example:
            >>> vector_search = VectorSearch()
            >>> matches = vector_search.search_similar_projects(
            ...     "Build a machine learning model for customer churn",
            ...     candidate_ids=["cand_1", "cand_2"],
            ...     top_k=10
            ... )
            >>> print(f"Found {len(matches)} matches")
            >>> print(f"Top match: {matches[0].candidate_id} (score: {matches[0].vector_score:.2f})")
        """
        logger.info(f"Searching for similar projects to: '{project_description}...'")
        
        # Embed the project description
        try:
            output = self.embedder(project_description)
            
            # Handle AdalFlow EmbedderOutput
            if hasattr(output, 'data') and output.data:
                # Extract first embedding from response
                query_embedding = output.data[0].embedding
            elif hasattr(output, 'embedding'): 
                 # Some clients might return object with embedding attr
                 query_embedding = output.embedding
            elif isinstance(output, list):
                 # Raw list
                 query_embedding = output
            else:
                 logger.error(f"Unknown embedder output format: {type(output)}")
                 return []
                 
            logger.debug(f"Generated embedding with dimension: {len(query_embedding)}")
        except Exception as e:
            logger.error(f"Failed to embed project description: {e}")
            return []
        
        # Search each collection
        blueprint_results = self._search_blueprints(query_embedding, candidate_ids, top_k * 3)
        evidence_results = self._search_evidence(query_embedding, candidate_ids, top_k * 3)
        report_results = self._search_reports(query_embedding, candidate_ids, top_k * 3)
        repo_results = self._search_repo_documents(query_embedding, candidate_ids, top_k * 3)
        
        logger.info(f"Search results: {len(blueprint_results)} blueprints, {len(evidence_results)} evidence, "
                   f"{len(report_results)} reports, {len(repo_results)} repo docs")
        
        # Aggregate scores per candidate
        candidate_scores = self._aggregate_scores(
            blueprint_results,
            evidence_results,
            report_results,
            repo_results
        )
        
        # Filter by minimum similarity
        filtered = [
            match for match in candidate_scores.values()
            if match.vector_score >= min_similarity
        ]
        
        # Sort by vector score
        filtered.sort(key=lambda x: x.vector_score, reverse=True)
        
        # Return top K
        top_matches = filtered[:top_k]
        
        logger.info(f"Vector Search found {len(top_matches)} candidates above {min_similarity} threshold")
        
        if top_matches:
            logger.info(f"Top match: {top_matches[0].candidate_id} (score: {top_matches[0].vector_score:.2f})")
        
        return top_matches
    
    def _search_blueprints(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search project blueprints collection"""
        try:
            results = self.qdrant.search_similar_blueprints(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.3  # Low threshold, will filter later
            )
            
            # Filter by candidate_ids if provided
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching blueprints: {e}")
            return []
    
    def _search_evidence(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search project evidence collection"""
        try:
            results = self.qdrant.search_similar_evidence(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.3
            )
            
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching evidence: {e}")
            return []
    
    def _search_reports(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search project reports collection"""
        try:
            results = self.qdrant.search_similar_reports(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.3
            )
            
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching reports: {e}")
            return []
    
    def _search_repo_documents(
        self,
        query_embedding: List[float],
        candidate_ids: Optional[List[str]],
        limit: int
    ) -> List[Dict[str, Any]]:
        """Search repository documents collection"""
        try:
            results = self.qdrant.search_repo_documents(
                query_embedding=query_embedding,
                limit=limit,
                score_threshold=0.3
            )
            
            if candidate_ids:
                results = [r for r in results if r.get('candidate_id') in candidate_ids]
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching repo documents: {e}")
            return []
    
    def _aggregate_scores(
        self,
        blueprint_results: List[Dict],
        evidence_results: List[Dict],
        report_results: List[Dict],
        repo_results: List[Dict]
    ) -> Dict[str, VectorMatch]:
        """
        Aggregate scores from all collections with weights
        
        Formula:
        vector_score = (blueprint * 0.4) + (evidence * 0.3) + (report * 0.2) + (repo * 0.1)
        """
        candidate_matches: Dict[str, VectorMatch] = {}
        
        # Process blueprints (40% weight)
        for result in blueprint_results:
            cand_id = result['candidate_id']
            score = result['score']
            text = result.get('text', '')[:300]
            
            if cand_id not in candidate_matches:
                candidate_matches[cand_id] = VectorMatch(candidate_id=cand_id)
            
            if score > candidate_matches[cand_id].blueprint_score:
                candidate_matches[cand_id].blueprint_score = score
                candidate_matches[cand_id].best_project_id = result.get('project_id')
                candidate_matches[cand_id].best_match_type = 'blueprint'
                candidate_matches[cand_id].best_match_text = text
                candidate_matches[cand_id].highlights['blueprints'] = text
        
        # Process evidence (30% weight)
        for result in evidence_results:
            cand_id = result['candidate_id']
            score = result['score']
            text = result.get('text', '')[:300]
            
            if cand_id not in candidate_matches:
                candidate_matches[cand_id] = VectorMatch(candidate_id=cand_id)
            
            if score > candidate_matches[cand_id].evidence_score:
                candidate_matches[cand_id].evidence_score = score
                candidate_matches[cand_id].highlights['evidence'] = text
        
        # Process reports (20% weight)
        for result in report_results:
            cand_id = result['candidate_id']
            score = result['score']
            text = result.get('text', '')[:300]
            
            if cand_id not in candidate_matches:
                candidate_matches[cand_id] = VectorMatch(candidate_id=cand_id)
            
            if score > candidate_matches[cand_id].report_score:
                candidate_matches[cand_id].report_score = score
                candidate_matches[cand_id].highlights['reports'] = text
        
        # Process repo documents (10% weight)
        for result in repo_results:
            cand_id = result['candidate_id']
            score = result['score']
            text = result.get('text', '')[:300]
            
            if cand_id not in candidate_matches:
                candidate_matches[cand_id] = VectorMatch(candidate_id=cand_id)
            
            if score > candidate_matches[cand_id].repo_score:
                candidate_matches[cand_id].repo_score = score
                candidate_matches[cand_id].highlights['repo_documents'] = text
        
        # Calculate weighted vector score for each candidate
        for match in candidate_matches.values():
            match.vector_score = (
                match.blueprint_score * self.WEIGHTS['blueprints'] +
                match.evidence_score * self.WEIGHTS['evidence'] +
                match.report_score * self.WEIGHTS['reports'] +
                match.repo_score * self.WEIGHTS['repo_documents']
            )
            
            # Normalize to 0-100 scale
            match.vector_score = round(match.vector_score * 100, 2)
        
        return candidate_matches
    
    def combine_with_sql_results(
        self,
        vector_matches: List[VectorMatch],
        sql_matches: List[CandidateMatch]
    ) -> List[VectorMatch]:
        """
        Combine vector search results with SQL filter metadata
        
        Args:
            vector_matches: Results from vector search
            sql_matches: Results from SQL filter
        
        Returns:
            Enhanced VectorMatch objects with SQL metadata
        """
        # Create lookup dict for SQL results
        sql_lookup = {match.candidate_id: match for match in sql_matches}
        
        # Enhance vector matches with SQL data
        enhanced = []
        for vmatch in vector_matches:
            if vmatch.candidate_id in sql_lookup:
                sql_match = sql_lookup[vmatch.candidate_id]
                
                # Add SQL metadata
                vmatch.sql_score = sql_match.sql_score
                vmatch.vetted_score = sql_match.vetted_score
                vmatch.tech_stack = sql_match.tech_stack
                vmatch.domains = sql_match.domains
                
                # Add highlighting data back to SQL match if needed
                sql_match.vector_highlights = vmatch.highlights
                sql_match.best_match_text = vmatch.best_match_text
                sql_match.best_match_type = vmatch.best_match_type
                
                enhanced.append(vmatch)
        
        return enhanced


# Convenience function
def search_similar_projects(
    project_description: str,
    candidate_ids: Optional[List[str]] = None,
    top_k: int = 15
) -> List[VectorMatch]:
    """
    Quick vector search function
    
    Usage:
        from matching.vector_search import search_similar_projects
        matches = search_similar_projects("Build a REST API with FastAPI")
    """
    vs = VectorSearch()
    return vs.search_similar_projects(project_description, candidate_ids, top_k)


if __name__ == "__main__":
    # Test vector search
    import sys
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("\n" + "="*80)
    print("VECTOR SEARCH TEST")
    print("="*80)
    
    vs = VectorSearch()
    
    # Test queries
    test_queries = [
        "Build a machine learning model for customer churn prediction",
        "Create a REST API with FastAPI and PostgreSQL",
        "Frontend dashboard with React and charts"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {query}")
        print(f"{'='*80}")
        
        matches = vs.search_similar_projects(
            project_description=query,
            candidate_ids=None,  # Search all candidates
            top_k=5
        )
        
        print(f"\nFound {len(matches)} matches")
        
        if matches:
            print("\nTop 3 Matches:")
            for j, match in enumerate(matches[:3], 1):
                print(f"\n{j}. {match.candidate_id}")
                print(f"   Vector Score:    {match.vector_score:.1f}/100")
                print(f"   Blueprint Score: {match.blueprint_score:.3f}")
                print(f"   Evidence Score:  {match.evidence_score:.3f}")
                print(f"   Report Score:    {match.report_score:.3f}")
                print(f"   Best Match Type: {match.best_match_type or 'N/A'}")
    
    print("\n" + "="*80)
    print("✅ VECTOR SEARCH TEST COMPLETE")
    print("="*80 + "\n")
