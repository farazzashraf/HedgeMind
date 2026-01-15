"""
API endpoints for Client Project Matching
"""

import logging
import asyncio
from typing import List, Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from matching.custom_sql_agent import CustomSQLAgent
from matching.models import CandidateMatch
from matching.vector_search import VectorSearch
from matching.synthesis_agent import SynthesisAgent
from matching.reasoning_agent import ReasoningAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

# Initialize agents efficiently (singleton pattern)
_sql_agent = None
_vector_search = None
_synthesis_agent = None
_reasoning_agent = None

# Dependency Injection
def get_sql_agent():
    global _sql_agent
    if not _sql_agent:
        _sql_agent = CustomSQLAgent()
    return _sql_agent

def get_vector_search():
    global _vector_search
    if not _vector_search:
        try:
            _vector_search = VectorSearch()
        except Exception:
            logger.warning("Vector search unavailable")
            return None
    return _vector_search

def get_synthesis_agent():
    global _synthesis_agent
    if not _synthesis_agent:
        _synthesis_agent = SynthesisAgent()
    return _synthesis_agent

def get_reasoning_agent():
    global _reasoning_agent
    if not _reasoning_agent:
        _reasoning_agent = ReasoningAgent()
    return _reasoning_agent

# --- Request Models ---

class ProjectParseRequest(BaseModel):
    description: str
    title: Optional[str] = None

class ProjectMatchRequest(BaseModel):
    description: str
    title: Optional[str] = None
    min_score: int = 60

# --- Endpoints ---

@router.post("/match")
async def match_candidates(request: ProjectMatchRequest):
    """Full pipeline: SQL Agent -> Vector Search -> Synthesis -> Reasoning"""
    steps = []
    
    # 1. Pipeline Start
    steps.append({"step": "init", "status": "running", "message": "Starting autonomous matching pipeline..."})
    
    agent = get_sql_agent()
    
    # Stage 1: SQL Filter
    steps.append({"step": "sql", "status": "running", "message": "Agent exploring database & requirements..."})
    agent_result = agent.find_best_candidates(request.description)
    sql_candidates = agent_result.candidates
    extracted_criteria = agent_result.extracted_criteria
    
    if hasattr(agent_result, 'query_logs'):
        for log in agent_result.query_logs:
            steps.append({"step": "sql", "status": "info", "message": log})
    
    steps.append({"step": "sql", "status": "complete", "message": f"Agent selected {len(sql_candidates)} candidates"})
    
    requirements = {
        "tech_stack": extracted_criteria.get("tech_stack", []),
        "domains": extracted_criteria.get("domains", []),
        "complexity": extracted_criteria.get("seniority", "Unknown"),
    }

    if not sql_candidates:
        return {"requirements": requirements, "matches": [], "pipeline_logs": steps}
        
    # Stage 2: Vector Search
    steps.append({"step": "vector", "status": "running", "message": "Analyzing semantic compatibility..."})
    vector = get_vector_search()
    
    if vector:
        try:
            candidate_ids = [c.candidate_id for c in sql_candidates]
            v_query = agent_result.vector_query or request.description
            
            vector_matches = vector.search_similar_projects(
                project_description=v_query,
                candidate_ids=candidate_ids,
                top_k=10
            )
            candidates = vector.combine_with_sql_results(vector_matches, sql_candidates)
            steps.append({"step": "vector", "status": "complete", "message": f"Ranked {len(candidates)} candidates by similarity"})
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            candidates = sql_candidates[:10]
            steps.append({"step": "vector", "status": "error", "message": "Vector search failed, using SQL pool"})
    else:
        candidates = sql_candidates[:10]
        steps.append({"step": "vector", "status": "skipped", "message": "Vector search unavailable"})

    # Stage 3: Synthesis (The "Why" & "What")
    steps.append({"step": "synthesis", "status": "running", "message": "Generating compatibility briefs..."})
    synthesis = get_synthesis_agent()
    candidates = await synthesis.synthesize_batch(candidates, request.description)
    steps.append({"step": "synthesis", "status": "complete", "message": "Generated detailed fit-and-gap analysis"})

    # Stage 4: Reasoning (The "Debate")
    steps.append({"step": "reasoning", "status": "running", "message": "Peforming deep technical reasoning..."})
    reasoning = get_reasoning_agent()
    
    final_matches = []
    
    # Stage 4 parallelization
    reasoning_tasks = [reasoning.evaluate_candidate(c, request.description) for c in candidates]
    evaluated_candidates = await asyncio.gather(*reasoning_tasks)
    
    for evaluated in evaluated_candidates:
        match_data = {
            "candidate_id": evaluated.candidate_id,
            "match_score": int(evaluated.combined_score),
            "vetted_score": evaluated.vetted_score,
            "tech_stack": evaluated.tech_stack,
            "domains": evaluated.domains,
            "brief": evaluated.brief.model_dump() if evaluated.brief else None,
            "selection_rationale": evaluated.brief.selection_rationale if evaluated.brief else evaluated.best_match_text
        }
        final_matches.append(match_data)
            
    steps.append({"step": "reasoning", "status": "complete", "message": "Comparison and ranking finalized"})

    return {
        "requirements": requirements,
        "matches": final_matches,
        "pipeline_logs": steps
    }
