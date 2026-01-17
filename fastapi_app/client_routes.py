import logging
import asyncio
from typing import List, Optional
from fastapi import APIRouter
from pydantic import BaseModel

from matching.custom_sql_agent import CustomSQLAgent
from matching.models import CandidateMatch
from matching.vector_search import VectorSearch
from matching.synthesis_agent import SynthesisAgent
from matching.reasoning_agent import ReasoningAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

# Initialize agents
_sql_agent = None
_vector_search = None
_synthesis_agent = None
_reasoning_agent = None

def get_sql_agent():
    global _sql_agent
    if not _sql_agent: _sql_agent = CustomSQLAgent()
    return _sql_agent

def get_vector_search():
    global _vector_search
    if not _vector_search:
        try: _vector_search = VectorSearch()
        except Exception: return None
    return _vector_search

def get_synthesis_agent():
    global _synthesis_agent
    if not _synthesis_agent: _synthesis_agent = SynthesisAgent()
    return _synthesis_agent

def get_reasoning_agent():
    global _reasoning_agent
    if not _reasoning_agent: _reasoning_agent = ReasoningAgent()
    return _reasoning_agent

class ProjectMatchRequest(BaseModel):
    description: str
    title: Optional[str] = None
    min_score: int = 60

@router.post("/match")
async def match_candidates(request: ProjectMatchRequest):
    steps = []
    steps.append({"step": "init", "status": "running", "message": "Starting pipeline..."})
    
    # --- STAGE 1: SQL ---
    agent = get_sql_agent()
    steps.append({"step": "sql", "status": "running", "message": "SQL Agent exploring database..."})
    
    agent_result = agent.find_best_candidates(request.description)
    sql_candidates = agent_result.candidates
    extracted_criteria = agent_result.extracted_criteria
    
    steps.append({"step": "sql", "status": "complete", "message": f"Found {len(sql_candidates)} candidates via SQL"})

    requirements = {
        "tech_stack": extracted_criteria.get("tech_stack", []),
        "domains": extracted_criteria.get("domains", []),
        "complexity": extracted_criteria.get("seniority", "Unknown"),
    }

    if not sql_candidates:
        return {"requirements": requirements, "matches": [], "pipeline_logs": steps}

    # --- STAGE 2: VECTOR ---
    steps.append({"step": "vector", "status": "running", "message": "Vector Agent analyzing semantics..."})
    vector = get_vector_search()
    pipeline_candidates = []

    if vector:
        try:
            candidate_ids = [c.candidate_id for c in sql_candidates]
            v_query = agent_result.vector_query or request.description
            
            vector_matches = vector.search_similar_projects(
                project_description=v_query,
                candidate_ids=candidate_ids,
                top_k=7  # Reduced from 10 to 7 to save tokens
            )
            
            # Hydrate matches
            sql_lookup = {c.candidate_id: c for c in sql_candidates}
            for vm in vector_matches:
                if vm.candidate_id in sql_lookup:
                    orig = sql_lookup[vm.candidate_id]
                    orig.vector_score = vm.vector_score
                    orig.combined_score = vm.vector_score
                    orig.best_match_text = vm.best_match_text
                    orig.vector_highlights = vm.highlights
                    pipeline_candidates.append(orig)
            
            steps.append({"step": "vector", "status": "complete", "message": f"Ranked {len(pipeline_candidates)} candidates"})
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            pipeline_candidates = sql_candidates[:7]
            steps.append({"step": "vector", "status": "error", "message": "Vector search failed, using SQL pool"})
    else:
        pipeline_candidates = sql_candidates[:7]

    # --- STAGE 3: SYNTHESIS ---
    steps.append({"step": "synthesis", "status": "running", "message": "Synthesis Agent generating briefs..."})
    synthesis = get_synthesis_agent()
    
    # Throttled Synthesis (Batch of 3)
    if pipeline_candidates:
        # We process in chunks to avoid Rate Limits
        chunk_size = 3
        for i in range(0, len(pipeline_candidates), chunk_size):
            chunk = pipeline_candidates[i:i + chunk_size]
            await synthesis.synthesize_batch(chunk, request.description)
            
    steps.append({"step": "synthesis", "status": "complete", "message": "Briefs generated"})

    # --- STAGE 4: REASONING ---
    steps.append({"step": "reasoning", "status": "running", "message": "Reasoning Agent (Board) debating..."})
    reasoning = get_reasoning_agent()
    
    # THROTTLING: Use Semaphore to limit concurrent debates
    semaphore = asyncio.Semaphore(2)  # Run max 2 debates at once (safe for free tier)

    async def throttled_evaluate(cand):
        async with semaphore:
            return await reasoning.evaluate_candidate(cand, request.description)

    if pipeline_candidates:
        reasoning_tasks = [throttled_evaluate(c) for c in pipeline_candidates]
        evaluated_candidates = await asyncio.gather(*reasoning_tasks)
        
        # Sort
        evaluated_candidates.sort(key=lambda x: x.combined_score, reverse=True)
        
        final_matches = []
        for evaluated in evaluated_candidates:
            if not evaluated: continue
            match_data = {
                "candidate_id": evaluated.candidate_id,
                "match_score": int(evaluated.combined_score),
                "vetted_score": evaluated.vetted_score,
                "hourly_rate": evaluated.estimated_hourly_rate,
                "tech_stack": evaluated.tech_stack,
                "domains": evaluated.domains,
                "brief": evaluated.brief.model_dump() if evaluated.brief else None,
                "reasoning_debate": evaluated.reasoning_debate,
                "selection_rationale": evaluated.brief.selection_rationale if (evaluated.brief and evaluated.brief.selection_rationale) else (evaluated.best_match_text or "No rationale")
            }
            final_matches.append(match_data)
    else:
        final_matches = []

    steps.append({"step": "reasoning", "status": "complete", "message": "Pipeline finished"})

    return {
        "requirements": requirements,
        "matches": final_matches,
        "pipeline_logs": steps
    }