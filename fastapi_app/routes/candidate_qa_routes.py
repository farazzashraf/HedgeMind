import logging
from typing import Dict, Any
from fastapi import APIRouter, HTTPException
from database.supabase_client import SupabaseClient
from agents.candidate_qa_agent import get_candidate_qa_agent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

@router.post("/candidate/{candidate_id}/ask")
async def candidate_qa_endpoint(candidate_id: str, payload: Dict[str, Any]):
    """Ask questions about a candidate using vector search + LLM."""
    question = payload.get("question")
    conversation_history = payload.get("conversation_history")  # NEW
    job_id = payload.get("job_id")
    preloaded = payload.get("preloaded_context")
    
    if not question:
        raise HTTPException(status_code=400, detail="Missing 'question' in payload")

    agent = get_candidate_qa_agent()
    try:
        result = agent.answer_question(
            candidate_id,
            question,
            conversation_history=conversation_history,  # NEW
            job_id=job_id,
            preloaded_context=preloaded
        )
        return result
    except ValueError as e:
        # Candidate not found or validation error
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Candidate QA failed for {candidate_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post("/candidate/{candidate_id}/preload")
async def candidate_preload_endpoint(candidate_id: str):
    """Validate candidate and initialize agent components."""
    agent = get_candidate_qa_agent()
    try:
        # Initialize all clients (embedder, qdrant, llm)
        agent._init_clients()
        
        # Validate candidate exists
        if not agent._validate_candidate(candidate_id):
            raise HTTPException(status_code=404, detail="Candidate not found")
            
        # Fetch candidate metadata for frontend caching
        try:
            cand_ctx = agent._get_candidate_context(candidate_id)
        except Exception as e:
            logger.debug(f"Failed to fetch candidate context during preload: {e}")
            cand_ctx = {}

        # Resolve recent job match and client info (best-effort)
        job_ctx = {}
        try:
            db = SupabaseClient()
            mc = db.client.from_("job_candidates").select("job_id, match_reasoning, ai_match_score, ai_matched_at").eq("candidate_id", candidate_id).order("ai_matched_at", desc=True).limit(1).maybe_single().execute()
            if getattr(mc, 'data', None):
                resolved_job_id = mc.data.get('job_id')
                match_data = {
                    'match_reasoning': mc.data.get('match_reasoning'),
                    'ai_match_score': mc.data.get('ai_match_score')
                }

                job_res = db.client.from_("jobs").select("id, title, description, required_skills, client_id").eq("id", resolved_job_id).maybe_single().execute()
                job = job_res.data if getattr(job_res, 'data', None) else None

                client_info = None
                if job and job.get('client_id'):
                    pc = db.client.from_("profiles_clients").select("id, company_name, first_name, last_name, email").eq("id", job.get('client_id')).maybe_single().execute()
                    client_info = pc.data if getattr(pc, 'data', None) else None

                job_ctx = {
                    'id': job.get('id') if job else resolved_job_id,
                    'title': job.get('title') if job else None,
                    'description': (job.get('description') or '')[:1000] if job else None,
                    'required_skills': job.get('required_skills') or [] if job else [],
                    'match_reasoning': (match_data.get('match_reasoning') if match_data else None),
                    'match_score': (match_data.get('ai_match_score') if match_data else None),
                    'client': client_info
                }
        except Exception as e:
            logger.debug(f"Preload job resolution failed for {candidate_id}: {e}")

        return {
            "status": "ready",
            "candidate_id": candidate_id,
            "candidate": cand_ctx,
            "job": job_ctx
        }
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Preload failed for {candidate_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
