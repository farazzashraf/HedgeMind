import logging
from datetime import datetime
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, BackgroundTasks
from database.supabase_client import SupabaseClient
from services.email_service import email_service
from matching.requirement_extractor import RequirementExtractor
from matching.hybrid_search import HybridSearch
from matching.agentic_ranker import AgenticRanker
from matching.synthesis_agent import SynthesisAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])
matching_router = APIRouter(prefix="/api/matching", tags=["matching"])

# Agents/Extractors cache
_requirement_extractor = None
_hybrid_search = None
_agentic_ranker = None
_synthesis_agent = None

def get_requirement_extractor():
    global _requirement_extractor
    if not _requirement_extractor: _requirement_extractor = RequirementExtractor()
    return _requirement_extractor

def get_hybrid_search():
    global _hybrid_search
    if not _hybrid_search:
        try: _hybrid_search = HybridSearch()
        except Exception as e:
            logger.error(f"Hybrid search init failed: {e}")
            return None
    return _hybrid_search

def get_agentic_ranker():
    global _agentic_ranker
    if not _agentic_ranker: _agentic_ranker = AgenticRanker()
    return _agentic_ranker

def get_synthesis_agent():
    global _synthesis_agent
    if not _synthesis_agent: _synthesis_agent = SynthesisAgent()
    return _synthesis_agent

async def process_job_auto_match(job_id: str):
    logger.info(f"🤖 Auto-match for Job {job_id}")
    db = SupabaseClient()
    
    try:
        job_res = db.client.from_("jobs").select("title, description, required_skills, required_domains").eq("id", job_id).single().execute()
        if not job_res.data:
            logger.error(f"Job {job_id} not found")
            return
        
        job = job_res.data
        
        # Stage 0: Extract
        extractor = get_requirement_extractor()
        requirements = await extractor.extract(
            job_description=job["description"],
            job_title=job["title"],
            user_overrides={
                "required_tech": job.get("required_skills", []),
                "required_domains": job.get("required_domains", [])
            }
        )
        logger.info(f"   📋 Requirements: {requirements.required_tech}")
        
        # Stage 1: Hybrid Search
        hybrid = get_hybrid_search()
        if not hybrid: return
        
        hybrid_results = await hybrid.search(
            project_description=requirements.original_description,
            job_title=requirements.job_title,
            min_vetted_score=requirements.min_vetted_score,
            top_k=50
        )
        logger.info(f"   🔍 Hybrid: {len(hybrid_results)} candidates")
        if not hybrid_results: return
        
        # Stage 2: Agentic Ranker
        ranker = get_agentic_ranker()
        ranked = await ranker.rank(
            candidates=hybrid_results,
            project_description=requirements.original_description,
            required_skills=requirements.required_tech,
            top_k=15,
            max_searches=20
        )
        logger.info(f"   🤖 Ranked: {len(ranked)} candidates")
        top_5 = ranked[:5]
        
        # Stage 3: Synthesis
        synthesis = get_synthesis_agent()
        from matching.models import CandidateMatch
        
        candidates_for_synthesis = []
        hybrid_lookup = {h.candidate_id: h for h in hybrid_results}
        for r in top_5:
            orig = hybrid_lookup.get(r["candidate_id"])
            if not orig: continue
            
            match = CandidateMatch(
                candidate_id=r["candidate_id"],
                vetted_score=orig.vetted_score,
                tech_stack=orig.tech_stack,
                frameworks=orig.frameworks,
                domains=orig.domains,
                readiness_level=orig.readiness_level,
                portfolio_quality=orig.portfolio_quality,
                estimated_hourly_rate=orig.estimated_hourly_rate,
                project_count=orig.project_count,
                combined_score=r["score"],
                best_match_text=r["reasoning"],
                vector_highlights=orig.vector_highlights
            )
            candidates_for_synthesis.append(match)
        
        if candidates_for_synthesis:
            await synthesis.synthesize_batch(candidates_for_synthesis, requirements.original_description)
        
        # Persistence
        final_data = []
        for idx, match in enumerate(candidates_for_synthesis):
            reason = match.brief.selection_rationale if (match.brief and match.brief.selection_rationale) else top_5[idx]["reasoning"]
            final_data.append({
                "job_id": job_id,
                "candidate_id": match.candidate_id,
                "source": "ai_match",
                "ai_match_score": int(match.combined_score),
                "match_reasoning": reason[:500],
                "developer_status": "pending_approval",
                "ai_matched_at": datetime.utcnow().isoformat()
            })
        
        if final_data:
            insert_res = db.client.from_("job_candidates").insert(final_data).execute()
            inserted = insert_res.data or []
            
            email_service.send_admin_match_notification(
                job_title=job["title"],
                candidate_count=len(inserted),
                matches=[{
                    "match_id": r.get("id"),
                    "candidate_id": r.get("candidate_id"),
                    "match_score": r.get("ai_match_score")
                } for r in inserted]
            )
            logger.info(f"✅ Auto-match complete: {len(final_data)} matches")
        else:
            logger.info(f"No final matches for {job_id}")

    except Exception as e:
        logger.error(f"Auto-match failed: {e}", exc_info=True)


@router.post("/jobs/{job_id}/auto-match")
async def trigger_auto_match_endpoint(job_id: str, background_tasks: BackgroundTasks):
    """Trigger the AI Auto-Matching pipeline for a specific job."""
    background_tasks.add_task(process_job_auto_match, job_id)
    return {"status": "triggered", "message": "AI matching started in background"}


@router.post("/jobs/{job_id}/extract-requirements")
async def extract_job_requirements_endpoint(job_id: str, background_tasks: BackgroundTasks):
    """Extract requirements using new RequirementExtractor"""
    async def _extract_task(jid):
        db = SupabaseClient()
        extractor = get_requirement_extractor()
        try:
            job_data = db.client.from_("jobs").select("title, description").eq("id", jid).single().execute()
            if not job_data.data:
                return
            
            job = job_data.data
            requirements = await extractor.extract(
                job_description=job["description"],
                job_title=job["title"]
            )
            
            db.client.from_("jobs").update({
                "required_skills": requirements.required_tech,
                "required_domains": requirements.required_domains,
                "seniority_level": requirements.seniority_level,
                "ai_extraction_status": "completed",
                "extracted_at": "now()"
            }).eq("id", jid).execute()
            
            logger.info(f"✅ Requirements extracted for {jid}")
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            db.client.from_("jobs").update({"ai_extraction_status": "failed"}).eq("id", jid).execute()
    
    background_tasks.add_task(_extract_task, job_id)
    return {"status": "triggered"}

@matching_router.post("/jobs")
async def match_jobs_batch_endpoint(payload: Dict[str, Any], background_tasks: BackgroundTasks):
    """Frontend calls this to batch match multiple jobs."""
    jobs = payload.get("jobs", [])
    scheduled = []
    for job in jobs:
        jid = job.get("id") or job.get("job_id")
        if jid:
            background_tasks.add_task(process_job_auto_match, jid)
            scheduled.append(jid)
            
    return {"scheduled": scheduled, "status": "triggered"}
