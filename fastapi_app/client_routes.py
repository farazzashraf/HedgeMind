import logging
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
import asyncio
import os
import requests
from requests.auth import HTTPBasicAuth
from datetime import datetime

from fastapi import APIRouter, HTTPException, BackgroundTasks
from matching.custom_sql_agent import CustomSQLAgent
from matching.models import CandidateMatch
from matching.vector_search import VectorSearch, search
from matching.synthesis_agent import SynthesisAgent
from matching.reasoning_agent import ReasoningAgent
from matching.categorizer import categorize_candidates
from email_service import email_service
from database.supabase_client import SupabaseClient
from agents.candidate_qa_agent import get_candidate_qa_agent
from matching.requirement_extractor import RequirementExtractor, ProjectRequirements
from matching.hybrid_search import HybridSearch
from matching.agentic_ranker import AgenticRanker
try:
    from database.qdrant_client import QdrantVectorDB
except Exception:
    QdrantVectorDB = None

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

# Router for matching endpoints exposed to frontend
matching_router = APIRouter(prefix="/api/matching", tags=["matching"])

# Initialize agents
_sql_agent = None
_vector_search = None
_synthesis_agent = None
_reasoning_agent = None

# Initialize new agents
_requirement_extractor = None
_hybrid_search = None
_agentic_ranker = None

def get_requirement_extractor():
    global _requirement_extractor
    if not _requirement_extractor:
        _requirement_extractor = RequirementExtractor()
    return _requirement_extractor

def get_hybrid_search():
    global _hybrid_search
    if not _hybrid_search:
        try:
            _hybrid_search = HybridSearch()
        except Exception as e:
            logger.error(f"Hybrid search init failed: {e}")
            return None
    return _hybrid_search

def get_agentic_ranker():
    global _agentic_ranker
    if not _agentic_ranker:
        _agentic_ranker = AgenticRanker()
    return _agentic_ranker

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

async def process_job_auto_match(job_id: str):
    """
    UPDATED: Uses simplified 3-stage pipeline
    Stage 0: Extract requirements
    Stage 1: Hybrid search (SQL + Vector + RRF)
    Stage 2: Agentic ranking
    Stage 3: Synthesis
    """
    logger.info(f"🤖 Auto-match for Job {job_id}")
    db = SupabaseClient()
    
    try:
        # Fetch job
        job_res = db.client.from_("jobs").select("title, description, required_skills, required_domains").eq("id", job_id).single().execute()
        if not job_res.data:
            logger.error(f"Job {job_id} not found")
            return
        
        job = job_res.data
        
        # ================================================================
        # STAGE 0: Extract Requirements
        # ================================================================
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
        
        # ================================================================
        # STAGE 1: Hybrid Search
        # ================================================================
        hybrid = get_hybrid_search()
        if not hybrid:
            logger.error("Hybrid search unavailable")
            return
        
        hybrid_results = await hybrid.search(
            project_description=requirements.original_description,
            # required_tech=requirements.required_tech,
            job_title=requirements.job_title,
            # required_domains=requirements.required_domains,
            min_vetted_score=requirements.min_vetted_score,
            top_k=50
        )
        
        logger.info(f"   🔍 Hybrid: {len(hybrid_results)} candidates")
        
        if not hybrid_results:
            logger.info(f"No candidates found for {job_id}")
            return
        
        # ================================================================
        # STAGE 2: Agentic Ranking
        # ================================================================
        ranker = get_agentic_ranker()
        ranked = await ranker.rank(
            candidates=hybrid_results,
            project_description=requirements.original_description,
            required_skills=requirements.required_tech,
            top_k=15,
            max_searches=20
        )
        
        logger.info(f"   🤖 Ranked: {len(ranked)} candidates")
        
        # Take top 5 for synthesis
        top_5 = ranked[:5]
        
        # ================================================================
        # STAGE 3: Synthesis
        # ================================================================
        synthesis = get_synthesis_agent()
        
        # Convert ranked results to CandidateMatch for synthesis
        from matching.models import CandidateMatch
        
        candidates_for_synthesis = []
        hybrid_lookup = {h.candidate_id: h for h in hybrid_results}
        
        for r in top_5:
            orig = hybrid_lookup.get(r["candidate_id"])
            if not orig:
                continue
            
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
        
        # ================================================================
        # Persistence
        # ================================================================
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
            
            # Notify admin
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


# async def process_job_auto_match(job_id: str):
#     """
#     Background Task: Runs the full AI matching pipeline for a job
#     and stores results in the database.
#     """
#     logger.info(f"🤖 STARTED: Auto-match pipeline for Job {job_id}")
#     db = SupabaseClient()
    
#     try:
#         # 1. Fetch Job Details
#         job_res = db.client.from_("jobs").select("title, description, required_skills, required_domains").eq("id", job_id).single().execute()
#         if not job_res.data:
#             logger.error(f"❌ Job {job_id} not found for auto-match")
#             return
        
#         job = job_res.data
#         job_description = job["description"]
#         job_title = job["title"]

#         # 2. Pipeline Execution
        
#         # [A] SQL Stage
#         agent = get_sql_agent()
#         agent_result = agent.find_best_candidates(job_description)
#         sql_candidates = agent_result.candidates
        
#         if not sql_candidates:
#             logger.info(f"ℹ️ No SQL candidates found for job {job_id}")
#             return

#         # [B] Vector Stage
#         vector = get_vector_search()
#         pipeline_candidates = []
#         if vector:
#             candidate_ids = [c.candidate_id for c in sql_candidates]
#             # Use query from SQL agent or fallback to description
#             v_query = agent_result.vector_query or job_description
            
#             try:
#                 vector_matches = await search(
#                     project_description=v_query,
#                     candidate_ids=candidate_ids,
#                     top_k=7,
#                     mode='controlled'
#                 )
                
#                 # Merge scores
#                 sql_lookup = {c.candidate_id: c for c in sql_candidates}
#                 for vm in vector_matches:
#                     if vm.candidate_id in sql_lookup:
#                         orig = sql_lookup[vm.candidate_id]
#                         orig.combined_score = vm.vector_score
#                         # Store highlight text for reasoning agent
#                         orig.best_match_text = vm.best_match_text 
#                         pipeline_candidates.append(orig)
#             except Exception as e:
#                 logger.error(f"Vector search warning: {e}")
#                 pipeline_candidates = sql_candidates[:7]
#         else:
#             pipeline_candidates = sql_candidates[:7]

#         # [C] Reasoning & Selection Stage
#         reasoning = get_reasoning_agent()
#         # Returns top 5 fully evaluated candidates
#         selected = await reasoning.select_top_k(pipeline_candidates, job_description, k=5)
        
#         # [D] Synthesis (Optional summary generation)
#         synthesis = get_synthesis_agent()
#         if selected:
#             await synthesis.synthesize_batch(selected, job_description)

#         # 3. Persistence
#         final_insertion_data = []
#         for match in selected:
#             # Determine reasoning text
#             reason = "AI Match"
#             if match.brief and match.brief.selection_rationale:
#                 reason = match.brief.selection_rationale
#             elif match.best_match_text:
#                 reason = match.best_match_text[:500]

#             final_insertion_data.append({
#                 "job_id": job_id,
#                 "candidate_id": match.candidate_id,
#                 "source": "ai_match",
#                 "ai_match_score": int(match.combined_score),
#                 "match_reasoning": reason,
#                 "developer_status": "pending_approval", # Wait for admin/client review
#                 "ai_matched_at": datetime.utcnow().isoformat()
#             })
            
#         if final_insertion_data:
#             insert_res = db.client.from_("job_candidates").insert(final_insertion_data).execute()
#             inserted_rows = insert_res.data or []

#             # 4. Notification
#             email_service.send_admin_match_notification(
#                 job_title=job_title,
#                 candidate_count=len(inserted_rows),
#                 matches=[{
#                     "match_id": r.get("id"),
#                     "candidate_id": r.get("candidate_id"),
#                     "match_score": r.get("ai_match_score")
#                 } for r in inserted_rows]
#             )
            
#             logger.info(f"✅ COMPLETED: Auto-match for Job {job_id} - Found {len(final_insertion_data)} matches")
#         else:
#             logger.info(f"ℹ️ Auto-match finished with 0 final selections for Job {job_id}")

#     except Exception as e:
#         logger.error(f"❌ CRITICAL: Auto-match logic failed for {job_id}: {e}", exc_info=True)

# --- API ENDPOINTS ---

@router.get("/matches/pending")
async def get_pending_matches():
    """
    Fetch all matches pending approval.
    Uses Backend Service Key to bypass RLS.
    """
    db = SupabaseClient()
    try:
        # Deep fetch: Job -> Client, Candidate
        response = db.client.from_("job_candidates").select(
            "id, job_id, candidate_id, ai_match_score, match_reasoning, ai_matched_at, "
            "jobs (id, title, status, profiles_clients (company_name, first_name, last_name, email)), "
            "profiles_candidate (first_name, last_name, email, location, designation, github_profile, vetted_score)"
        )\
        .eq("developer_status", "pending_approval")\
        .eq("jobs.status", "open")\
        .eq("jobs.is_deleted", False)\
        .order("ai_matched_at", desc=True)\
        .execute()
        
        return response.data
    except Exception as e:
        logger.error(f"Error fetching pending matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/matches/all")
async def get_all_matches():
    """
    Fetch ALL AI matches (pending + approved) with full candidate details and client review status.
    Used by the admin dashboard to show a complete overview.
    """
    db = SupabaseClient()
    try:
        response = db.client.from_("job_candidates").select(
            "id, job_id, candidate_id, ai_match_score, match_reasoning, ai_matched_at, "
            "developer_status, admin_approved, client_status, is_viewed_by_client, client_reviewed_at, "
            "developer_responded_at, created_at, updated_at, "
            "client_action, hire_status, interview_scheduled_at, interview_notes, candidate_response, candidate_response_at, "
            "jobs (id, title, description, status, required_skills, required_domains, "
            "  profiles_clients (id, company_name, first_name, last_name, email)), "
            "profiles_candidate (id, first_name, last_name, email, location, designation, github_profile, vetted_score)"
        )\
        .eq("source", "ai_match")\
        .eq("jobs.is_deleted", False)\
        .order("ai_matched_at", desc=True)\
        .execute()
        
        # Enrich with additional candidate data from 'candidates' table
        matches = response.data or []
        candidate_ids = list(set([m["candidate_id"] for m in matches if m.get("candidate_id")]))
        
        tech_map = {}
        if candidate_ids:
            tech_res = db.client.from_("candidates").select(
                "id, vetted_score, readiness_level, supervision_level, portfolio_quality, "
                "tech_stack, frameworks, domains, best_for_projects, primary_strengths, project_count"
            ).in_("id", candidate_ids).execute()
            
            if tech_res.data:
                tech_map = {t["id"]: t for t in tech_res.data}
        
        # Merge technical profile into each match
        for m in matches:
            cid = m.get("candidate_id")
            m["technical_profile"] = tech_map.get(cid, {})
        
        return matches
    except Exception as e:
        logger.error(f"Error fetching all matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/jobs/{job_id}/auto-match")
async def trigger_auto_match_endpoint(job_id: str, background_tasks: BackgroundTasks):
    """
    Trigger the AI Auto-Matching pipeline for a specific job.
    Returns immediately; pipeline runs in background.
    """
    # Fire and forget
    background_tasks.add_task(process_job_auto_match, job_id)
    return {"status": "triggered", "message": "AI matching started in background"}

# @router.post("/jobs/{job_id}/extract-requirements")
# async def extract_job_requirements_endpoint(job_id: str, background_tasks: BackgroundTasks):
#     """
#     Background task to extract requirements using LLM.
#     """
#     async def _extract_task(jid):
#         db = SupabaseClient()
#         agent = get_sql_agent()
#         try:
#             job_data = db.client.from_("jobs").select("title, description").eq("id", jid).single().execute()
#             if job_data.data:
#                 job = job_data.data
#                 extracted = agent.extract_requirements(job["description"], job["title"])
                
#                 db.client.from_("jobs").update({
#                     "required_skills": extracted.get("required_skills", []),
#                     "required_domains": extracted.get("required_domains", []),
#                     "seniority_level": extracted.get("seniority_level", "Mid-Level"),
#                     "ai_extraction_status": "completed",
#                     "extracted_at": "now()"
#                 }).eq("id", jid).execute()
#                 logger.info(f"✅ Requirements extracted for Job {jid}")
#         except Exception as e:
#             logger.error(f"Extraction failed: {e}")

#     background_tasks.add_task(_extract_task, job_id)
#     return {"status": "triggered"}

# Update requirement extraction endpoint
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
            
            # Update job with extracted data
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

# @router.post("/approve-match/{match_id}")
# async def approve_match_endpoint(match_id: str):
#     """Admin approves a match -> Candidate gets notified + admin_approved=True."""
#     db = SupabaseClient()
#     try:
#         match_query = db.client.from_("job_candidates").select("*, jobs(title), profiles_candidate(email, first_name)").eq("id", match_id).single().execute()
#         if not match_query.data: raise HTTPException(status_code=404, detail="Match not found")
#         m_data = match_query.data
        
#         # Update Status AND admin_approved
#         db.client.from_("job_candidates").update({
#             "developer_status": "pending",
#             "admin_approved": True,  # <--- UPDATED HERE
#             "updated_at": "now()"
#         }).eq("id", match_id).execute()
        
#         email_service.send_candidate_match_notification(
#             candidate_email=m_data["profiles_candidate"]["email"],
#             job_title=m_data["jobs"]["title"],
#             match_score=m_data["ai_match_score"]
#         )
#         return {"status": "success"}
#     except Exception as e:
#         logger.error(f"Approval failed: {e}")
#         raise HTTPException(status_code=500, detail=str(e))


@router.post("/approve-match/{match_id}")
async def approve_match_endpoint(match_id: str):
    """Admin approves a match -> Candidate gets notified + admin_approved=True."""
    db = SupabaseClient()
    try:
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(title, id), profiles_candidate(email, first_name)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")
        
        m_data = match_query.data
        candidate_id = m_data["candidate_id"]
        job_title = m_data["jobs"]["title"]
        job_id = m_data["jobs"]["id"]
        match_score = m_data["ai_match_score"]
        
        # 1. Update Status
        db.client.from_("job_candidates").update({
            "developer_status": "pending",
            "admin_approved": True,
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        # 2. Create In-App Notification ✅ ADD THIS
        try:
            notification_data = {
                "user_id": candidate_id,
                "type": "ai_match",
                "title": "🎯 New AI Match Found!",
                "message": f"You've been matched with '{job_title}'. Match Score: {match_score}%",
                "link": f"/dashboard/developer/auto-matches",
                "metadata": {
                    "job_id": job_id,
                    "match_id": match_id,
                    "score": match_score
                }
            }
            res = db.client.from_("notifications").insert(notification_data).execute()
            # Log response details to surface errors (Supabase Python client returns .data and .error)
            try:
                err = getattr(res, 'error', None)
                data = getattr(res, 'data', None)
                if err:
                    logger.error(f"Notification insert returned error: {err}")
                    logger.debug(f"Notification insert response: {res}")
                else:
                    logger.info(f"✅ Notification created for candidate {candidate_id} (data: {data})")
            except Exception:
                # Fallback: log entire response object
                logger.info(f"Notification insert raw response: {res}")
        except Exception as e:
            logger.error(f"Failed to create notification: {e}")
            # Don't fail the whole request if notification fails
        
        # 3. Send Email
        email_service.send_candidate_match_notification(
            candidate_email=m_data["profiles_candidate"]["email"],
            job_title=job_title,
            match_score=match_score
        )
        
        return {"status": "success"}
    
    except Exception as e:
        logger.error(f"Approval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/accept-match/{match_id}")
async def accept_match_endpoint(match_id: str):
    """Developer accepts an AI match. Update developer_status and notify client via email."""
    db = SupabaseClient()
    try:
        # Fetch match with job and client info
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(title, client_id, profiles_clients(email, first_name, last_name)), profiles_candidate(email, first_name, last_name)"
        ).eq("id", match_id).single().execute()

        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")

        m_data = match_query.data

        # Update developer_status to 'interested' and set responded timestamp
        try:
            db.client.from_("job_candidates").update({
                "developer_status": "interested",
                "developer_responded_at": "now()",
                "updated_at": "now()"
            }).eq("id", match_id).execute()
        except Exception as e:
            logger.error(f"Failed to update job_candidates for accept {match_id}: {e}")
            raise HTTPException(status_code=500, detail=str(e))

        # Notify client via email (if client email present)
        client_email = None
        client_name = None
        try:
            job_info = m_data.get("jobs") or {}
            pc = job_info.get("profiles_clients")
            # profiles_clients may be a dict or a list depending on supabase shape
            if isinstance(pc, list) and len(pc) > 0:
                pc = pc[0]
            if pc:
                client_email = pc.get("email")
                client_name = pc.get("first_name")
        except Exception:
            client_email = None

        candidate_name = None
        try:
            cand = m_data.get("profiles_candidate")
            if cand:
                candidate_name = cand.get("first_name") or cand.get("email")
        except Exception:
            candidate_name = None

        job_title = (m_data.get("jobs") or {}).get("title") if m_data.get("jobs") else m_data.get("job_id")

        if client_email:
            subject = f"Developer interested: {candidate_name or 'A developer'} — {job_title}"
            plain = f"Hello {client_name or ''},\n\nA developer has expressed interest in your project '{job_title}'.\n\nCandidate: {candidate_name or m_data.get('candidate_id')}\nMatch Score: {m_data.get('ai_match_score')}%\n\nPlease review the candidate in your dashboard.\n\n-- Vetrics"
            html = f"<p>Hello {client_name or ''},</p><p>A developer has expressed interest in your project '<strong>{job_title}</strong>'.</p><p><strong>Candidate:</strong> {candidate_name or m_data.get('candidate_id')}<br/><strong>Match Score:</strong> {m_data.get('ai_match_score')}%</p><p>Please review the candidate in your <a href=\"{email_service.frontend_url}/dashboard/client\">dashboard</a>.</p><p>— Vetrics</p>"
            try:
                # Use the email_service singleton
                email_service._send_email(client_email, subject, plain, html)
                # Also create an in-app notification for the client
                try:
                    client_id = (m_data.get('jobs') or {}).get('client_id')
                    notif_msg = f"{candidate_name or m_data.get('candidate_id')} has expressed interest in '{job_title}'."
                    db.client.from_("notifications").insert({
                        "user_id": client_id,
                        "title": subject,
                        "message": notif_msg,
                        "link": f"/dashboard/client/matches"
                    }).execute()
                except Exception as e:
                    logger.error(f"Failed to create in-app notification for match {match_id}: {e}")
            except Exception as e:
                logger.error(f"Failed to send client notification email for match {match_id}: {e}")

        return {"status": "success"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Accept match failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))




@router.post("/reject-match/{match_id}")
async def reject_match_endpoint(match_id: str):
    db = SupabaseClient()
    try:
        db.client.from_("job_candidates").delete().eq("id", match_id).execute()
        return {"status": "success"}
    except Exception as e:
        logger.error(f"Rejection failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/matches/{match_id}/mark-reviewed")
async def mark_match_viewed(match_id: str, background_tasks: BackgroundTasks):
    """Mark a job_candidate row as viewed by the client and set timestamp.
    Also schedules emails to the candidate (developer) and admin notifying them of the review.
    """
    db = SupabaseClient()
    try:
        update_res = db.client.from_("job_candidates").update({
            "is_viewed_by_client": True,
            "client_reviewed_at": "now()",
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        logger.info(f"Marked match {match_id} as viewed by client.")
        # surface supabase client errors if any
        err = getattr(update_res, 'error', None)
        if err:
            logger.error(f"Failed to mark match {match_id} viewed: {err}")
            raise Exception(err)

        # Fetch enriched match info to send emails (jobs, candidate profile, client info)
        try:
            fetch_res = db.client.from_("job_candidates").select(
                "id, job_id, candidate_id, ai_match_score, client_reviewed_at,"
                " jobs(id, title, client_id, profiles_clients(email, company_name, first_name, last_name)),"
                " profiles_candidate(email, first_name, last_name)"
            ).eq("id", match_id).single().execute()

            match_row = fetch_res.data or {}
        except Exception as e:
            logger.warning(f"Could not fetch match details for emails: {e}")
            match_row = {}

        # Prepare email bodies
        def _send_review_emails(match_info: dict):
            try:
                job = (match_info.get("jobs") or {})
                cand = (match_info.get("profiles_candidate") or {})
                client = (job.get("profiles_clients") or {}) if job else {}

                job_title = job.get("title") or "a project"
                candidate_email = cand.get("email")
                candidate_name = f"{cand.get('first_name', '')} {cand.get('last_name', '')}".strip() or "Developer"
                client_name = client.get('company_name') or client.get('first_name') or "Client"
                reviewed_at = match_info.get("client_reviewed_at")

                # Developer email
                if candidate_email:
                    subj_dev = f"Your profile was reviewed by {client_name} — {job_title}"
                    plain_dev = f"Hi {candidate_name},\n\nGood news — the client ({client_name}) reviewed your profile for the project: \"{job_title}\" on {reviewed_at or 'now'}.\n\nVisit the dashboard to view details: {email_service.frontend_url}/dashboard/developer/auto-matches\n\nBest,\nVetrics Team"
                    html_dev = f"<p>Hi {candidate_name},</p><p>Good news — the client (<strong>{client_name}</strong>) reviewed your profile for the project: <strong>\"{job_title}\"</strong> on {reviewed_at or 'now'}.</p><p><a href=\"{email_service.frontend_url}/dashboard/developer/auto-matches\">View in dashboard →</a></p><p>Best,<br/>Vetrics Team</p>"
                    email_service._send_email(candidate_email, subj_dev, plain_dev, html_dev)

                # Admin email (single admin address configured)
                admin_to = getattr(email_service, 'admin_email', None)
                if admin_to:
                    subj_admin = f"Client reviewed candidate for {job_title}"
                    plain_admin = f"Admin,\n\nThe client ({client_name}) reviewed candidate {cand.get('email') or cand.get('first_name')} for the project: \"{job_title}\" on {reviewed_at or 'now'}.\n\nMatch ID: {match_info.get('id')}\n\nView admin dashboard: {email_service.frontend_url}/dashboard/admin\n\nRegards,\nVetrics System"
                    html_admin = f"<p>Admin,</p><p>The client (<strong>{client_name}</strong>) reviewed candidate <strong>{cand.get('email') or cand.get('first_name')}</strong> for the project: <strong>\"{job_title}\"</strong> on {reviewed_at or 'now'}.</p><p>Match ID: {match_info.get('id')}</p><p><a href=\"{email_service.frontend_url}/dashboard/admin\">Open admin dashboard →</a></p>"
                    email_service._send_email(admin_to, subj_admin, plain_admin, html_admin)

            except Exception as e:
                logger.error(f"Error sending review emails: {e}")

        # Schedule email sending in background so response is immediate
        background_tasks.add_task(_send_review_emails, match_row)

        return {"status": "success"}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Mark reviewed failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# HIRING WORKFLOW ENDPOINTS
# ============================================================================

class ScheduleInterviewRequest(BaseModel):
    interview_date: str  # ISO date string
    notes: Optional[str] = None


@router.post("/match/{match_id}/schedule-interview")
async def schedule_interview_endpoint(match_id: str, request: ScheduleInterviewRequest, background_tasks: BackgroundTasks):
    """
    Client schedules an interview with a matched candidate.
    Updates job_candidates with interview details and sends emails to admin + candidate.
    """
    db = SupabaseClient()
    try:
        # Fetch match with job and candidate info
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(email, first_name, last_name, company_name)), "
            "profiles_candidate(id, email, first_name, last_name)"
        ).eq("id", match_id).single().execute()

        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")

        m_data = match_query.data
        job = m_data.get("jobs") or {}
        candidate = m_data.get("profiles_candidate") or {}
        client = job.get("profiles_clients") or {}
        if isinstance(client, list) and len(client) > 0:
            client = client[0]

        # Update job_candidates with interview details
        db.client.from_("job_candidates").update({
            "client_action": "interview_requested",
            "client_action_at": "now()",
            "interview_scheduled_at": request.interview_date,
            "interview_notes": request.notes,
            "hire_status": "interview_scheduled",
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        logger.info(f"Scheduled interview for match {match_id} at {request.interview_date}")

        # Create notification for candidate
        try:
            db.client.from_("notifications").insert({
                "user_id": m_data["candidate_id"],
                "type": "interview_scheduled",
                "title": f"Interview Scheduled: {job.get('title', 'Project')}",
                "message": f"You have an interview scheduled for {request.interview_date}. Check your email for details.",
                "metadata": {"match_id": match_id, "job_id": job.get("id"), "interview_date": request.interview_date},
                "is_read": False
            }).execute()
        except Exception as e:
            logger.warning(f"Failed to create interview notification: {e}")

        # Send emails in background
        def _send_interview_emails():
            try:
                job_title = job.get("title", "a project")
                candidate_email = candidate.get("email")
                candidate_name = f"{candidate.get('first_name', '')} {candidate.get('last_name', '')}".strip() or "Developer"
                client_name = client.get("company_name") or f"{client.get('first_name', '')} {client.get('last_name', '')}".strip() or "Client"
                interview_date = request.interview_date
                notes = request.notes or "No additional notes."

                # Email to Candidate
                if candidate_email:
                    subj = f"Interview Scheduled: {job_title}"
                    plain = f"Hi {candidate_name},\n\nGood news! {client_name} has scheduled an interview with you for the project: \"{job_title}\".\n\nInterview Date: {interview_date}\nNotes: {notes}\n\nPlease respond to confirm your availability in your dashboard.\n\nBest,\nVetrics Team"
                    html = f"<p>Hi {candidate_name},</p><p>Good news! <strong>{client_name}</strong> has scheduled an interview with you for the project: <strong>\"{job_title}\"</strong>.</p><p><strong>Interview Date:</strong> {interview_date}<br/><strong>Notes:</strong> {notes}</p><p><a href=\"{email_service.frontend_url}/dashboard/developer\">Respond in your dashboard →</a></p><p>Best,<br/>Vetrics Team</p>"
                    email_service._send_email(candidate_email, subj, plain, html)

                # Email to Admin
                admin_email = getattr(email_service, 'admin_email', None)
                if admin_email:
                    subj_admin = f"Interview Scheduled: {candidate_name} for {job_title}"
                    plain_admin = f"Admin,\n\n{client_name} has scheduled an interview with {candidate_name} for \"{job_title}\".\n\nInterview Date: {interview_date}\nMatch ID: {match_id}\n\nVetrics System"
                    html_admin = f"<p>Admin,</p><p><strong>{client_name}</strong> has scheduled an interview with <strong>{candidate_name}</strong> for <strong>\"{job_title}\"</strong>.</p><p><strong>Date:</strong> {interview_date}<br/><strong>Match ID:</strong> {match_id}</p>"
                    email_service._send_email(admin_email, subj_admin, plain_admin, html_admin)

            except Exception as e:
                logger.error(f"Error sending interview emails: {e}")

        background_tasks.add_task(_send_interview_emails)

        return {"status": "success", "message": "Interview scheduled successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Schedule interview failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/match/{match_id}/direct-hire")
async def direct_hire_endpoint(match_id: str, background_tasks: BackgroundTasks):
    """
    Client makes a direct hire offer to a matched candidate.
    Updates job_candidates with hire offer and sends emails to admin + candidate.
    """
    db = SupabaseClient()
    try:
        # Fetch match with job and candidate info
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(email, first_name, last_name, company_name)), "
            "profiles_candidate(id, email, first_name, last_name)"
        ).eq("id", match_id).single().execute()

        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")

        m_data = match_query.data
        job = m_data.get("jobs") or {}
        candidate = m_data.get("profiles_candidate") or {}
        client = job.get("profiles_clients") or {}
        if isinstance(client, list) and len(client) > 0:
            client = client[0]

        # Update job_candidates with direct hire offer
        db.client.from_("job_candidates").update({
            "client_action": "direct_hire",
            "client_action_at": "now()",
            "hire_status": "offer_made",
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        logger.info(f"Direct hire offer made for match {match_id}")

        # Create notification for candidate
        try:
            db.client.from_("notifications").insert({
                "user_id": m_data["candidate_id"],
                "type": "direct_hire_offer",
                "title": f"Job Offer: {job.get('title', 'Project')}",
                "message": f"Congratulations! You have received a direct job offer. Check your dashboard to respond.",
                "metadata": {"match_id": match_id, "job_id": job.get("id")},
                "is_read": False
            }).execute()
        except Exception as e:
            logger.warning(f"Failed to create hire notification: {e}")

        # Send emails in background
        def _send_hire_emails():
            try:
                job_title = job.get("title", "a project")
                candidate_email = candidate.get("email")
                candidate_name = f"{candidate.get('first_name', '')} {candidate.get('last_name', '')}".strip() or "Developer"
                client_name = client.get("company_name") or f"{client.get('first_name', '')} {client.get('last_name', '')}".strip() or "Client"

                # Email to Candidate
                if candidate_email:
                    subj = f"🎉 Job Offer: {job_title}"
                    plain = f"Hi {candidate_name},\n\nCongratulations! {client_name} has made a direct job offer to you for the project: \"{job_title}\".\n\nPlease respond in your dashboard to accept or decline this offer.\n\nBest,\nVetrics Team"
                    html = f"<p>Hi {candidate_name},</p><p>🎉 <strong>Congratulations!</strong> <strong>{client_name}</strong> has made a direct job offer to you for the project: <strong>\"{job_title}\"</strong>.</p><p><a href=\"{email_service.frontend_url}/dashboard/developer\">Respond in your dashboard →</a></p><p>Best,<br/>Vetrics Team</p>"
                    email_service._send_email(candidate_email, subj, plain, html)

                # Email to Admin
                admin_email = getattr(email_service, 'admin_email', None)
                if admin_email:
                    subj_admin = f"Direct Hire Offer: {candidate_name} for {job_title}"
                    plain_admin = f"Admin,\n\n{client_name} has made a direct hire offer to {candidate_name} for \"{job_title}\".\n\nMatch ID: {match_id}\n\nVetrics System"
                    html_admin = f"<p>Admin,</p><p><strong>{client_name}</strong> has made a direct hire offer to <strong>{candidate_name}</strong> for <strong>\"{job_title}\"</strong>.</p><p><strong>Match ID:</strong> {match_id}</p>"
                    email_service._send_email(admin_email, subj_admin, plain_admin, html_admin)

            except Exception as e:
                logger.error(f"Error sending hire emails: {e}")

        background_tasks.add_task(_send_hire_emails)

        return {"status": "success", "message": "Direct hire offer sent successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Direct hire failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


class OfferResponseRequest(BaseModel):
    response: str  # 'accepted' or 'declined'


@router.post("/offer/{match_id}/respond")
async def respond_to_offer_endpoint(match_id: str, request: OfferResponseRequest, background_tasks: BackgroundTasks):
    """
    Candidate (developer) responds to an interview or hire offer.
    Updates job_candidates with response and sends emails to admin + client.
    """
    db = SupabaseClient()
    try:
        if request.response not in ['accepted', 'declined']:
            raise HTTPException(status_code=400, detail="Response must be 'accepted' or 'declined'")

        # Fetch match with job and candidate info
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, client_id, profiles_clients(email, first_name, last_name, company_name)), "
            "profiles_candidate(id, email, first_name, last_name)"
        ).eq("id", match_id).single().execute()

        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")

        m_data = match_query.data
        job = m_data.get("jobs") or {}
        candidate = m_data.get("profiles_candidate") or {}
        client = job.get("profiles_clients") or {}
        if isinstance(client, list) and len(client) > 0:
            client = client[0]

        client_action = m_data.get("client_action")  # 'interview_requested' or 'direct_hire'

        # Update job_candidates with response
        new_status = "accepted" if request.response == "accepted" else "declined"
        db.client.from_("job_candidates").update({
            "candidate_response": request.response,
            "candidate_response_at": "now()",
            "hire_status": new_status,
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        logger.info(f"Candidate responded '{request.response}' to offer {match_id}")

        # Send emails in background
        def _send_response_emails():
            try:
                job_title = job.get("title", "a project")
                candidate_name = f"{candidate.get('first_name', '')} {candidate.get('last_name', '')}".strip() or "Developer"
                client_email = client.get("email")
                client_name = client.get("company_name") or f"{client.get('first_name', '')} {client.get('last_name', '')}".strip() or "Client"

                offer_type = "interview" if client_action == "interview_requested" else "job offer"
                status_text = "accepted" if request.response == "accepted" else "declined"

                # Email to Client
                if client_email:
                    if request.response == "accepted":
                        subj = f"✅ {candidate_name} accepted your {offer_type} - {job_title}"
                        plain = f"Hi {client_name},\n\nGreat news! {candidate_name} has accepted your {offer_type} for \"{job_title}\".\n\nNext steps will be communicated soon.\n\nBest,\nVetrics Team"
                        html = f"<p>Hi {client_name},</p><p>✅ <strong>Great news!</strong> {candidate_name} has accepted your {offer_type} for <strong>\"{job_title}\"</strong>.</p><p>Next steps will be communicated soon.</p><p>Best,<br/>Vetrics Team</p>"
                    else:
                        subj = f"❌ {candidate_name} declined your {offer_type} - {job_title}"
                        plain = f"Hi {client_name},\n\nUnfortunately, {candidate_name} has declined your {offer_type} for \"{job_title}\".\n\nYou may want to consider other matched candidates.\n\nBest,\nVetrics Team"
                        html = f"<p>Hi {client_name},</p><p>❌ Unfortunately, {candidate_name} has declined your {offer_type} for <strong>\"{job_title}\"</strong>.</p><p>You may want to consider other matched candidates.</p><p>Best,<br/>Vetrics Team</p>"
                    email_service._send_email(client_email, subj, plain, html)

                # Email to Admin
                admin_email = getattr(email_service, 'admin_email', None)
                if admin_email:
                    emoji = "✅" if request.response == "accepted" else "❌"
                    subj_admin = f"{emoji} Candidate {status_text} {offer_type}: {candidate_name} - {job_title}"
                    plain_admin = f"Admin,\n\n{candidate_name} has {status_text} the {offer_type} from {client_name} for \"{job_title}\".\n\nMatch ID: {match_id}\n\nVetrics System"
                    html_admin = f"<p>Admin,</p><p>{emoji} <strong>{candidate_name}</strong> has {status_text} the {offer_type} from <strong>{client_name}</strong> for <strong>\"{job_title}\"</strong>.</p><p><strong>Match ID:</strong> {match_id}</p>"
                    email_service._send_email(admin_email, subj_admin, plain_admin, html_admin)

            except Exception as e:
                logger.error(f"Error sending response emails: {e}")

        background_tasks.add_task(_send_response_emails)

        return {"status": "success", "message": f"Response '{request.response}' recorded successfully"}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Respond to offer failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@matching_router.post("/jobs")
async def match_jobs_batch_endpoint(payload: Dict[str, Any], background_tasks: BackgroundTasks):
    """
    Frontend calls this to batch match multiple jobs (e.g., on dashboard load).
    """
    jobs = payload.get("jobs", [])
    scheduled = []
    for job in jobs:
        jid = job.get("id") or job.get("job_id")
        if jid:
            background_tasks.add_task(process_job_auto_match, jid)
            scheduled.append(jid)
            
    return {"scheduled": scheduled, "status": "triggered"}

@matching_router.get("/candidate/{candidate_id}")
async def get_candidate_matches(candidate_id: str):
    """
    Fetch auto-matches for a specific candidate.
    Bypasses RLS to ensure data is returned even if frontend policies are strict.
    """
    db = SupabaseClient()
    try:
        # Join job_candidates with jobs table to get details
        # Filters: 
        # 1. Match score >= 70
        # 2. Job is OPEN and NOT DELETED
        # 3. Optional: Check if admin_approved is True (if you want admin oversight before showing devs)
        response = db.client.from_("job_candidates").select(
            "ai_match_score, match_reasoning, jobs!inner(*)"
        )\
        .eq("candidate_id", candidate_id)\
        .gte("ai_match_score", 70)\
        .eq("jobs.status", "open")\
        .eq("jobs.is_deleted", False)\
        .order("ai_match_score", desc=True)\
        .execute()
        
        return response.data
    except Exception as e:
        logger.error(f"Error fetching candidate matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    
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

# @router.post("/match")
# async def match_candidates(request: ProjectMatchRequest):
#     steps = []
#     steps.append({"step": "init", "status": "running", "message": "Starting pipeline..."})
    
#     # --- STAGE 1: SQL ---
#     agent = get_sql_agent()
#     steps.append({"step": "sql", "status": "running", "message": "SQL Agent exploring database..."})
    
#     agent_result = agent.find_best_candidates(request.description)
#     sql_candidates = agent_result.candidates
#     extracted_criteria = agent_result.extracted_criteria
    
#     steps.append({"step": "sql", "status": "complete", "message": f"Found {len(sql_candidates)} candidates via SQL"})

#     requirements = {
#         "tech_stack": extracted_criteria.get("tech_stack", []),
#         "domains": extracted_criteria.get("domains", []),
#         "complexity": extracted_criteria.get("seniority", "Unknown"),
#     }

#     if not sql_candidates:
#         return {"requirements": requirements, "matches": [], "pipeline_logs": steps}

#     # --- STAGE 2: VECTOR ---
#     steps.append({"step": "vector", "status": "running", "message": "Vector Agent analyzing semantics..."})
#     vector = get_vector_search()
#     pipeline_candidates = []

#     if vector:
#         try:
#             candidate_ids = [c.candidate_id for c in sql_candidates]
#             v_query = agent_result.vector_query or request.description

#             # Use unified async search API in 'controlled' mode (LLM-driven)
#             vector_matches = await search(
#                 project_description=v_query,
#                 candidate_ids=candidate_ids,
#                 top_k=7,
#                 mode='controlled',
#                 max_iters=3,
#                 min_confidence=0.75
#             )

#             # Hydrate matches back into CandidateMatch objects
#             sql_lookup = {c.candidate_id: c for c in sql_candidates}
#             for vm in vector_matches:
#                 if vm.candidate_id in sql_lookup:
#                     orig = sql_lookup[vm.candidate_id]
#                     orig.vector_score = vm.vector_score
#                     orig.combined_score = vm.vector_score
#                     orig.best_match_text = vm.best_match_text
#                     orig.vector_highlights = vm.highlights
#                     pipeline_candidates.append(orig)

#             steps.append({"step": "vector", "status": "complete", "message": f"Ranked {len(pipeline_candidates)} candidates"})
#         except Exception as e:
#             logger.error(f"Vector search failed: {e}")
#             pipeline_candidates = sql_candidates[:7]
#             steps.append({"step": "vector", "status": "error", "message": "Vector search failed, using SQL pool"})
#     else:
#         pipeline_candidates = sql_candidates[:7]

#     # --- STAGE 3: CATEGORIZATION ---
#     steps.append({"step": "categorization", "status": "running", "message": "Categorizer tagging and scoring candidates..."})
#     try:
#         pipeline_candidates = categorize_candidates(pipeline_candidates, requirements)
#         steps.append({"step": "categorization", "status": "complete", "message": "Candidates categorized"})
#     except Exception as e:
#         logger.error(f"Categorization failed: {e}")
#         steps.append({"step": "categorization", "status": "error", "message": "Categorization failed"})

#     # --- STAGE 4: REASONING ---
#     steps.append({"step": "reasoning", "status": "running", "message": "Reasoning Agent (Board) debating..."})
#     reasoning = get_reasoning_agent()

#     # Use ReasoningAgent to evaluate candidates and select top-K
#     final_matches = []
#     if pipeline_candidates:
#         # ReasoningAgent.select_top_k will evaluate and return top-5
#         selected = await reasoning.select_top_k(pipeline_candidates, request.description, k=5, concurrency=2)

#         # --- STAGE 5: SYNTHESIS (generate final briefs only for top candidates) ---
#         steps.append({"step": "synthesis", "status": "running", "message": "Synthesis Agent generating final reports for top candidates..."})
#         synthesis = get_synthesis_agent()
#         if selected:
#             chunk_size = 3
#             for i in range(0, len(selected), chunk_size):
#                 chunk = selected[i:i + chunk_size]
#                 await synthesis.synthesize_batch(chunk, request.description)
#         steps.append({"step": "synthesis", "status": "complete", "message": "Final reports generated"})

#         for evaluated in selected:
#             if not evaluated: continue
#             match_data = {
#                 "candidate_id": evaluated.candidate_id,
#                 "match_score": int(evaluated.combined_score),
#                 "vetted_score": evaluated.vetted_score,
#                 "hourly_rate": evaluated.estimated_hourly_rate,
#                 "tech_stack": evaluated.tech_stack,
#                 "domains": evaluated.domains,
#                 "brief": evaluated.brief.model_dump() if evaluated.brief else None,
#                 "reasoning_debate": evaluated.reasoning_debate,
#                 "selection_rationale": evaluated.brief.selection_rationale if (evaluated.brief and evaluated.brief.selection_rationale) else (evaluated.best_match_text or "No rationale")
#             }
#             final_matches.append(match_data)
#     else:
#         final_matches = []

#     steps.append({"step": "reasoning", "status": "complete", "message": "Pipeline finished"})

#     return {
#         "requirements": requirements,
#         "matches": final_matches,
#         "pipeline_logs": steps
#     }

# @router.post("/jobs/{job_id}/extract-requirements")
# async def extract_job_requirements_endpoint(job_id: str):
#     """
#     Background task to extract requirements from a job posting 
#     and update the job record with structured data.
#     """
#     from database.supabase_client import SupabaseClient
    
#     # Initialize connection
#     agent = get_sql_agent()
#     db = SupabaseClient()
    
#     # 1. Fetch Job Details
#     try:
#         # 🚨 FIX: Changed db.supabase -> db.client
#         job_data = db.client.from_("jobs").select("title, description").eq("id", job_id).single().execute()
        
#         if not job_data.data:
#             return {"status": "error", "message": "Job not found"}
            
#         job = job_data.data
        
#         # 2. Run Extraction via LLM
#         logger.info(f"🧠 Extracting requirements for job {job_id}...")
#         extracted = agent.extract_requirements(job["description"], job["title"])
        
#         # 3. Update Job Record
#         update_data = {
#             "required_skills": extracted["required_skills"],
#             "required_domains": extracted["required_domains"],
#             "seniority_level": extracted["seniority_level"],
#             "ai_extraction_status": "completed",
#             "extracted_at": "now()"
#         }
        
#         # 🚨 FIX: Changed db.supabase -> db.client
#         db.client.from_("jobs").update(update_data).eq("id", job_id).execute()
#         logger.info(f"✅ Job {job_id} updated with requirements")
        
#         return {"status": "success", "extracted": extracted}
        
#     except Exception as e:
#         logger.error(f"❌ Job extraction failed: {e}")
#         # Mark as failed
#         try:
#             # 🚨 FIX: Changed db.supabase -> db.client
#             db.client.from_("jobs").update({"ai_extraction_status": "failed"}).eq("id", job_id).execute()
#         except: 
#             pass    
#         return {"status": "error", "message": str(e)}

# @router.post("/approve-match/{match_id}")
# async def approve_match_endpoint(match_id: str):
#     """
#     Admin approval endpoint to release a match to a developer.
#      match_id should be the UUID from job_candidates table.
#     """
#     from database.supabase_client import SupabaseClient
#     db = SupabaseClient()
    
#     try:
#         # 1. Fetch match details with job and candidate info
#         # We need candidate email and job title for the notification
#         match_query = db.client.from_("job_candidates").select(
#             "*, jobs(title), profiles_candidate(email, first_name)"
#         ).eq("id", match_id).single().execute()
        
#         if not match_query.data:
#             return {"status": "error", "message": "Match not found"}
        
#         match_data = match_query.data
#         candidate_id = match_data["candidate_id"]
#         candidate_email = match_data["profiles_candidate"]["email"]
#         job_title = match_data["jobs"]["title"]
#         match_score = match_data["ai_match_score"]
        
#         # 2. Update match status to 'pending' (making it visible to developer)
#         db.client.from_("job_candidates").update({
#             "developer_status": "pending",
#             "updated_at": "now()"
#         }).eq("id", match_id).execute()
        
#         # 3. Create Notification in Supabase
#         notification_data = {
#             "user_id": candidate_id,
#             "type": "ai_match",
#             "title": "New AI Match Found!",
#             "message": f"You've been matched with a new project: {job_title}. Match Score: {match_score}%",
#             "metadata": {
#                 "job_id": match_data["job_id"],
#                 "match_id": match_id,
#                 "score": match_score
#             }
#         }
#         db.client.from_("notifications").insert(notification_data).execute()
        
#         # 4. Send Email to Candidate
#         if candidate_email:
#             email_service.send_candidate_match_notification(
#                 candidate_email=candidate_email,
#                 job_title=job_title,
#                 match_score=match_score
#             )
            
#         logger.info(f"✅ Match {match_id} approved. Candidate {candidate_id} notified.")
#         return {"status": "success", "message": "Match approved and candidate notified."}
        
#     except Exception as e:
#         logger.error(f"❌ Failed to approve match {match_id}: {e}")
#         return {"status": "error", "message": str(e)}


# @router.post("/reject-match/{match_id}")
# async def reject_match_endpoint(match_id: str):
#     """
#     Admin endpoint to reject an AI-generated match.
#     Action: Hard deletes the row from 'job_candidates'.
#     """
#     from database.supabase_client import SupabaseClient
#     db = SupabaseClient()

#     try:
#         # CHANGE: Use .delete() instead of .update() to remove it from the table entirely
#         response = db.client.from_("job_candidates").delete().eq("id", match_id).execute()

#         # Optional: Check if a row was actually deleted
#         if not response.data:
#             logger.warning(f"⚠️ Match {match_id} not found or already deleted.")

#         logger.info(f"🗑️ Match {match_id} permanently deleted by admin.")
#         return {"status": "success", "message": "Match deleted."}

#     except Exception as e:
#         logger.error(f"❌ Failed to reject match {match_id}: {e}")
#         return {"status": "error", "message": str(e)}

# @router.post("/jobs/{job_id}/auto-match")
# async def trigger_auto_match_endpoint(job_id: str):
#     """
#     Triggers the AI Auto-Matching pipeline for a specific job.
#     Called after project posting.
#     """
#     from database.supabase_client import SupabaseClient
#     from datetime import datetime
    
#     db = SupabaseClient()
    
#     # 1. Fetch Job Details
#     try:
#         job_res = db.client.from_("jobs").select("title, description, required_skills, required_domains").eq("id", job_id).single().execute()
#         if not job_res.data:
#             return {"status": "error", "message": "Job not found"}
        
#         job = job_res.data
#         job_description = job["description"]
#         job_title = job["title"]
        
#         # 2. Run Matching Logic (Same as /match endpoint but background)
#         # We'll re-use the logic but save it to DB
        
#         # --- PHASE A: Find Candidates ---
#         agent = get_sql_agent()
#         agent_result = agent.find_best_candidates(job_description)
#         sql_candidates = agent_result.candidates
        
#         if not sql_candidates:
#             return {"status": "success", "message": "No suitable candidates found for auto-match."}

#         # --- PHASE B: Vector Search ---
#         vector = get_vector_search()
#         pipeline_candidates = []
#         if vector:
#             candidate_ids = [c.candidate_id for c in sql_candidates]
#             v_query = agent_result.vector_query or job_description
#             vector_matches = await search(
#                 project_description=v_query,
#                 candidate_ids=candidate_ids,
#                 top_k=7,
#                 mode='controlled'
#             )
#             sql_lookup = {c.candidate_id: c for c in sql_candidates}
#             for vm in vector_matches:
#                 if vm.candidate_id in sql_lookup:
#                     orig = sql_lookup[vm.candidate_id]
#                     orig.combined_score = vm.vector_score
#                     pipeline_candidates.append(orig)
#         else:
#             pipeline_candidates = sql_candidates[:7]

#         # --- PHASE C: Reasoning & Selection ---
#         reasoning = get_reasoning_agent()
#         selected = await reasoning.select_top_k(pipeline_candidates, job_description, k=5)
        
#         # --- PHASE D: Synthesis (Optional for auto-match, but good for summary) ---
#         synthesis = get_synthesis_agent()
#         if selected:
#             await synthesis.synthesize_batch(selected, job_description)

#         # 3. Store Matches in 'pending_approval' state
#         final_insertion_data = []
#         for match in selected:
#             final_insertion_data.append({
#                 "job_id": job_id,
#                 "candidate_id": match.candidate_id,
#                 "source": "ai_match",
#                 "ai_match_score": int(match.combined_score),
#                 "match_reasoning": match.brief.selection_rationale if (match.brief and match.brief.selection_rationale) else (match.best_match_text or "AI Match"),
#                 "developer_status": "pending_approval",
#                 "ai_matched_at": datetime.utcnow().isoformat()
#             })
            
#         if final_insertion_data:
#             # Insert and capture inserted rows (to get match IDs)
#             insert_res = db.client.from_("job_candidates").insert(final_insertion_data).execute()
#             inserted_rows = insert_res.data or []

#             # 4. Notify Admin (include match IDs so email links can point to admin page)
#             email_service.send_admin_match_notification(
#                 job_title=job_title,
#                 candidate_count=len(inserted_rows),
#                 matches=[{
#                     "match_id": r.get("id"),
#                     "candidate_id": r.get("candidate_id"),
#                     "match_score": r.get("ai_match_score")
#                 } for r in inserted_rows]
#             )
            
#             logger.info(f"🚀 Auto-match complete for job {job_id}. {len(final_insertion_data)} matches pending approval.")
#             return {"status": "success", "matches_found": len(final_insertion_data)}
        
#         return {"status": "success", "message": "No confident AI matches found."}

#     except Exception as e:
#         logger.error(f"❌ Auto-matching failed for job {job_id}: {e}")
#         return {"status": "error", "message": str(e)}


# @matching_router.post("/jobs")
# async def match_jobs_endpoint(payload: Dict[str, Any]):
#     """
#     Receives `{ candidate_id, jobs: [{id, title, description, ...}, ...] }` from frontend.
#     For each job, schedule the background auto-matching pipeline via
#     the existing `trigger_auto_match_endpoint` function.
#     Returns immediately with list of scheduled job ids.
#     """
#     try:
#         jobs = payload.get("jobs", []) or []
#         scheduled = []

#         for job in jobs:
#             job_id = job.get("id") or job.get("job_id")
#             if not job_id:
#                 continue
#             # Fire-and-forget: schedule the auto-match coroutine
#             try:
#                 asyncio.create_task(trigger_auto_match_endpoint(job_id))
#                 scheduled.append(job_id)
#             except Exception as e:
#                 logger.error(f"Failed to schedule auto-match for {job_id}: {e}")

#         return {"scheduled": scheduled, "status": "triggered"}
#     except Exception as e:
#         logger.error(f"Error in /api/matching/jobs: {e}")
#         return {"scheduled": [], "status": "error", "message": str(e)}

class RevokeGitHubRequest(BaseModel):
    access_token: str

@router.post("/github/revoke-grant")
async def revoke_github_grant(request: RevokeGitHubRequest):
    """
    Programmatically revokes the GitHub OAuth application grant for a specific user token.
    This effectively removes 'Vetrics' from the user's 'Authorized OAuth Apps' in GitHub.
    """
    client_id = os.getenv("GITHUB_CLIENT_ID")
    client_secret = os.getenv("GITHUB_CLIENT_SECRET")
    
    if not client_id or not client_secret:
        logger.error("GITHUB_CLIENT_ID or GITHUB_CLIENT_SECRET not set in environment")
        # Don't fail the whole disconnect if server isn't configured, but log it
        return {"status": "error", "message": "Server-side GitHub credentials missing"}

    # GitHub API: DELETE /applications/{client_id}/grant
    url = f"https://api.github.com/applications/{client_id}/grant"
    
    try:
        # We run this in a thread to keep FastAPI happy as requests is synchronous
        def do_delete():
            return requests.delete(
                url,
                json={"access_token": request.access_token},
                auth=HTTPBasicAuth(client_id, client_secret),
                timeout=10
            )
            
        response = await asyncio.to_thread(do_delete)
        
        if response.status_code == 204:
            logger.info("Successfully revoked GitHub grant")
            return {"status": "success", "message": "GitHub grant revoked"}
        else:
            logger.error(f"GitHub revocation failed: {response.status_code} - {response.text}")
            return {"status": "error", "message": f"GitHub error {response.status_code}"}
            
    except Exception as e:
        logger.error(f"Error revoking GitHub grant: {e}")
        return {"status": "error", "message": str(e)}