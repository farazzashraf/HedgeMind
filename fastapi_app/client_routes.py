import logging
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
import asyncio
from datetime import datetime
import os
import httpx
import base64
import json

from fastapi import APIRouter, HTTPException, BackgroundTasks
from matching.models import CandidateMatch
from matching.vector_search import VectorSearch, search
from matching.synthesis_agent import SynthesisAgent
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

# def get_sql_agent():
#     global _sql_agent
#     if not _sql_agent: _sql_agent = CustomSQLAgent()
#     return _sql_agent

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

# def get_reasoning_agent():
#     global _reasoning_agent
#     if not _reasoning_agent: _reasoning_agent = ReasoningAgent()
#     return _reasoning_agent

class ScheduleInterviewRequest(BaseModel):
    interview_date: str
    notes: Optional[str] = None

class OfferResponseRequest(BaseModel):
    response: str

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
        .eq("is_job_deleted", False)\
        .eq("jobs.status", "open")\
        .order("ai_matched_at", desc=True)\
        .execute()
        
        return response.data
    except Exception as e:
        logger.error(f"Error fetching pending matches: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/matches/all")
async def get_all_matches():
    """
    Fetch ALL matches regardless of their status (for Admin Dashboard).
    Uses Backend Service Key to bypass RLS.
    """
    db = SupabaseClient()
    try:
        # 🚨 ADDED: client_action, hire_status, interview_scheduled_at, interview_notes, candidate_response
        response = db.client.from_("job_candidates").select(
            "id, job_id, candidate_id, ai_match_score, match_reasoning, ai_matched_at, developer_status, admin_approved, is_viewed_by_client, client_reviewed_at, "
            "client_action, hire_status, interview_scheduled_at, interview_notes, candidate_response, "
            "jobs (id, title, status, profiles_clients (company_name, first_name, last_name, email)), "
            "profiles_candidate (first_name, last_name, email, location, designation, github_profile, vetted_score)"
        )\
        .eq("is_job_deleted", False)\
        .order("ai_matched_at", desc=True)\
        .execute()
        
        return response.data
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

@matching_router.get("/candidate/{candidate_id}/applications")
async def get_candidate_applications(candidate_id: str):
    """
    Fetch all active applications/matches for a candidate's 'My Jobs' page.
    Filters out any records tied to deleted jobs using an inner join.
    """
    db = SupabaseClient()
    try:
        response = db.client.from_("job_candidates").select(
            "id, candidate_id, ai_match_score, hire_status, client_action, client_action_at, "
            "developer_status, interview_scheduled_at, candidate_response, updated_at, "
            "jobs!inner(id, title, description, work_type, budget_range, created_at, required_skills, is_deleted, "
            "profiles_clients(id, company_name, first_name, last_name))"
        )\
        .eq("candidate_id", candidate_id)\
        .eq("jobs.is_deleted", False)\
        .order("updated_at", desc=True)\
        .execute()
        
        return response.data
    except Exception as e:
        logger.error(f"Error fetching candidate applications: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@matching_router.get("/candidate/{candidate_id}")
async def get_candidate_matches(candidate_id: str):
    """
    Fetch auto-matches for a specific candidate.
    Bypasses RLS to ensure data is returned securely and filters out deleted jobs.
    """
    db = SupabaseClient()
    max_retries = 3
    import time
    
    for attempt in range(max_retries):
        try:
            # Join job_candidates with jobs and profiles_clients
            # !inner forces the row to be dropped if the job is deleted
            response = db.client.from_("job_candidates").select(
                "id, job_id, candidate_id, ai_match_score, match_reasoning, ai_matched_at, "
                "developer_status, client_status, is_viewed_by_client, client_reviewed_at, "
                "client_action, hire_status, interview_scheduled_at, candidate_response, "
                "jobs!inner(*, profiles_clients(*))"
            )\
            .eq("candidate_id", candidate_id)\
            .eq("admin_approved", True)\
            .eq("jobs.is_deleted", False)\
            .order("ai_matched_at", desc=True)\
            .execute()
            
            return response.data
        except Exception as e:
            if attempt < max_retries - 1:
                logger.warning(f"Error fetching candidate matches (attempt {attempt+1}/{max_retries}): {e}. Retrying...")
                time.sleep(2 ** attempt)
            else:
                logger.error(f"Error fetching candidate matches after {max_retries} attempts: {e}")
                raise HTTPException(status_code=500, detail=f"Failed after {max_retries} attempts: {str(e)}")

@matching_router.get("/candidate/{candidate_id}/board")
async def get_job_board(candidate_id: str):
    """
    Fetch the public job board for a candidate.
    Returns candidate profile data (for matching) and all open jobs,
    merged with the candidate's current status on those jobs.
    """
    db = SupabaseClient()
    try:
        # 1. Get candidate details for frontend matching logic
        cand_res = db.client.from_("candidates").select("vetted_score, domains").eq("id", candidate_id).maybe_single().execute()
        candidate = cand_res.data if cand_res.data else {}

        # 2. Get active job candidates for this user to map their statuses
        jc_res = db.client.from_("job_candidates").select("id, job_id, hire_status, developer_status, client_action").eq("candidate_id", candidate_id).execute()
        jc_list = jc_res.data or []
        
        jc_map = {}
        for jc in jc_list:
            status = 'matched'
            if jc.get('hire_status') == 'hired': status = 'hired'
            elif jc.get('hire_status') == 'offer_made': status = 'offer'
            elif jc.get('hire_status') == 'interview_scheduled': status = 'interviewing'
            elif jc.get('client_action') == 'interview_requested': status = 'interview_requested'
            elif jc.get('developer_status') in ['applied', 'interested', 'accepted']: status = 'interested'
            elif jc.get('developer_status') == 'declined': status = 'declined'
            
            jc_map[jc['job_id']] = {'status': status, 'id': jc['id']}

        # 3. Get all open jobs
        jobs_res = db.client.from_("jobs").select(
            "*, profiles_clients(id, company_name, first_name, last_name)"
        ).eq("status", "open").eq("is_deleted", False).order("created_at", desc=True).execute()
        
        jobs = jobs_res.data or []
        
        # 4. Merge and filter out declined jobs
        final_jobs = []
        for j in jobs:
            j_id = j['id']
            match_info = jc_map.get(j_id, {})
            
            # Skip jobs the candidate already declined
            if match_info.get('status') == 'declined':
                continue 
            
            j['my_status'] = match_info.get('status')
            j['job_candidate_id'] = match_info.get('id')
            final_jobs.append(j)

        return {
            "candidate": candidate,
            "jobs": final_jobs
        }
    except Exception as e:
        logger.error(f"Error fetching job board: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@matching_router.get("/candidate/{candidate_id}/active-projects")
async def get_candidate_active_projects(candidate_id: str):
    """
    Fetch active (hired) projects for a candidate.
    Filters out any records tied to deleted jobs using an inner join.
    """
    db = SupabaseClient()
    try:
        response = db.client.from_("job_candidates").select(
            "id, candidate_id, ai_match_score, hire_status, developer_status, updated_at, "
            "jobs!inner(id, title, description, work_type, budget_range, is_deleted, "
            "profiles_clients(id, company_name, first_name, last_name, location))"
        )\
        .eq("candidate_id", candidate_id)\
        .eq("hire_status", "hired")\
        .eq("jobs.is_deleted", False)\
        .order("updated_at", desc=True)\
        .execute()
        
        return response.data
    except Exception as e:
        logger.error(f"Error fetching active projects: {e}")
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

# ============================================================================
# GITHUB OAUTH REVOCATION ENDPOINT
# ============================================================================

class GitHubRevokeRequest(BaseModel):
    """Request model for revoking GitHub access"""
    access_token: str = Field(..., description="GitHub access token to revoke")

@router.post("/github/revoke-grant")
async def revoke_github_auth(request: GitHubRevokeRequest):
    """
    Revoke GitHub OAuth application grant from GitHub's side.
    This removes the app's access to the user's GitHub account.
    
    Docs: https://docs.github.com/en/rest/reference/oauth-authorizations?apiVersion=2022-11-28
    """
    try:
        access_token = request.access_token
        if not access_token or access_token.strip() == '':
            raise ValueError("Access token is required")
        
        logger.info(f"🔑 Attempting to revoke GitHub token (first 10 chars: {access_token[:10]}...)")
        
        # Get GitHub Client ID and Client Secret from environment
        github_client_id = os.environ.get('GITHUB_CLIENT_ID')
        github_client_secret = os.environ.get('GITHUB_CLIENT_SECRET')
        
        if not github_client_id:
            logger.warning("⚠️  SUPABASE_GITHUB_CLIENT_ID not set")
            return {
                "status": "error",
                "message": "GitHub Client ID not configured on server",
                "revoked": False,
                "error": "Missing configuration"
            }
        
        if not github_client_secret:
            logger.warning("⚠️  SUPABASE_GITHUB_CLIENT_SECRET not set - using token-based revocation")
        
        async with httpx.AsyncClient(timeout=10.0) as client:
            # ========================================================================
            # METHOD 1: Use Client Credentials (Most Reliable)
            # ========================================================================
            if github_client_secret:
                logger.info("📡 Method 1: Using client credentials to revoke...")
                
                # Get list of grants (authorizations) for the app
                list_url = "https://api.github.com/user/authorizations"
                list_headers = {
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {access_token}",
                    "X-GitHub-Api-Version": "2022-11-28"
                }
                
                try:
                    list_response = await client.get(list_url, headers=list_headers)
                    if list_response.status_code == 200:
                        authorizations = list_response.json() or []
                        logger.info(f"📋 Found {len(authorizations)} authorizations")
                        
                        # Find and revoke our app's authorization
                        for auth in authorizations:
                            if auth.get('app', {}).get('client_id') == github_client_id:
                                auth_id = auth.get('id')
                                logger.info(f"🎯 Found our app authorization: {auth_id}")
                                
                                # Revoke this specific authorization
                                revoke_url = f"https://api.github.com/authorizations/{auth_id}"
                                revoke_response = await client.delete(
                                    revoke_url,
                                    headers=list_headers
                                )
                                
                                if revoke_response.status_code in [204, 200]:
                                    logger.info("✅ GitHub authorization successfully revoked")
                                    return {
                                        "status": "success",
                                        "message": "GitHub access successfully revoked",
                                        "revoked": True
                                    }
                                else:
                                    logger.warning(f"⚠️  Revoke failed: {revoke_response.status_code} - {revoke_response.text}")
                                    break
                except Exception as e:
                    logger.warning(f"⚠️  Method 1 failed: {e}")
            
            # ========================================================================
            # METHOD 2: Revoke via Applications Endpoint (Fallback)
            # ========================================================================
            logger.info("📡 Method 2: Using applications endpoint...")
            import base64
            auth_str = f"{github_client_id}:{github_client_secret}" if github_client_secret else ""
            auth_b64 = base64.b64encode(auth_str.encode()).decode() if auth_str else ""
            
            revoke_url = f"https://api.github.com/applications/{github_client_id}/token"
            
            revoke_headers = {
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28"
            }
            
            revoke_body = {"access_token": access_token}
            
            if auth_b64:
                revoke_headers["Authorization"] = f"Basic {auth_b64}"
            
            logger.info(f"🔗 Calling: {revoke_url}")
            try:
                # Use request() method with json parameter (supports all HTTP methods)
                response = await client.request(
                    'DELETE',
                    revoke_url,
                    headers=revoke_headers,
                    json=revoke_body
                )
                
                logger.info(f"✅ GitHub API response: {response.status_code}")
                
                if response.status_code in [204, 200]:
                    logger.info("✅ GitHub token successfully revoked via applications endpoint")
                    return {
                        "status": "success",
                        "message": "GitHub access successfully revoked",
                        "revoked": True
                    }
                else:
                    logger.warning(f"⚠️  Applications endpoint returned: {response.status_code}")
                    logger.debug(f"Response: {response.text}")
            except Exception as e:
                logger.error(f"❌ Applications endpoint error: {e}")
        
        logger.warning("⚠️  All revocation methods failed or not configured")
        return {
            "status": "partial",
            "message": "Revocation attempted but may have failed. Check GitHub Settings → Applications to verify.",
            "revoked": True
        }
        
    except ValueError as e:
        logger.error(f"Revoke validation error: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"GitHub revoke failed: {e}", exc_info=True)
        # Don't fail the disconnection process - it's non-critical
        return {
            "status": "error",
            "message": "Could not revoke GitHub access, but other cleanup should proceed",
            "revoked": False,
            "error": str(e)
        }

# ============================================================================
# HIRING WORKFLOW ENDPOINTS
# ============================================================================

@router.post("/match/{match_id}/schedule-interview")
async def schedule_interview_endpoint(match_id: str, payload: ScheduleInterviewRequest, background_tasks: BackgroundTasks):
    """Client schedules an interview with a candidate"""
    db = SupabaseClient()
    try:
        # Fetch match info for emails
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(title, profiles_clients(first_name, company_name)), profiles_candidate(email, first_name)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")
        
        m_data = match_query.data
        
        # 1. Update the database with the new status, time, and notes
        db.client.from_("job_candidates").update({
            "developer_status": "interview_scheduled",
            "client_action": "interview_requested",
            "hire_status": "interview_scheduled",
            "interview_scheduled_at": payload.interview_date,
            "interview_notes": payload.notes,
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        # 2. Setup Background Email Task
        def send_interview_emails():
            try:
                cand_email = m_data.get("profiles_candidate", {}).get("email")
                cand_name = m_data.get("profiles_candidate", {}).get("first_name") or "Developer"
                job_title = m_data.get("jobs", {}).get("title", "a project")
                client_prof = m_data.get("jobs", {}).get("profiles_clients", {})
                
                # Handle potential list if one-to-many relationship
                if isinstance(client_prof, list) and len(client_prof) > 0:
                    client_prof = client_prof[0]
                    
                client_name = client_prof.get("company_name") or client_prof.get("first_name") or "A Client"
                
                # Candidate Email
                cand_subject = f"📅 Interview Scheduled: {job_title}"
                cand_plain = f"Hi {cand_name},\n\n{client_name} has scheduled an interview for the project '{job_title}'.\n\nDate/Time: {payload.interview_date}\nNotes: {payload.notes or 'None'}\n\nPlease check your dashboard to prepare.\n\nBest,\nVetrics Team"
                cand_html = f"<p>Hi {cand_name},</p><p><strong>{client_name}</strong> has scheduled an interview for the project '<strong>{job_title}</strong>'.</p><p><strong>Date/Time:</strong> {payload.interview_date}<br/><strong>Notes:</strong> {payload.notes or 'None'}</p><p><a href='{email_service.frontend_url}/dashboard/developer/auto-matches'>View Details in Dashboard</a></p>"
                
                if cand_email:
                    email_service._send_email(cand_email, cand_subject, cand_plain, cand_html)
                    
                # Admin Email
                admin_to = getattr(email_service, 'admin_email', 'admin@vetrics.io')
                if admin_to:
                    admin_subject = f"📅 Interview Scheduled for {job_title}"
                    admin_plain = f"Admin,\n\n{client_name} scheduled an interview with {cand_email} for '{job_title}'.\n\nDate: {payload.interview_date}\nNotes: {payload.notes or 'None'}\n\nBest,\nVetrics"
                    email_service._send_email(admin_to, admin_subject, admin_plain)
            except Exception as email_err:
                logger.error(f"Failed to send interview emails: {email_err}")

        # Dispatch emails asynchronously
        background_tasks.add_task(send_interview_emails)
        
        return {"status": "success", "message": "Interview scheduled"}
    except Exception as e:
        logger.error(f"Failed to schedule interview: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/match/{match_id}/direct-hire")
async def direct_hire_endpoint(match_id: str, background_tasks: BackgroundTasks):
    """Client sends a direct hire offer to a candidate. This sends an offer that the candidate must accept."""
    db = SupabaseClient()
    try:
        # 1. Fetch match and job info
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(company_name, first_name)), profiles_candidate(email, first_name)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")
            
        m_data = match_query.data
        
        # 2. Update candidate status to 'offer_made'
        db.client.from_("job_candidates").update({
            "developer_status": "offer_made",
            "hire_status": "offer_made",
            "client_action": "direct_hire",
            "client_action_at": "now()",
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        # 3. Trigger Notifications
        def _send_offer_emails():
            try:
                cand_email = m_data.get("profiles_candidate", {}).get("email")
                cand_name = m_data.get("profiles_candidate", {}).get("first_name") or "Developer"
                job_title = m_data.get("jobs", {}).get("title", "Project")
                client_info = m_data.get("jobs", {}).get("profiles_clients", {})
                if isinstance(client_info, list): client_info = client_info[0]
                client_name = client_info.get("company_name") or client_info.get("first_name") or "A Client"
                
                if cand_email:
                    email_service.send_offer_notification(cand_email, cand_name, job_title, client_name)
            except Exception as e:
                logger.error(f"Failed to send offer emails: {e}")

        background_tasks.add_task(_send_offer_emails)
        
        return {"status": "success", "message": "Hire offer sent to candidate"}
    except Exception as e:
        logger.error(f"Failed to finalize hire: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/offer/{match_id}/respond")
async def respond_to_offer_endpoint(match_id: str, payload: OfferResponseRequest, background_tasks: BackgroundTasks):
    """Developer accepts or declines an interview/hire offer"""
    db = SupabaseClient()
    try:
        response_status = payload.response # 'accepted' or 'declined'
        
        # 1. Fetch current data to see WHAT the candidate is responding to
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(email, first_name, company_name)), profiles_candidate(first_name, last_name, email)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")
        
        m_data = match_query.data
        client_action = m_data.get("client_action") # 'interview_requested' or 'direct_hire'
        cand_name = f"{m_data.get('profiles_candidate', {}).get('first_name', '')} {m_data.get('profiles_candidate', {}).get('last_name', '')}".strip()
        job_title = m_data.get("jobs", {}).get("title", "Project")

        # 2. Determine NEW statuses based on the specific action
        new_hire_status = response_status # 'accepted' or 'declined'
        new_dev_status = m_data.get("developer_status")

        if response_status == "accepted":
            if client_action == "direct_hire":
                # Finalizing a hire
                new_dev_status = "hired"
                new_hire_status = "hired"
            else:
                # Confirming an interview - KEEP status as interview_scheduled
                new_dev_status = "interview_scheduled"
                new_hire_status = "accepted"
        else:
            # Candidate declined the invitation or offer
            new_dev_status = "rejected"
            new_hire_status = "declined"

        # 3. Update Database
        db.client.from_("job_candidates").update({
            "candidate_response": response_status,
            "candidate_response_at": "now()",
            "developer_status": new_dev_status,
            "hire_status": new_hire_status,
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        # 3.5 Finalize Job if accepted direct hire
        if response_status == "accepted" and client_action == "direct_hire":
            job_id = m_data.get("jobs", {}).get("id")
            if job_id:
                db.client.from_("jobs").update({
                    "status": "closed",
                    "updated_at": "now()"
                }).eq("id", job_id).execute()
        
        # 4. Notification Task
        def send_notifications():
            try:
                client_info = m_data.get("jobs", {}).get("profiles_clients", {})
                if isinstance(client_info, list): client_info = client_info[0]
                client_email = client_info.get("email")
                
                action_label = "Job Offer" if client_action == "direct_hire" else "Interview Invitation"

                # Email to Client
                if client_email:
                    subject = f"✅ {action_label} {response_status.capitalize()}: {cand_name}"
                    html = f"<h3>Status Update</h3><p><strong>{cand_name}</strong> has <strong>{response_status}</strong> your {action_label} for <strong>{job_title}</strong>.</p>"
                    email_service._send_email(client_email, subject, html, html)

                # Email to Admin
                admin_email = getattr(email_service, 'admin_email', 'admin@vetrics.io')
                admin_subject = f"📢 Admin Alert: {action_label} {response_status.capitalize()}"
                admin_html = f"<p>Candidate <strong>{cand_name}</strong> has <strong>{response_status}</strong> the {action_label} for <strong>{job_title}</strong>.</p>"
                email_service._send_email(admin_email, admin_subject, admin_html, admin_html)

            except Exception as e:
                logger.error(f"Notification error: {e}")

        background_tasks.add_task(send_notifications)
        
        return {"status": "success", "message": f"Response {response_status} recorded"}
    except Exception as e:
        logger.error(f"Failed to respond to offer: {e}")
        raise HTTPException(status_code=500, detail=str(e))