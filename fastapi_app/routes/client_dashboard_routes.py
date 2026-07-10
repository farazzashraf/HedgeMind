import logging
from fastapi import APIRouter, HTTPException
from database.supabase_client import SupabaseClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])
matching_router = APIRouter(prefix="/api/matching", tags=["matching"])

# ============================================================================
# CLIENT DASHBOARD ROUTES
# ============================================================================

@router.get("/matches/pending")
async def get_pending_matches():
    """Fetch all matches pending approval. Uses Backend Service Key to bypass RLS."""
    db = SupabaseClient()
    try:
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
    """Fetch ALL matches regardless of their status (for Admin Dashboard)."""
    db = SupabaseClient()
    try:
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

# ============================================================================
# DEVELOPER DASHBOARD ROUTES
# ============================================================================

@matching_router.get("/candidate/{candidate_id}/applications")
async def get_candidate_applications(candidate_id: str):
    """Fetch all active applications/matches for a candidate's 'My Jobs' page."""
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
    """Fetch auto-matches for a specific candidate."""
    db = SupabaseClient()
    max_retries = 3
    import time
    
    for attempt in range(max_retries):
        try:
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
    """Fetch the public job board for a candidate."""
    db = SupabaseClient()
    try:
        cand_res = db.client.from_("candidates").select("vetted_score, domains").eq("id", candidate_id).maybe_single().execute()
        candidate = getattr(cand_res, 'data', None) or {}

        jc_res = db.client.from_("job_candidates").select("id, job_id, hire_status, developer_status, client_action").eq("candidate_id", candidate_id).execute()
        jc_list = getattr(jc_res, 'data', None) or []
        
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

        jobs_res = db.client.from_("jobs").select(
            "*, profiles_clients(id, company_name, first_name, last_name)"
        ).eq("status", "open").eq("is_deleted", False).order("created_at", desc=True).execute()
        
        jobs = getattr(jobs_res, 'data', None) or []
        
        final_jobs = []
        for j in jobs:
            j_id = j['id']
            match_info = jc_map.get(j_id, {})
            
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
    """Fetch active (hired) projects for a candidate."""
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
