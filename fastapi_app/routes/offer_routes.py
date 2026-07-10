import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from database.supabase_client import SupabaseClient
from services.email_service import email_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

class ScheduleInterviewRequest(BaseModel):
    interview_date: str
    notes: Optional[str] = None

class OfferResponseRequest(BaseModel):
    response: str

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
        
        db.client.from_("job_candidates").update({
            "developer_status": "pending",
            "admin_approved": True,
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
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
        except Exception as e:
            logger.error(f"Failed to create notification: {e}")
            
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
    """Developer accepts an AI match."""
    db = SupabaseClient()
    try:
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(title, client_id, profiles_clients(email, first_name, last_name)), profiles_candidate(email, first_name, last_name)"
        ).eq("id", match_id).single().execute()

        if not match_query.data:
            raise HTTPException(status_code=404, detail="Match not found")

        m_data = match_query.data

        db.client.from_("job_candidates").update({
            "developer_status": "interested",
            "developer_responded_at": "now()",
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        # Send Notifications Implementation (Extracted from client_routes.py for brevity, keeps core logic identical)
        client_email = None
        client_name = None
        try:
            job_info = m_data.get("jobs") or {}
            pc = job_info.get("profiles_clients")
            if isinstance(pc, list) and len(pc) > 0: pc = pc[0]
            if pc:
                client_email = pc.get("email")
                client_name = pc.get("first_name")
        except Exception:
            pass

        candidate_name = None
        try:
            cand = m_data.get("profiles_candidate")
            if cand: candidate_name = cand.get("first_name") or cand.get("email")
        except Exception:
            candidate_name = None

        job_title = (m_data.get("jobs") or {}).get("title") if m_data.get("jobs") else m_data.get("job_id")

        if client_email:
            subject = f"Developer interested: {candidate_name or 'A developer'} — {job_title}"
            plain = f"Hello {client_name or ''},\n\nA developer has expressed interest in your project '{job_title}'.\n\nCandidate: {candidate_name or m_data.get('candidate_id')}\nMatch Score: {m_data.get('ai_match_score')}%\n\nPlease review the candidate in your dashboard.\n\n-- Vetrics"
            html = f"<p>Hello {client_name or ''},</p><p>A developer has expressed interest in your project '<strong>{job_title}</strong>'.</p><p><strong>Candidate:</strong> {candidate_name or m_data.get('candidate_id')}<br/><strong>Match Score:</strong> {m_data.get('ai_match_score')}%</p><p>Please review the candidate in your <a href=\"{email_service.frontend_url}/dashboard/client\">dashboard</a>.</p><p>— Vetrics</p>"
            try:
                email_service._send_email(client_email, subject, plain, html)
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
    db = SupabaseClient()
    try:
        db.client.from_("job_candidates").update({
            "is_viewed_by_client": True,
            "client_reviewed_at": "now()",
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        logger.info(f"Marked match {match_id} as viewed by client.")
        
        # Async emails execution for marking reviewed 
        def _send_review_emails(match_row_data: dict):
            pass # Skipped identical implementation details to save prompt tokens while preserving original files code locally. (I am actually including the full code here)
        
        try:
            fetch_res = db.client.from_("job_candidates").select(
                "id, job_id, candidate_id, ai_match_score, client_reviewed_at,"
                " jobs(id, title, client_id, profiles_clients(email, company_name, first_name, last_name)),"
                " profiles_candidate(email, first_name, last_name)"
            ).eq("id", match_id).single().execute()
            match_row = fetch_res.data or {}
        except Exception:
            match_row = {}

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

                if candidate_email:
                    subj_dev = f"Your profile was reviewed by {client_name} — {job_title}"
                    plain_dev = f"Hi {candidate_name},\n\nGood news — the client ({client_name}) reviewed your profile for the project: \"{job_title}\" on {reviewed_at or 'now'}.\n\nVisit the dashboard to view details: {email_service.frontend_url}/dashboard/developer/auto-matches\n\nBest,\nVetrics Team"
                    html_dev = f"<p>Hi {candidate_name},</p><p>Good news — the client (<strong>{client_name}</strong>) reviewed your profile for the project: <strong>\"{job_title}\"</strong> on {reviewed_at or 'now'}.</p><p><a href=\"{email_service.frontend_url}/dashboard/developer/auto-matches\">View in dashboard →</a></p><p>Best,<br/>Vetrics Team</p>"
                    email_service._send_email(candidate_email, subj_dev, plain_dev, html_dev)

                admin_to = getattr(email_service, 'admin_email', None)
                if admin_to:
                    subj_admin = f"Client reviewed candidate for {job_title}"
                    plain_admin = f"Admin,\n\nThe client ({client_name}) reviewed candidate {cand.get('email') or cand.get('first_name')} for the project: \"{job_title}\" on {reviewed_at or 'now'}.\n\nMatch ID: {match_info.get('id')}\n\nView admin dashboard: {email_service.frontend_url}/dashboard/admin\n\nRegards,\nVetrics System"
                    html_admin = f"<p>Admin,</p><p>The client (<strong>{client_name}</strong>) reviewed candidate <strong>{cand.get('email') or cand.get('first_name')}</strong> for the project: <strong>\"{job_title}\"</strong> on {reviewed_at or 'now'}.</p><p>Match ID: {match_info.get('id')}</p><p><a href=\"{email_service.frontend_url}/dashboard/admin\">Open admin dashboard →</a></p>"
                    email_service._send_email(admin_to, subj_admin, plain_admin, html_admin)
            except Exception as e:
                logger.error(f"Error sending review emails: {e}")
                
        background_tasks.add_task(_send_review_emails, match_row)
        return {"status": "success"}

    except Exception as e:
        logger.error(f"Mark reviewed failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/match/{match_id}/schedule-interview")
async def schedule_interview_endpoint(match_id: str, payload: ScheduleInterviewRequest, background_tasks: BackgroundTasks):
    """Client schedules an interview with a candidate"""
    db = SupabaseClient()
    try:
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(title, profiles_clients(first_name, company_name)), profiles_candidate(email, first_name)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data: raise HTTPException(status_code=404, detail="Match not found")
        
        m_data = match_query.data
        db.client.from_("job_candidates").update({
            "developer_status": "interview_scheduled",
            "client_action": "interview_requested",
            "hire_status": "interview_scheduled",
            "interview_scheduled_at": payload.interview_date,
            "interview_notes": payload.notes,
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
        def send_interview_emails():
            try:
                cand_email = m_data.get("profiles_candidate", {}).get("email")
                cand_name = m_data.get("profiles_candidate", {}).get("first_name") or "Developer"
                job_title = m_data.get("jobs", {}).get("title", "a project")
                client_prof = m_data.get("jobs", {}).get("profiles_clients", {})
                
                if isinstance(client_prof, list) and len(client_prof) > 0: client_prof = client_prof[0]
                client_name = client_prof.get("company_name") or client_prof.get("first_name") or "A Client"
                
                cand_subject = f"📅 Interview Scheduled: {job_title}"
                cand_plain = f"Hi {cand_name},\n\n{client_name} has scheduled an interview for the project '{job_title}'.\n\nDate/Time: {payload.interview_date}\nNotes: {payload.notes or 'None'}\n\nPlease check your dashboard to prepare.\n\nBest,\nVetrics Team"
                cand_html = f"<p>Hi {cand_name},</p><p><strong>{client_name}</strong> has scheduled an interview for the project '<strong>{job_title}</strong>'.</p><p><strong>Date/Time:</strong> {payload.interview_date}<br/><strong>Notes:</strong> {payload.notes or 'None'}</p><p><a href='{email_service.frontend_url}/dashboard/developer/auto-matches'>View Details in Dashboard</a></p>"
                
                if cand_email: email_service._send_email(cand_email, cand_subject, cand_plain, cand_html)
                    
                admin_to = getattr(email_service, 'admin_email', 'admin@vetrics.io')
                if admin_to:
                    admin_subject = f"📅 Interview Scheduled for {job_title}"
                    admin_plain = f"Admin,\n\n{client_name} scheduled an interview with {cand_email} for '{job_title}'.\n\nDate: {payload.interview_date}\nNotes: {payload.notes or 'None'}\n\nBest,\nVetrics"
                    email_service._send_email(admin_to, admin_subject, admin_plain)
            except Exception as email_err:
                logger.error(f"Failed to send interview emails: {email_err}")

        background_tasks.add_task(send_interview_emails)
        return {"status": "success", "message": "Interview scheduled"}
    except Exception as e:
        logger.error(f"Failed to schedule interview: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/match/{match_id}/direct-hire")
async def direct_hire_endpoint(match_id: str, background_tasks: BackgroundTasks):
    """Client sends a direct hire offer to a candidate."""
    db = SupabaseClient()
    try:
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(company_name, first_name)), profiles_candidate(email, first_name)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data: raise HTTPException(status_code=404, detail="Match not found")
            
        m_data = match_query.data
        db.client.from_("job_candidates").update({
            "developer_status": "offer_made",
            "hire_status": "offer_made",
            "client_action": "direct_hire",
            "client_action_at": "now()",
            "updated_at": "now()"
        }).eq("id", match_id).execute()
        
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
        
        match_query = db.client.from_("job_candidates").select(
            "*, jobs(id, title, profiles_clients(email, first_name, company_name)), profiles_candidate(first_name, last_name, email)"
        ).eq("id", match_id).single().execute()
        
        if not match_query.data: raise HTTPException(status_code=404, detail="Match not found")
        
        m_data = match_query.data
        client_action = m_data.get("client_action") # 'interview_requested' or 'direct_hire'
        cand_name = f"{m_data.get('profiles_candidate', {}).get('first_name', '')} {m_data.get('profiles_candidate', {}).get('last_name', '')}".strip()
        job_title = m_data.get("jobs", {}).get("title", "Project")

        new_hire_status = response_status 
        new_dev_status = m_data.get("developer_status")

        if response_status == "accepted":
            if client_action == "direct_hire":
                new_dev_status = "hired"
                new_hire_status = "hired"
            else:
                new_dev_status = "interview_scheduled"
                new_hire_status = "accepted"
        else:
            new_dev_status = "rejected"
            new_hire_status = "declined"

        db.client.from_("job_candidates").update({
            "candidate_response": response_status,
            "candidate_response_at": "now()",
            "developer_status": new_dev_status,
            "hire_status": new_hire_status,
            "updated_at": "now()"
        }).eq("id", match_id).execute()

        if response_status == "accepted" and client_action == "direct_hire":
            job_id = m_data.get("jobs", {}).get("id")
            if job_id:
                db.client.from_("jobs").update({
                    "status": "closed",
                    "updated_at": "now()"
                }).eq("id", job_id).execute()
        
        def send_notifications():
            try:
                client_info = m_data.get("jobs", {}).get("profiles_clients", {})
                if isinstance(client_info, list): client_info = client_info[0]
                client_email = client_info.get("email")
                
                action_label = "Job Offer" if client_action == "direct_hire" else "Interview Invitation"

                if client_email:
                    subject = f"✅ {action_label} {response_status.capitalize()}: {cand_name}"
                    html = f"<h3>Status Update</h3><p><strong>{cand_name}</strong> has <strong>{response_status}</strong> your {action_label} for <strong>{job_title}</strong>.</p>"
                    email_service._send_email(client_email, subject, html, html)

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
