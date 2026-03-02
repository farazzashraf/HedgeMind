import os
import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from typing import List, Optional, Dict, Any
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class EmailService:
    def __init__(self):
        self.admin_email = os.getenv("ADMIN_EMAIL", "admin@vetrics.io")
        self.enabled = os.getenv("EMAIL_ENABLED", "false").lower() == "true"
        
        # SMTP Configuration
        self.smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        self.smtp_port = int(os.getenv("SMTP_PORT", "587"))
        self.smtp_username = os.getenv("SMTP_USERNAME")
        self.smtp_password = os.getenv("SMTP_PASSWORD")
        self.smtp_use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"
        self.from_email = os.getenv("SMTP_FROM_EMAIL", self.smtp_username or "noreply@vetrics.io")
        self.from_name = os.getenv("SMTP_FROM_NAME", "Vetrics AI")
        self.frontend_url = os.getenv("FRONTEND_URL", "http://localhost:3000")
        
        # Validate configuration
        if self.enabled and not self.smtp_username:
            logger.warning("⚠️ EMAIL_ENABLED=true but SMTP_USERNAME not set. Emails will be logged only.")
            self.enabled = False
        
        if self.enabled:
            logger.info(f"✅ Email service initialized: {self.smtp_host}:{self.smtp_port}")
        else:
            logger.info("📧 Email service in LOG-ONLY mode (EMAIL_ENABLED=false)")

    def send_admin_match_notification(self, job_title: str, candidate_count: int, matches: List[Dict[str, Any]]):
        """
        Notify admin that new AI matches have been found for a job post.
        """
        subject = f"🚀 New AI Matches for: {job_title}"
        
        # Build HTML match list (include a review link if match_id present)
        match_rows = ""
        for m in matches:
            mid = m.get('match_id') or m.get('id') or ''
            review_link = f"{self.frontend_url}/dashboard/admin?match_id={mid}" if mid else f"{self.frontend_url}/dashboard/admin"
            short_id = (m.get('candidate_id') or '')[:8]
            match_rows += f"""
            <tr>
                <td style=\"padding: 8px; border: 1px solid #ddd;\">{short_id}...</td>
                <td style=\"padding: 8px; border: 1px solid #ddd; font-weight: bold; color: #2563eb;\">{m.get('match_score')}%</td>
                <td style=\"padding: 8px; border: 1px solid #ddd;\"><a href=\"{review_link}\" style=\"color: #2563eb; text-decoration: none;\">Review</a></td>
            </tr>
            """
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; border-radius: 8px 8px 0 0; }}
                .content {{ background: #f9fafb; padding: 30px; border-radius: 0 0 8px 8px; }}
                .table {{ width: 100%; border-collapse: collapse; margin: 20px 0; background: white; }}
                .cta {{ display: inline-block; background: #2563eb; color: white; padding: 12px 24px; text-decoration: none; border-radius: 6px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🚀 New AI Matches Found</h1>
                </div>
                <div class="content">
                    <p>Hello Admin,</p>
                    
                    <p>The AI Auto-Matching pipeline has found <strong>{candidate_count} potential matches</strong> for:</p>
                    <p style="font-size: 18px; color: #2563eb; font-weight: bold;">"{job_title}"</p>
                    
                    <h3>Match Summary:</h3>
                    <table class="table">
                        <thead>
                            <tr style="background: #f3f4f6;">
                                <th style="padding: 12px; text-align: left; border: 1px solid #ddd;">Candidate ID</th>
                                <th style="padding: 12px; text-align: left; border: 1px solid #ddd;">Match Score</th>
                                <th style="padding: 12px; text-align: left; border: 1px solid #ddd;">Review</th>
                            </tr>
                        </thead>
                        <tbody>
                            {match_rows}
                        </tbody>
                    </table>
                    
                    <p>Please log in to the admin dashboard to review and approve these matches.</p>
                    <p>Once approved, candidates will be notified and the project will appear in their dashboards.</p>
                    
                    <a href="{self.frontend_url}/dashboard/admin" class="cta">Review Matches →</a>
                    
                    <p style="margin-top: 30px; color: #6b7280; font-size: 14px;">
                        Best,<br>
                        <strong>Vetrics AI Engine</strong>
                    </p>
                </div>
            </div>
        </body>
        </html>
        """
        
        # Plain-text version with review links
        lines = []
        for m in matches:
            mid = m.get('match_id') or m.get('id') or ''
            review_link = f"{self.frontend_url}/dashboard/admin?match_id={mid}" if mid else f"{self.frontend_url}/dashboard/admin"
            lines.append(f"- {m.get('candidate_id')} (Score: {m.get('match_score')}%) — Review: {review_link}")

        plain_body = f"""
    Hello Admin,

    The AI Auto-Matching pipeline has found {candidate_count} potential matches for the new project: "{job_title}".

    Match Summary:
    {chr(10).join(lines)}

    Review matches here: {self.frontend_url}/dashboard/admin

    Once approved, the candidates will be notified and the project will appear in their dashboard.

    Best,
    Vetrics AI Engine
        """
        
        self._send_email(self.admin_email, subject, plain_body, html_body)

    def send_candidate_match_notification(self, candidate_email: str, job_title: str, match_score: int):
        """
        Notify candidate that they have been matched with a new project.
        """
        subject = f"✨ You've been matched with a new project: {job_title}"
        
        html_body = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; border-radius: 8px 8px 0 0; }}
                .content {{ background: #f9fafb; padding: 30px; border-radius: 0 0 8px 8px; }}
                .score-badge {{ display: inline-block; background: #10b981; color: white; padding: 8px 16px; border-radius: 20px; font-weight: bold; font-size: 18px; }}
                .cta {{ display: inline-block; background: #2563eb; color: white; padding: 12px 24px; text-decoration: none; border-radius: 6px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>✨ New Project Match!</h1>
                </div>
                <div class="content">
                    <p>Hi there,</p>
                    
                    <p>Great news! Our AI has matched your profile with a new project:</p>
                    <h2 style="color: #2563eb; margin: 20px 0;">"{job_title}"</h2>
                    
                    <p>Your match intensity score: <span class="score-badge">{match_score}%</span></p>
                    
                    <p>This project aligns well with your skills and experience. We recommend reviewing the details and expressing interest if it fits your goals.</p>
                    
                    <a href="https://vetrics.io/dashboard/matches" class="cta">View Project Details →</a>
                    
                    <p style="margin-top: 30px; color: #6b7280; font-size: 14px;">
                        Best,<br>
                        <strong>The Vetrics Team</strong>
                    </p>
                </div>
            </div>
        </body>
        </html>
        """
        
        plain_body = f"""
Hi there,

Great news! Our AI has matched your profile with a new project: "{job_title}".
Your match intensity score is {match_score}%.

Log in to your Vetrics dashboard to view the project details and express interest.

Best,
The Vetrics Team
        """
        
        self._send_email(candidate_email, subject, plain_body, html_body)

    def send_offer_notification(self, candidate_email: str, candidate_name: str, job_title: str, client_name: str):
        """Notify freelancer that they've received a job offer."""
        subject = f"🎉 New Job Offer: {job_title}"
        plain_body = f"Hi {candidate_name},\n\nGood news! {client_name} has sent you a direct job offer for '{job_title}'.\n\nPlease log in to your dashboard to review and respond to the offer.\n\nBest regards,\nVetrics Team"
        html_body = f"<h3>Hi {candidate_name},</h3><p>Good news! <strong>{client_name}</strong> has sent you a direct job offer for <strong>'{job_title}'</strong>.</p><p>Please log in to your dashboard to review and respond to the offer.</p>"
        self._send_email(candidate_email, subject, plain_body, html_body)

    def send_hired_notification(self, candidate_email: str, candidate_name: str, job_title: str, client_name: str):
        """
        Notify candidate that they have been HIRED for a project.
        Also notify the admin.
        """
        # 1. Candidate Notification
        subject_cand = f"🎊 Congratulations! You've been hired for {job_title}"
        html_cand = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; padding: 30px; text-align: center; border-radius: 8px 8px 0 0; }}
                .content {{ background: #f9fafb; padding: 30px; border-radius: 0 0 8px 8px; }}
                .cta {{ display: inline-block; background: #059669; color: white; padding: 12px 24px; text-decoration: none; border-radius: 6px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🎊 You're Hired!</h1>
                </div>
                <div class="content">
                    <p>Hi {candidate_name},</p>
                    <p>Incredible news! <strong>{client_name}</strong> has officially hired you for the project:</p>
                    <h2 style="color: #059669; margin: 20px 0;">"{job_title}"</h2>
                    <p>This is a major milestone. You can now access the project details and start collaborating with the client.</p>
                    <a href="{self.frontend_url}/dashboard/developer/my-jobs" class="cta">Go to My Jobs →</a>
                    <p style="margin-top: 30px; color: #6b7280; font-size: 14px;">
                        Best,<br>
                        <strong>The Vetrics Team</strong>
                    </p>
                </div>
            </div>
        </body>
        </html>
        """
        plain_cand = f"Hi {candidate_name},\n\nCongratulations! {client_name} has officially hired you for the project '{job_title}'.\n\nLogin to your dashboard to get started: {self.frontend_url}/dashboard/developer/my-jobs\n\nBest,\nThe Vetrics Team"
        
        self._send_email(candidate_email, subject_cand, plain_cand, html_cand)

        # 2. Admin Notification
        admin_subject = f"📢 NEW HIRE: {candidate_name} for {job_title}"
        admin_plain = f"Admin,\n\n{candidate_name} has been hired by {client_name} for the project '{job_title}'.\n\nView details: {self.frontend_url}/dashboard/admin"
        
        if self.admin_email:
            self._send_email(self.admin_email, admin_subject, admin_plain)

    def _send_email(self, to_email: str, subject: str, plain_body: str, html_body: Optional[str] = None):
        """
        Internal method to handle the actual email sending via SMTP.
        Falls back to logging if SMTP is disabled or fails.
        """
        # Always log (useful for debugging)
        logger.info(f"📧 Sending email to: {to_email}")
        logger.info(f"   Subject: {subject}")
        
        if not self.enabled:
            logger.info(f"   Body (first 200 chars): {plain_body[:200]}...")
            logger.info("   ⚠️ Email not sent (EMAIL_ENABLED=false)")
            return
        
        if not self.smtp_username or not self.smtp_password:
            logger.warning(f"   ⚠️ SMTP credentials missing. Email logged only.")
            return
        
        try:
            # Create message
            msg = MIMEMultipart('alternative')
            msg['Subject'] = subject
            msg['From'] = f"{self.from_name} <{self.from_email}>"
            msg['To'] = to_email
            
            # Attach plain text version
            msg.attach(MIMEText(plain_body, 'plain'))
            
            # Attach HTML version if provided
            if html_body:
                msg.attach(MIMEText(html_body, 'html'))
            
            # Connect to SMTP server
            if self.smtp_use_tls:
                server = smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=10)
                server.starttls()  # Upgrade to secure connection
            else:
                server = smtplib.SMTP_SSL(self.smtp_host, self.smtp_port, timeout=10)
            
            # Login
            server.login(self.smtp_username, self.smtp_password)
            
            # Send email
            server.send_message(msg)
            server.quit()
            
            logger.info(f"   ✅ Email sent successfully via {self.smtp_host}")
            
        except smtplib.SMTPAuthenticationError:
            logger.error("   ❌ SMTP Authentication failed. Check SMTP_USERNAME and SMTP_PASSWORD.")
        except smtplib.SMTPException as e:
            logger.error(f"   ❌ SMTP error: {e}")
        except Exception as e:
            logger.error(f"   ❌ Unexpected error sending email: {e}")

# Singleton instance
email_service = EmailService()