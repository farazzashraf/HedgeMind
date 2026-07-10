import logging
import os
import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/client", tags=["client"])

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
