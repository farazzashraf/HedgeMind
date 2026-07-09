from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
import logging
from database import get_supabase_client, get_qdrant_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/developer", tags=["developer"])

class ProfileUpdateRequest(BaseModel):
    user_id: str
    hourly_rate: Optional[float] = None
    is_available: Optional[bool] = None
    availability_status: Optional[str] = None # e.g. "Full-time", "Part-time"
    designation: Optional[str] = None
    location: Optional[str] = None

@router.post("/profile")
async def update_developer_profile(request: ProfileUpdateRequest):
    """
    Update developer profile in Supabase and sync metadata to Qdrant.
    This ensures that "dealbreaker" filters (rate, availability) are 
    immediately reflected in AI matchmaking.
    """
    try:
        supabase = get_supabase_client()
        qdrant = get_qdrant_client()
        
        # 1. Update profiles_candidate table in Supabase
        profile_data = {}
        if request.hourly_rate is not None: profile_data["hourly_rate"] = request.hourly_rate
        if request.is_available is not None: profile_data["is_available"] = request.is_available
        if request.availability_status is not None: profile_data["availability"] = request.availability_status
        if request.designation is not None: profile_data["designation"] = request.designation
        if request.location is not None: profile_data["location"] = request.location
        
        if not profile_data:
            return {"message": "No fields to update"}
            
        # Supabase update for profile
        logger.info(f"Targeting profile update for user {request.user_id} with data {profile_data}")
        profile_update = supabase.client.from_('profiles_candidate').update(profile_data).eq('id', request.user_id).execute()
        
        # 2. Update candidates table (estimated_hourly_rate and is_available) for consistency
        candidate_data = {}
        if request.hourly_rate is not None: candidate_data["estimated_hourly_rate"] = request.hourly_rate
        if request.is_available is not None: candidate_data["is_available"] = request.is_available
        
        if candidate_data:
            logger.info(f"Targeting candidate table update for user {request.user_id} with data {candidate_data}")
            supabase.client.from_('candidates').update(candidate_data).eq('id', request.user_id).execute()
        
        # 3. Sync to Qdrant Metadata
        # We only sync the "dealbreaker" fields to Qdrant payload for filtering
        qdrant_metadata = {}
        if request.hourly_rate is not None: qdrant_metadata["estimated_hourly_rate"] = request.hourly_rate
        if request.is_available is not None: qdrant_metadata["is_available"] = request.is_available
        
        if qdrant_metadata:
            qdrant.update_candidate_metadata(request.user_id, qdrant_metadata)
            
        logger.info(f"Successfully updated profile and synced to Qdrant for user: {request.user_id}")
        return {"success": True, "message": "Profile updated and synchronized successfully"}
        
    except Exception as e:
        logger.error(f"Failed to update profile for {request.user_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/profile/{user_id}")
async def get_developer_profile(user_id: str):
    """Fetch developer profile from Supabase"""
    try:
        supabase = get_supabase_client()
        result = supabase.client.from_('profiles_candidate').select('*').eq('id', user_id).single().execute()
        
        if not result.data:
            raise HTTPException(status_code=404, detail="Profile not found")
            
        return result.data
    except Exception as e:
        logger.error(f"Failed to fetch profile for {user_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))
