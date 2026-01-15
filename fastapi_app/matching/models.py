from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class CompatibilityBrief(BaseModel):
    """Structured summary of a candidate's fit for a project."""
    selection_rationale: str = Field(description="High-level summary of why this candidate was selected.")
    tech_alignment: List[str] = Field(description="Specific technical skills that align with the project.")
    evidence_highlights: List[str] = Field(description="Key projects or code snippets that prove competence.")
    potential_challenges: List[str] = Field(description="Areas where the candidate might need support or has gaps.")
    suggested_questions: List[str] = Field(description="Questions for the reasoning agent to consider during debate.")

class CandidateMatch(BaseModel):
    candidate_id: str
    vetted_score: float = 0.0
    tech_stack: List[str] = []
    frameworks: List[str] = []
    domains: List[str] = []
    readiness_level: str = "Unknown"
    portfolio_quality: str = "Unknown"
    estimated_hourly_rate: Optional[float] = None
    project_count: int = 0
    
    # Matching metadata
    tech_match_count: int = 0
    domain_match_count: int = 0
    sql_score: float = 0.0
    vector_score: float = 0.0
    combined_score: float = 0.0
    
    # Evidence metadata
    best_match_type: Optional[str] = None
    best_match_text: Optional[str] = None
    vector_highlights: Dict[str, str] = {} # collection_name -> snippet
    
    # Synthesis output
    brief: Optional[CompatibilityBrief] = None

class AgentMatchResult(BaseModel):
    extracted_criteria: Dict[str, Any] = {}
    candidates: List[CandidateMatch]
    query_logs: List[str] = []
    vector_query: Optional[str] = None
