from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, field_validator

class CompatibilityBrief(BaseModel):
    """Structured summary with robust validators for LLM weirdness."""
    
    selection_rationale: str = Field(
        default="No rationale provided.", 
        description="High-level summary."
    )
    tech_alignment: List[str] = Field(default_factory=list)
    evidence_highlights: List[str] = Field(default_factory=list)
    potential_challenges: List[str] = Field(default_factory=list)
    suggested_questions: List[str] = Field(default_factory=list)

    @field_validator('tech_alignment', 'evidence_highlights', 'potential_challenges', 'suggested_questions', mode='before')
    @classmethod
    def clean_lists(cls, v: Any) -> List[str]:
        """Fixes common LLM formatting errors (dicts instead of lists, strings instead of lists)."""
        if v is None:
            return []
        
        # Case 1: It's already a list
        if isinstance(v, list):
            # If list of strings, good.
            # If list of dicts [{'item': 'a'}], extract values.
            clean_list = []
            for item in v:
                if isinstance(item, str):
                    clean_list.append(item)
                elif isinstance(item, dict):
                    # Try to grab the first string value found
                    clean_list.extend([str(val) for val in item.values() if isinstance(val, str)])
            return clean_list

        # Case 2: It's a string (comma separated?)
        if isinstance(v, str):
            if "," in v:
                return [x.strip() for x in v.split(',')]
            return [v]
            
        # Case 3: It's a dict (Groq sometimes does {'skill': True})
        if isinstance(v, dict):
            return list(v.keys())

        return []

# ... (CandidateMatch and AgentMatchResult classes remain the same as previous) ...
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
    
    tech_match_count: int = 0
    domain_match_count: int = 0
    sql_score: float = 0.0
    vector_score: float = 0.0
    combined_score: float = 0.0
    
    best_match_type: Optional[str] = None
    best_match_text: Optional[str] = None
    vector_highlights: Dict[str, str] = {} 
    
    brief: Optional[CompatibilityBrief] = None
    reasoning_debate: Dict[str, str] = {} 

class AgentMatchResult(BaseModel):
    extracted_criteria: Dict[str, Any] = {}
    candidates: List[CandidateMatch]
    query_logs: List[str] = []
    vector_query: Optional[str] = None