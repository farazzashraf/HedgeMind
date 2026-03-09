"""
Requirement Extractor - Stage 0
Parses job descriptions into structured requirements for filtering
"""

import os
import logging
import json
from typing import Dict, List, Any, Optional
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class ProjectRequirements(BaseModel):
    """Structured requirements extracted from job description"""
    
    # Technical requirements
    required_tech: List[str] = Field(default_factory=list, description="Must-have technologies")
    preferred_tech: List[str] = Field(default_factory=list, description="Nice-to-have technologies")
    
    # Domain requirements
    required_domains: List[str] = Field(default_factory=list, description="Required experience domains")
    
    # Project metadata
    project_type: str = Field(default="MVP", description="Project type")
    complexity_level: str = Field(default="Mid", description="Complexity level")
    seniority_level: str = Field(default="Mid-Level", description="Required seniority")
    
    # Context
    key_challenges: List[str] = Field(default_factory=list)
    success_criteria: List[str] = Field(default_factory=list)
    
    # Filtering thresholds
    min_vetted_score: int = Field(default=60, ge=40, le=95)
    
    # Original input
    original_description: str = ""
    job_title: str = ""


class RequirementExtractor:
    """
    Extracts structured requirements from natural language
    Uses LLM to parse job descriptions into searchable criteria
    """
    
    def __init__(self):
        # Use fast model for extraction
        # if os.getenv("OPENROUTER_API_KEY"):
        #     logger.info("📋 RequirementExtractor: Using OpenRouter")
        #     self.client = AsyncOpenAI(
        #         api_key=os.getenv("OPENROUTER_API_KEY"),
        #         base_url="https://openrouter.ai/api/v1"
        #     )
        #     self.model = "openai/gpt-oss-120b:free"
        if os.getenv("GROQ_API_KEY"):
            logger.info("📋 RequirementExtractor: Using Groq")
            self.client = AsyncOpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "openai/gpt-oss-120b"
        # else:
        #     logger.info("📋 RequirementExtractor: Using Local Ollama")
        #     self.client = AsyncOpenAI(
        #         api_key="ollama",
        #         base_url="http://localhost:11434/v1"
        #     )
        #     self.model = "llama3.2"
    
    async def extract(
        self,
        job_description: str,
        job_title: str = "",
        user_overrides: Optional[Dict[str, Any]] = None
    ) -> ProjectRequirements:
        """
        Extract structured requirements from job description
        
        Args:
            job_description: Natural language job posting
            job_title: Optional job title for context
            user_overrides: Manual overrides (e.g., {"required_tech": ["Python"]})
        
        Returns:
            ProjectRequirements with structured data
        """
        logger.info(f"📋 Extracting requirements from: '{job_title or job_description[:80]}...'")
        
        prompt = f"""Extract structured technical requirements from this job posting.

JOB TITLE: {job_title or "Not provided"}

JOB DESCRIPTION:
{job_description}

OUTPUT (JSON only):
{{
    "required_tech": ["Tech 1", "Tech 2"],
    "preferred_tech": ["Nice-to-have 1"],
    "required_domains": ["Domain 1", "Domain 2"],
    "project_type": "MVP" | "Production System" | "Migration" | "Maintenance",
    "complexity_level": "Junior" | "Mid" | "Senior" | "Expert",
    "seniority_level": "Junior" | "Mid-Level" | "Senior" | "Lead",
    "key_challenges": ["Challenge 1", "Challenge 2"],
    "success_criteria": ["Criterion 1"],
    "min_vetted_score": 50-90
}}

EXTRACTION RULES:

1. REQUIRED_TECH (must-have):
   - Languages: Python, JavaScript, Java, etc.
   - Frameworks: FastAPI, React, Django, etc.
   - Databases: PostgreSQL, MongoDB, etc.
   - Services: AWS, OpenAI API, Stripe, etc.
   - Tools: Docker, Git, etc.
   - ONLY if explicitly mentioned

2. PREFERRED_TECH (nice-to-have):
   - Related but not mandatory
   - Common in this tech stack

3. REQUIRED_DOMAINS:
   - Industry: Healthcare, Finance, E-commerce
   - Technical: AI/ML, DevOps, Backend
   - Problem: Real-time Systems, Data Processing

4. COMPLEXITY_LEVEL → MIN_VETTED_SCORE mapping:
   - Junior: Simple CRUD (50-60)
   - Mid: Multi-service systems (60-75)
   - Senior: Architecture, scaling (75-85)
   - Expert: Novel problems (85+)

5. SENIORITY_LEVEL (for filtering):
   - Extract from job title/description
   - Maps to experience requirements

Be CONSERVATIVE - only extract what's clearly stated."""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                temperature=0.2
            )
            
            extracted = json.loads(response.choices[0].message.content)
            
            # Apply user overrides
            if user_overrides:
                logger.info(f"   Applying overrides: {user_overrides}")
                for key, value in user_overrides.items():
                    if isinstance(value, list) and key in extracted:
                        # Merge lists
                        extracted[key] = list(set(extracted[key] + value))
                    else:
                        extracted[key] = value
            
            requirements = ProjectRequirements(
                required_tech=extracted.get("required_tech", []),
                preferred_tech=extracted.get("preferred_tech", []),
                required_domains=extracted.get("required_domains", []),
                project_type=extracted.get("project_type", "MVP"),
                complexity_level=extracted.get("complexity_level", "Mid"),
                seniority_level=extracted.get("seniority_level", "Mid-Level"),
                key_challenges=extracted.get("key_challenges", []),
                success_criteria=extracted.get("success_criteria", []),
                min_vetted_score=extracted.get("min_vetted_score", 60),
                original_description=job_description,
                job_title=job_title
            )
            
            logger.info(f"✅ Extracted: {requirements.required_tech}, Min Score: {requirements.min_vetted_score}")
            return requirements
            
        except Exception as e:
            logger.error(f"Extraction failed: {e}")
            
            # Fallback
            return ProjectRequirements(
                required_tech=user_overrides.get("required_tech", []) if user_overrides else [],
                original_description=job_description,
                job_title=job_title
            )