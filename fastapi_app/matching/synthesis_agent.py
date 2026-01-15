import os
import logging
import asyncio
from typing import List, Optional
from openai import AsyncOpenAI
from .models import CandidateMatch, CompatibilityBrief

logger = logging.getLogger(__name__)

class SynthesisAgent:
    """
    Analyzes retrieved candidates and generates a Compatibility Brief.
    This bridges the gap between raw retrieval and deep reasoning.
    """
    
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENROUTER_BASE_URL")
        
        if not self.base_url and os.getenv("OPENROUTER_API_KEY"):
            self.base_url = "https://openrouter.ai/api/v1"
            self.model = "openai/gpt-oss-120b"
        else:
            self.base_url = self.base_url or "https://api.openai.com/v1"
            self.model = "gpt-4o-mini"
            
        if not self.api_key:
            logger.warning("SynthesisAgent: No API key found. Synthesis will be disabled.")
            
        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None

    async def generate_brief(self, candidate: CandidateMatch, project_description: str) -> Optional[CompatibilityBrief]:
        """Generates a structured brief for a single candidate."""
        if not self.client:
            return None

        # Prepare evidence context from all collections
        evidence_context = ""
        if candidate.vector_highlights:
            for coll, snippet in candidate.vector_highlights.items():
                evidence_context += f"- [{coll.capitalize()}]: {snippet}\n"
        else:
            evidence_context = candidate.best_match_text or 'No direct evidence available'

        prompt = f"""
Analyze the suitability of this candidate for the following project:

PROJECT DESCRIPTION:
{project_description}

CANDIDATE PROFILE:
- ID: {candidate.candidate_id}
- Tech Stack: {', '.join(candidate.tech_stack)}
- Domains: {', '.join(candidate.domains)}

VECTOR SEARCH EVIDENCE (Match summaries across different collections):
{evidence_context}

TASK:
Provide a structured "Compatibility Brief" explaining WHY this candidate was selected and WHAT makes them a strong (or risky) fit.
The user wants you to look over ALL evidence collections (Blueprints, Evidence, Reports, Repo Docs) provided to give a holistic explanation.

Format the output as JSON with the following keys:
- selection_rationale: string summary.
- tech_alignment: list of specific strings.
- evidence_highlights: list of specific project/code examples.
- potential_challenges: list of risks or missing skills.
- suggested_questions: list of critical questions for a technical interviewer/reasoning agent.
"""

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a Senior Technical Recruiter and System Architect. You provide concise, evidence-grounded talent synthesis."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            import json
            data = json.loads(response.choices[0].message.content)
            return CompatibilityBrief(**data)
            
        except Exception as e:
            logger.error(f"Synthesis failed for candidate {candidate.candidate_id}: {e}")
            return None

    async def synthesize_batch(self, candidates: List[CandidateMatch], project_description: str) -> List[CandidateMatch]:
        """Processes a batch of candidates in parallel using asyncio.gather."""
        if not self.client:
            return candidates
            
        tasks = [self.generate_brief(c, project_description) for c in candidates]
        briefs = await asyncio.gather(*tasks)
        
        for candidate, brief in zip(candidates, briefs):
            candidate.brief = brief
        return candidates
