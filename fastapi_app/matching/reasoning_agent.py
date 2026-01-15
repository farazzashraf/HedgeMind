import os
import logging
import asyncio
import json
from typing import List, Optional, Dict, Any, TypedDict
from openai import AsyncOpenAI
from langgraph.graph import StateGraph, END
from .models import CandidateMatch, CompatibilityBrief

logger = logging.getLogger(__name__)

class ReasoningState(TypedDict):
    """Shared state for the multi-agent reasoning flow."""
    candidate: CandidateMatch
    project_description: str
    advocate_output: Optional[str]
    critic_output: Optional[str]
    judge_decision: Optional[str] # "KEEP" or "DISCARD"
    judge_score: int
    judge_reasoning: str

class ReasoningAgent:
    """
    Stage 3 Reasoning Agent: Multi-agent debate to evaluate final candidates.
    Uses an Advocate/Critic model to ensure balanced technical assessment.
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENROUTER_BASE_URL")
        
        if not self.base_url and os.getenv("OPENROUTER_API_KEY"):
            self.base_url = "https://openrouter.ai/api/v1"
            self.model = "openai/gpt-oss-120b"
        else:
            self.base_url = self.base_url or "https://api.openai.com/v1"
            self.model = "gpt-4o-mini"
            
        self.client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url) if self.api_key else None
        self._graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(ReasoningState)
        
        workflow.add_node("advocate", self.advocate_node)
        workflow.add_node("critic", self.critic_node)
        workflow.add_node("judge", self.judge_node)
        
        workflow.set_entry_point("advocate") # We can actually use parallel entry or a router
        # Parallel setup:
        workflow.add_edge("advocate", "judge")
        workflow.add_edge("critic", "judge")
        # To run BOTH from start, we need a starting node that points to both
        workflow.add_node("router", lambda state: state)
        workflow.set_entry_point("router")
        workflow.add_edge("router", "advocate")
        workflow.add_edge("router", "critic")
        
        workflow.add_edge("judge", END)
        
        return workflow.compile()

    def advocate_node(self, state: ReasoningState):
        """Builds a case FOR the candidate."""
        c = state['candidate']
        brief = c.brief
        
        prompt = f"""
You are the **Advocate**. Your goal is to argue why this candidate is a PERFECT fit for the project.
Focus on strengths, evidence, and technical alignment. Use the 'Compatibility Brief' to ground your argument.

PROJECT: {state['project_description']}

CANDIDATE: {c.candidate_id}
TECH ALIGNMENT: {', '.join(brief.tech_alignment) if brief else 'N/A'}
EVIDENCE: {', '.join(brief.evidence_highlights) if brief else 'N/A'}
SELECTION RATIONALE: {brief.selection_rationale if brief else 'N/A'}

TASK: Write a 1-paragraph technical argument FOR hiring this candidate.
"""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"advocate_output": response.choices[0].message.content}

    def critic_node(self, state: ReasoningState):
        """Builds a case AGAINST the candidate (identifies risks)."""
        c = state['candidate']
        brief = c.brief
        
        prompt = f"""
You are the **Critic**. Your goal is to identify risks, gaps, and reasons why this candidate might FAIL or be suboptimal.
Be objective and technical. Use the 'Potential Challenges' and 'Suggested Questions' from the brief.

PROJECT: {state['project_description']}

CANDIDATE: {c.candidate_id}
POTENTIAL CHALLENGES: {', '.join(brief.potential_challenges) if brief else 'N/A'}
SUGGESTED QUESTIONS: {', '.join(brief.suggested_questions) if brief else 'N/A'}

TASK: Write a 1-paragraph technical critique or risk assessment for this candidate.
"""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}]
        )
        return {"critic_output": response.choices[0].message.content}

    def judge_node(self, state: ReasoningState):
        """Final verdict based on debate."""
        prompt = f"""
You are the **Judge**. You have heard the Advocate and Critic. Now, make a final decision.

ADVOCATE ARGUMENT:
{state['advocate_output']}

CRITIC ARGUMENT:
{state['critic_output']}

TASK:
1. Assign a FINAL SUITABILITY SCORE (0-100).
2. Decide decision: KEEP or DISCARD.
3. Provide a concise 1-sentence reasoning summary.

Output JSON: {{"score": int, "decision": "KEEP"|"DISCARD", "reasoning": "string"}}
"""
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return {
            "judge_decision": data["decision"],
            "judge_score": data["score"],
            "judge_reasoning": data["reasoning"]
        }

    async def evaluate_candidate(self, candidate: CandidateMatch, project_description: str) -> CandidateMatch:
        """Runs the debate for a single candidate."""
        if not self.client:
            return candidate
            
        initial_state = {
            "candidate": candidate,
            "project_description": project_description,
            "advocate_output": None,
            "critic_output": None,
            "judge_decision": None,
            "judge_score": 0,
            "judge_reasoning": ""
        }
        
        final_state = await self._graph.ainvoke(initial_state)
        
        # Update candidate with reasoning
        candidate.combined_score = (candidate.combined_score + final_state["judge_score"]) / 2
        candidate.best_match_text = f"REASONING: {final_state['judge_reasoning']} | EVIDENCE: {candidate.best_match_text}"
        
        return candidate
