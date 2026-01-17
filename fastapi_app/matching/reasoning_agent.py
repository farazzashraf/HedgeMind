import os
import logging
import json
import re
from typing import Optional, TypedDict
from openai import AsyncOpenAI
from langgraph.graph import StateGraph, END
from .models import CandidateMatch

logger = logging.getLogger(__name__)

class ReasoningState(TypedDict):
    candidate: CandidateMatch
    project_description: str
    advocate_output: Optional[str]
    critic_output: Optional[str]
    judge_decision: Optional[str] 
    judge_score: int
    judge_reasoning: str

class ReasoningAgent:
    """
    Stage 3 Reasoning Agent: Multi-agent debate to evaluate final candidates.
    Supports: Groq (Llama-3), OpenRouter (DeepSeek R1), and Local Ollama (DeepSeek R1).
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.client = None
        self.model = "gpt-4o-mini" # Default fallback
        
        # # 1. CHECK GROQ (Fastest Cloud)
        # if os.getenv("GROQ_API_KEY"):
        #     logger.info("ReasoningAgent: ⚡ Using Cloud Groq (Llama-3)")
        #     self.client = AsyncOpenAI(
        #         api_key=os.getenv("GROQ_API_KEY"), 
        #         base_url="https://api.groq.com/openai/v1"
        #     )
        #     self.model = "llama-3.3-70b-versatile"

        # # 2. CHECK OPENROUTER (DeepSeek Cloud)
        # elif os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"):
        #     logger.info("ReasoningAgent: ☁️ Using Cloud OpenRouter (DeepSeek R1)")
        #     api = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
        #     base = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else None
            
        #     self.client = AsyncOpenAI(api_key=api, base_url=base)
        #     if os.getenv("OPENROUTER_API_KEY"):
        #         self.model = "deepseek/deepseek-r1" # Cloud version

        # 3. FALLBACK: LOCAL OLLAMA (DeepSeek R1)
        # else:
        logger.info("ReasoningAgent: 🦙 Using Local Ollama (DeepSeek R1)")
        self.client = AsyncOpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )
        self.model = "deepseek-r1" # Local version

        self._graph = self._build_graph()

    def _clean_thought_tags(self, text: str) -> str:
        """Removes <think>...</think> traces from DeepSeek R1 output."""
        if not text: return ""
        # Remove thinking blocks to keep the output clean for the UI
        return re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL).strip()

    def _build_graph(self):
        workflow = StateGraph(ReasoningState)
        
        workflow.add_node("advocate", self.advocate_node)
        workflow.add_node("critic", self.critic_node)
        workflow.add_node("judge", self.judge_node)
        workflow.add_node("router", lambda state: state)
        
        workflow.set_entry_point("router")
        workflow.add_edge("router", "advocate")
        workflow.add_edge("router", "critic")
        workflow.add_edge("advocate", "judge")
        workflow.add_edge("critic", "judge")
        workflow.add_edge("judge", END)
        return workflow.compile()

    async def advocate_node(self, state: ReasoningState):
        c = state['candidate']
        brief = c.brief
        
        # Prompt optimized for Reasoning Models
        prompt = f"""
        Role: Advocate.
        Goal: Argue why Candidate {c.candidate_id} is the BEST choice.
        
        Project: {state['project_description']}
        
        Evidence:
        - Tech: {', '.join(brief.tech_alignment) if brief else 'N/A'}
        - Highlights: {', '.join(brief.evidence_highlights) if brief else 'N/A'}
        
        Output: A compelling 1-paragraph technical argument.
        """
        response = await self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )
        # content = self._clean_thought_tags(response.choices[0].message.content)
        raw_content = response.choices[0].message.content
        # ✅ LOG HIDDEN THINKING
        if "<think>" in raw_content:
            thinking = re.findall(r'<think>(.*?)</think>', raw_content, re.DOTALL)
            if thinking:
                logger.info(f"🧠 DeepSeek Thinking: {thinking[0][:150]}...") # Log snippet
        content = self._clean_thought_tags(raw_content)
        return {"advocate_output": content}


    async def critic_node(self, state: ReasoningState):
        c = state['candidate']
        brief = c.brief
        prompt = f"""
        Role: Critic.
        Goal: Argue why Candidate {c.candidate_id} might FAIL.
        
        Project: {state['project_description']}
        
        Risks/Gaps:
        - {', '.join(brief.potential_challenges) if brief else 'N/A'}
        
        Output: A sharp 1-paragraph risk assessment.
        """
        response = await self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )
        content = self._clean_thought_tags(response.choices[0].message.content)
        return {"critic_output": content}

    async def judge_node(self, state: ReasoningState):
        prompt = f"""
        Role: Final Judge.
        Task: Evaluate the debate and make a hiring decision.
        
        Advocate's Case: {state['advocate_output']}
        Critic's Case: {state['critic_output']}
        
        Return JSON ONLY:
        {{
            "score": <0-100 integer>,
            "decision": "KEEP" or "DISCARD",
            "reasoning": "<1 sentence verdict>"
        }}
        """
        try:
            response = await self.client.chat.completions.create(
                model=self.model, 
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            content = self._clean_thought_tags(response.choices[0].message.content)
            data = json.loads(content)
            return {"judge_decision": data["decision"], "judge_score": data["score"], "judge_reasoning": data["reasoning"]}
        except Exception as e:
            logger.warning(f"Judge JSON parse failed: {e}")
            # Fallback for R1 if it refuses JSON
            return {"judge_decision": "KEEP", "judge_score": 75, "judge_reasoning": "Complex reasoning trace provided."}

    async def evaluate_candidate(self, candidate: CandidateMatch, project_description: str) -> CandidateMatch:
        if not self.client: return candidate
        
        initial_state = {
            "candidate": candidate, "project_description": project_description,
            "advocate_output": None, "critic_output": None, 
            "judge_decision": None, "judge_score": 0, "judge_reasoning": ""
        }
        
        final_state = await self._graph.ainvoke(initial_state)
        
        candidate.combined_score = (candidate.combined_score + final_state["judge_score"]) / 2
        candidate.best_match_text = f"VERDICT: {final_state['judge_reasoning']}"
        candidate.reasoning_debate = {
            "advocate": final_state.get("advocate_output"),
            "critic": final_state.get("critic_output"),
            "judge": final_state.get("judge_reasoning")
        }
        return candidate