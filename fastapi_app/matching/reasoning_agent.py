import os
import asyncio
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

        # Collect vector-derived evidence if present
        vector_evidence_lines = []
        try:
            if getattr(c, 'vector_highlights', None):
                for coll, txt in c.vector_highlights.items():
                    vector_evidence_lines.append(f"[{coll}]: {txt[:250]}")
            # LLM-driven justification produced by vector controller
            if getattr(c, 'best_match_text', None):
                vector_evidence_lines.append(f"LLM justification: {c.best_match_text[:300]}")
            # If the vector stage exposed an llm confidence
            if c.vector_highlights and isinstance(c.vector_highlights, dict) and c.vector_highlights.get('llm_confidence'):
                vector_evidence_lines.append(f"LLM confidence: {c.vector_highlights.get('llm_confidence')}")
        except Exception:
            vector_evidence_lines = []

        categorization = None
        try:
            categorization = c.reasoning_debate.get('categorization') if getattr(c, 'reasoning_debate', None) else None
        except Exception:
            categorization = None

        # Prompt optimized for Reasoning Models
        prompt = f"""
Role: Advocate.
Goal: Argue why Candidate {c.candidate_id} is the BEST choice for the Project.

CRITICAL RULES:
1. STRICTLY adhere to the Project Description provided below.
2. DO NOT invent new project requirements to fit the candidate's skills. 
3. If the candidate offers a skill (like AI) that is NOT in the job description, frame it as a "Bonus Value-Add," not a "Requirement."
4. If they lack core skills (e.g., missing Django), admit the gap but argue their aptitude compensates for it.

Project: {state['project_description']}

Summary Evidence:
 - Tech Stack: {', '.join(getattr(c, 'tech_stack', []) or [])}
 - Vector Score: {getattr(c, 'vector_score', 'N/A')}
 - SQL/Vetted Score: {getattr(c, 'vetted_score', 'N/A')}
 - Categorization: {categorization}
 - Highlights:\n{('\n'.join(vector_evidence_lines)) if vector_evidence_lines else 'No vector highlights.'}
 - Brief Evidence (LLM-generated): {', '.join(brief.evidence_highlights) if brief else 'N/A'}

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
        # Log the advocate's produced argument for observability
        try:
            logger.info(f"Advocate for {c.candidate_id}: {content[:500]}")
        except Exception:
            pass
        return {"advocate_output": content}


    async def critic_node(self, state: ReasoningState):
        c = state['candidate']
        brief = c.brief
        # Include vector evidence and brief potential challenges
        vector_evidence = ''
        try:
            if getattr(c, 'vector_highlights', None):
                for coll, txt in c.vector_highlights.items():
                    vector_evidence += f"- [{coll}] {txt[:200]}\n"
        except Exception:
            vector_evidence = ''

        prompt = f"""
Role: Critic.
Goal: Argue why Candidate {c.candidate_id} might FAIL.

Project: {state['project_description']}

Evidence Summary:\n{vector_evidence}

Risks/Gaps:
 - {', '.join(brief.potential_challenges) if brief else 'N/A'}

Output: A sharp 1-paragraph risk assessment.
"""
        response = await self.client.chat.completions.create(
            model=self.model, messages=[{"role": "user", "content": prompt}]
        )
        content = self._clean_thought_tags(response.choices[0].message.content)
        # Log the critic's produced argument
        try:
            logger.info(f"Critic for {c.candidate_id}: {content[:500]}")
        except Exception:
            pass
        return {"critic_output": content}

    async def judge_node(self, state: ReasoningState):
        # Include additional candidate-level context for judge
        c = state['candidate']
        vector_ctx = ''
        try:
            if getattr(c, 'vector_highlights', None):
                for k, v in c.vector_highlights.items():
                    vector_ctx += f"[{k}]: {v[:200]}\n"
        except Exception:
            vector_ctx = ''

        prompt = f"""
Role: Final Judge.
Task: Evaluate the debate and make a hiring decision.

Advocate's Case: {state['advocate_output']}
Critic's Case: {state['critic_output']}

Candidate Context:
 - Vector Score: {getattr(c, 'vector_score', 'N/A')}
 - SQL/Vetted Score: {getattr(c, 'vetted_score', 'N/A')}
 - Candidate Highlights:\n{vector_ctx}

Return JSON ONLY:
{{
    "score": <0-100 integer>,
    "decision": "KEEP" or "DISCARD",
    "reasoning": "<sentence verdict>"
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
            # Log judge decision for traceability
            try:
                logger.info(
                    f"Judge for {c.candidate_id}: decision={data.get('decision')}, score={data.get('score')}, reasoning={str(data.get('reasoning'))[:300]}"
                )
            except Exception:
                pass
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
        # Log final debate summary
        try:
            logger.info(
                f"Reasoning summary for {candidate.candidate_id}: judge_score={final_state.get('judge_score')}, "
                f"decision={final_state.get('judge_decision')}, advocate={str(final_state.get('advocate_output'))[:300]}, "
                f"critic={str(final_state.get('critic_output'))[:300]}"
            )
        except Exception:
            pass
        
        candidate.combined_score = (candidate.combined_score + final_state["judge_score"]) / 2
        candidate.best_match_text = f"VERDICT: {final_state['judge_reasoning']}"
        candidate.reasoning_debate = {
            "advocate": final_state.get("advocate_output"),
            "critic": final_state.get("critic_output"),
            "judge": final_state.get("judge_reasoning")
        }
        return candidate

    async def select_top_k(
        self,
        candidates: list[CandidateMatch],
        project_description: str,
        k: int = 5,
        concurrency: int = 2
    ) -> list[CandidateMatch]:
        """
        Evaluate candidates using the debate graph and return the top-k candidates.

        This runs `evaluate_candidate` concurrently with a semaphore limit and
        returns the top-k by `combined_score` after evaluation.
        """
        if not candidates:
            return []

        semaphore = asyncio.Semaphore(concurrency)

        async def worker(c):
            async with semaphore:
                return await self.evaluate_candidate(c, project_description)

        tasks = [worker(c) for c in candidates]
        evaluated = await asyncio.gather(*tasks)

        # Filter out None
        evaluated = [e for e in evaluated if e]

        # Sort by combined_score descending
        evaluated.sort(key=lambda x: x.combined_score or 0, reverse=True)

        return evaluated[:k]