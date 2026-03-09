"""
Agentic Ranker - Stage 2
LLM-controlled comparative ranking with on-demand evidence retrieval
Replaces: Categorizer + 3-Agent Debate
"""

import os
import logging
import json
import asyncio
from typing import List, Dict, Any, Optional
from openai import AsyncOpenAI

from matching.hybrid_search import HybridMatch

logger = logging.getLogger(__name__)


class AgenticRanker:
    """
    LLM investigates candidates comparatively using tool calling
    
    Workflow:
    1. LLM sees all candidates (minimal context)
    2. LLM searches for evidence as needed
    3. LLM provides final ranking with justifications
    """
    
    def __init__(self):
        # Prefer reasoning models
        # if os.getenv("OPENROUTER_API_KEY"):
        #     logger.info("🤖 AgenticRanker: Using DeepSeek R1")
        #     self.client = AsyncOpenAI(
        #         api_key=os.getenv("OPENROUTER_API_KEY"),
        #         base_url="https://openrouter.ai/api/v1"
        #     )
        #     self.model = "openai/gpt-oss-120b:free"
        if os.getenv("GROQ_API_KEY"):
            logger.info("🤖 AgenticRanker: Using Groq Llama 3.3")
            self.client = AsyncOpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "llama-3.3-70b-versatile"
        # else:
        #     logger.info("🤖 AgenticRanker: Using Local Ollama")
        #     self.client = AsyncOpenAI(
        #         api_key="ollama",
        #         base_url="http://localhost:11434/v1"
        #     )
        #     self.model = "deepseek-r1"
        
        # Initialize vector search for tool calling
        try:
            from matching.vector_search import VectorSearch
            self.vector_search = VectorSearch()
        except Exception as e:
            logger.error(f"Vector search init failed: {e}")
            self.vector_search = None
    
    async def rank(
        self,
        candidates: List[HybridMatch],
        project_description: str,
        required_skills: List[str],
        top_k: int = 15,
        max_searches: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Rank candidates using agentic investigation
        
        Returns: List of top K with rankings, scores, reasoning, evidence
        """
        logger.info(f"🔍 Agentic ranking: {len(candidates)} → top {top_k}")
        
        if not candidates:
            return []
        
        # Prepare minimal summaries
        candidate_list = []
        for idx, c in enumerate(candidates, 1):
            candidate_list.append({
                "index": idx,
                "candidate_id": c.candidate_id,
                "tech_stack": c.tech_stack[:8],
                "vetted_score": c.vetted_score,
                "rrf_score": round(c.rrf_score, 4),
                "domains": c.domains[:5],
                "hourly_rate": c.estimated_hourly_rate, # ✅ ADDED
            })
        
        # System prompt
        system_prompt = f"""You are a technical recruiter with investigation tools.

PROJECT:
{project_description}

REQUIRED SKILLS:
{', '.join(required_skills)}

CANDIDATES ({len(candidates)} total):
{json.dumps(candidate_list[:50], indent=2)}

TOOLS:
1. search_candidate(candidate_id, question)
   - Search portfolio for specific evidence
   - Example: search_candidate("user_123", "FastAPI REST API experience")

2. compare_candidates(candidate_id_1, candidate_id_2, aspect)
   - Compare two candidates on specific skill
   
3. finalize_ranking(rankings)
   - Provide final top {top_k} ranking
   - Format: [{{"candidate_id": "...", "rank": 1, "score": 85, "reasoning": "..."}}, ...]

PROTOCOL:
1. Review candidates (tech_stack, scores, RRF)
2. Identify promising ones (skills + high scores)
3. Search portfolios to verify claims
4. Compare top contenders (Factor in their hourly_rate vs the project budget) # ✅ ADDED
5. Finalize ranking

BUDGET: Max {max_searches} searches
Be strategic - verify key skills, don't waste searches."""

        conversation = [{"role": "system", "content": system_prompt}]
        search_count = 0
        evidence_collected = {}
        
        # Agentic loop
        for turn in range(30):
            try:
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=conversation,
                    tools=[
                        {
                            "type": "function",
                            "function": {
                                "name": "search_candidate",
                                "description": "Search candidate portfolio",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "candidate_id": {"type": "string"},
                                        "question": {"type": "string"}
                                    },
                                    "required": ["candidate_id", "question"]
                                }
                            }
                        },
                        {
                            "type": "function",
                            "function": {
                                "name": "compare_candidates",
                                "description": "Compare two candidates",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "candidate_id_1": {"type": "string"},
                                        "candidate_id_2": {"type": "string"},
                                        "aspect": {"type": "string"}
                                    },
                                    "required": ["candidate_id_1", "candidate_id_2", "aspect"]
                                }
                            }
                        },
                        {
                            "type": "function",
                            "function": {
                                "name": "finalize_ranking",
                                "description": "Provide final ranking",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "rankings": {
                                            "type": "array",
                                            "items": {
                                                "type": "object",
                                                "properties": {
                                                    "candidate_id": {"type": "string"},
                                                    "rank": {"type": "integer"},
                                                    "score": {"type": "integer"},
                                                    "reasoning": {"type": "string"}
                                                }
                                            }
                                        }
                                    },
                                    "required": ["rankings"]
                                }
                            }
                        }
                    ],
                    tool_choice="auto"
                )
                
                message = response.choices[0].message
                conversation.append(message)
                
                if not message.tool_calls:
                    if turn >= max_searches:
                        conversation.append({
                            "role": "user",
                            "content": "Budget exhausted. Finalize now."
                        })
                    continue
                
                # Execute tools
                for tool_call in message.tool_calls:
                    func_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    
                    if func_name == "search_candidate":
                        search_count += 1
                        result = await self._search_candidate(
                            candidate_id=args["candidate_id"],
                            question=args["question"]
                        )
                        
                        if args["candidate_id"] not in evidence_collected:
                            evidence_collected[args["candidate_id"]] = []
                        evidence_collected[args["candidate_id"]].append({
                            "question": args["question"],
                            "evidence": result
                        })
                        
                        conversation.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result)
                        })
                        
                        logger.info(f"   Search {search_count}: {args['candidate_id']} - '{args['question']}'")
                    
                    elif func_name == "compare_candidates":
                        search_count += 1
                        result = await self._compare_candidates(
                            candidate_id_1=args["candidate_id_1"],
                            candidate_id_2=args["candidate_id_2"],
                            aspect=args["aspect"]
                        )
                        
                        conversation.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(result)
                        })
                    
                    elif func_name == "finalize_ranking":
                        rankings = args["rankings"][:top_k]
                        
                        # Attach evidence
                        for r in rankings:
                            r["evidence_collected"] = evidence_collected.get(r["candidate_id"], [])
                        
                        logger.info(f"✅ Ranked after {search_count} searches")
                        return rankings
                
                if search_count >= max_searches:
                    conversation.append({
                        "role": "user",
                        "content": f"Max searches reached. Finalize ranking now."
                    })
            
            except Exception as e:
                logger.error(f"Ranking error: {e}")
                break
        
        # Fallback
        logger.warning("Using fallback ranking")
        return self._fallback_ranking(candidates, top_k)
    
    async def _search_candidate(
        self,
        candidate_id: str,
        question: str
    ) -> Dict[str, Any]:
        """Search candidate portfolio across all content types"""
        if not self.vector_search:
            return {"found": False, "evidence": [], "summary": "Vector search unavailable"}
        
        try:
            # Embed the question
            output = self.vector_search.embedder(question)
            if hasattr(output, 'data'):
                embedding = output.data[0].embedding
            else:
                embedding = output
            
            # ============================================================
            # SINGLE UNIFIED SEARCH (all content types)
            # ============================================================
            results = self.vector_search._search_unified_by_type(
                query_embedding=embedding,
                candidate_ids=[candidate_id],
                content_types=["blueprint", "evidence", "report", "biography", "skills"],
                limit=10
            )
            
            if not results:
                return {"found": False, "evidence": [], "summary": "No evidence found"}
            
            # Extract snippets
            snippets = []
            for r in results[:5]:
                text = r.get('text', '') or r.get('snippet', '')
                if text:
                    snippets.append(text[:400])
            
            return {
                "found": True,
                "evidence": snippets,
                "summary": f"Found {len(snippets)} snippets"
            }
        
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return {"found": False, "evidence": [], "summary": f"Error: {str(e)}"}
    
    async def _compare_candidates(
        self,
        candidate_id_1: str,
        candidate_id_2: str,
        aspect: str
    ) -> Dict[str, Any]:
        """Compare two candidates"""
        r1 = await self._search_candidate(candidate_id_1, aspect)
        r2 = await self._search_candidate(candidate_id_2, aspect)
        
        score1 = len(r1.get("evidence", []))
        score2 = len(r2.get("evidence", []))
        
        winner = candidate_id_1 if score1 >= score2 else candidate_id_2
        
        return {
            "candidate_1_evidence": r1.get("summary", "None"),
            "candidate_2_evidence": r2.get("summary", "None"),
            "winner": winner,
            "reasoning": f"{winner} has more evidence ({max(score1, score2)} vs {min(score1, score2)})"
        }
    
    def _fallback_ranking(
        self,
        candidates: List[HybridMatch],
        top_k: int
    ) -> List[Dict[str, Any]]:
        """Fallback using RRF scores"""
        sorted_cands = sorted(candidates, key=lambda x: x.rrf_score, reverse=True)
        
        return [
            {
                "candidate_id": c.candidate_id,
                "rank": i + 1,
                "score": int(c.vetted_score),
                "reasoning": "Ranked by hybrid search (agentic ranking unavailable)",
                "evidence_collected": []
            }
            for i, c in enumerate(sorted_cands[:top_k])
        ]