import logging
import json
import os
import re
from typing import List, Dict, Any, Optional

from openai import OpenAI
from database.supabase_client import SupabaseClient
from matching.models import CandidateMatch, AgentMatchResult

logger = logging.getLogger(__name__)

# --- Tool Schema ---
SEARCH_CANDIDATES_TOOL = {
    "type": "function",
    "function": {
        "name": "search_candidates",
        "description": "Search for candidates in the database with filters. Returns a list of candidate records.",
        "parameters": {
            "type": "object",
            "properties": {
                "min_score": {
                    "type": "integer", 
                    "description": "Minimum vetted score (0-100). Try 0 first to get maximum results."
                },
                "max_score": {
                    "type": "integer", 
                    "description": "Maximum vetted score (0-100). Default 100."
                },
                "tech_filter": {
                    "type": "array", 
                    "items": {"type": "string"},
                    "description": "List of specific technologies (e.g. ['python', 'react']). Case-insensitive."
                },
                "domain_filter": {
                    "type": "array", 
                    "items": {"type": "string"},
                    "description": "List of industry domains (e.g. ['healthcare']). Case-insensitive."
                },
                "readiness_level": {
                    "type": "string", 
                    "enum": ["ready", "guidance_needed", "not_ready"],
                    "description": "Readiness level ('ready' for Senior/Mid)"
                },
                "limit": {
                    "type": "integer", 
                    "description": "Number of results to return. Default 20."
                }
            },
            "additionalProperties": False
        }
    }
}

class CustomSQLAgent:
    """
    A Custom ReAct Loop Agent that iteratively queries the Supabase database.
    Prioritizes Groq > OpenRouter > OpenAI, and falls back to Local Ollama.
    """

    def __init__(self):
        self.client = None
        self.model = "gpt-4o-mini" # Default fallback
        self.db = SupabaseClient()

        # 1. CHECK GROQ (Fastest Cloud)
        if os.getenv("GROQ_API_KEY"):
            logger.info("SQLAgent: ⚡ Using Cloud Groq (Llama-3)")
            self.client = OpenAI(
                api_key=os.getenv("GROQ_API_KEY"), 
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "llama-3.3-70b-versatile"

        # 2. CHECK OPENROUTER / OPENAI (Cloud)
        elif os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"):
            logger.info("SQLAgent: ☁️ Using Cloud (OpenAI/OpenRouter)")
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else None
            
            self.client = OpenAI(api_key=api_key, base_url=base_url)
            if os.getenv("OPENROUTER_API_KEY"):
                self.model = "openai/gpt-oss-120b" # Good for tools
        
        # 3. FALLBACK: LOCAL OLLAMA
        else:
            logger.info("SQLAgent: 🦙 Using Local Ollama (gpt-oss)")
            self.client = OpenAI(
                api_key="ollama",
                base_url="http://localhost:11434/v1"
            )
            self.model = "gpt-oss" 

        if not self.client:
            logger.warning("⚠️ No LLM client initialized for SQL Agent.")

    def _call_llm(self, messages, tools=None, tool_choice=None):
        """Wrapper for chat completions"""
        if not self.client:
            raise ValueError("LLM Client not initialized")
            
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=0.1
        )

    def find_best_candidates(self, project_description: str) -> AgentMatchResult:
        """
        Main entry point. Runs the agent loop to find candidates.
        """
        logger.info(f"🤖 Custom SQL Agent starting search...")
        
        system_prompt = """
        You are an expert technical recruiter matching candidates from a database to a project description.
        
        Your Goal: Build a pool of 10-20 candidates.
        PRIORITY: HIGH RECALL. It is critical to pass as many loosely relevant candidates as possible to the next stage (Vector Search).
        
        Search Strategy:
        1. START BROAD: Use minimal filters initially. Set 'min_score' to 0 or 30.
           - Example: {"tech_filter": ["python"], "min_score": 0}
        2. DIVERSIFY: If you have Python candidates, try searching for related skills (e.g. "Django", "Data Science") in subsequent turns to find DIFFERENT people.
        3. AVOID OVER-FILTERING: Do not combine many filters. Do not set 'min_score' high (>60) unless necessary.
        
        Process:
        1. Analyze Project.
        2. Execute Search 1 (Broad).
        3. Execute Search 2 (Different keyword/angle).
        4. Return the aggregated list.
        
        The system will automatically accumulate unique candidates from all your searches.
        
        Final JSON Output Format (if no tool called):
        {
          "requirements": { "tech_stack": [...], "domains": [...] },
          "vector_query": "refined semantic query string"
        }
        """

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Project Description:\n{project_description}"}
        ]

        # Agent Loop
        max_turns = 5
        best_candidates_found = [] # List of unique dicts
        requirements_found = {}
        query_logs = ["System: Starting search loop..."]

        for turn in range(max_turns):
            logger.info(f"🔄 Turn {turn + 1}/{max_turns}")

            try:
                # 1. Call LLM
                response = self._call_llm(
                    messages=messages,
                    tools=[SEARCH_CANDIDATES_TOOL],
                    tool_choice="auto"
                )
                
                msg = response.choices[0].message
                messages.append(msg) 

                # 2. Check for Tool Calls
                if msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        function_name = tool_call.function.name
                        
                        # --- SAFE JSON PARSING ---
                        try:
                            args_str = tool_call.function.arguments
                            if not args_str:
                                arguments = {}
                            else:
                                arguments = json.loads(args_str)
                        except json.JSONDecodeError:
                            logger.error(f"❌ Failed to parse tool arguments: {tool_call.function.arguments}")
                            query_logs.append(f"Turn {turn+1} Error: LLM returned invalid JSON arguments. Skipping.")
                            continue 
                        
                        if function_name == "search_candidates":
                            requirements_found = {
                                "tech_stack": arguments.get("tech_filter", []),
                                "domains": arguments.get("domain_filter", []),
                                "seniority": arguments.get("readiness_level", "Unknown")
                            }
                            
                            logger.info(f"🛠️ Tool Call: {arguments}")
                            query_logs.append(f"Turn {turn+1}: Filters: {arguments.get('tech_filter', [])} | Min Score: {arguments.get('min_score', 0)}")
                            
                            # Execute DB Search
                            results = self._search_candidates(**arguments)
                            
                            # Add Result to History
                            tool_output = {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": function_name,
                                "content": json.dumps(results[:20]) 
                            }
                            messages.append(tool_output)
                            # ✅ NEW: LOG THE REASONING HERE
                            if msg.content:
                                # Clean up newlines for cleaner logs
                                thought = msg.content.replace('\n', ' ')[:200] # Log first 200 chars
                                logger.info(f"💭 LLM Thought: {thought}...")
                            
                            if results:
                                logger.info(f"   -> Found {len(results)} matches")
                                query_logs.append(f"   -> Found {len(results)} matches")
                                
                                # --- ACCUMULATION LOGIC (RELAXED) ---
                                # Add new unique candidates to our pool
                                current_ids = {c['candidate_id'] for c in best_candidates_found}
                                added_count = 0
                                for r in results:
                                    if r.get('candidate_id') and r['candidate_id'] not in current_ids:
                                        best_candidates_found.append(r)
                                        added_count += 1
                                
                                if added_count > 0:
                                    logger.info(f"   -> Added {added_count} new candidates to pool (Total: {len(best_candidates_found)})")
                                else:
                                    logger.info("   -> No new unique candidates in this batch.")
                                    
                            else:
                                logger.info(f"   -> 0 matches")
                                query_logs.append(f"   -> 0 matches. Relaxing filters...")
                                
                else:
                    # 3. No tool call -> Final Answer
                    logger.info("🛑 Agent returned final response")
                    data = self._extract_json(msg.content or "")
                    
                    return AgentMatchResult(
                        candidates=self._to_candidate_matches(best_candidates_found),
                        extracted_criteria=data.get("requirements", requirements_found),
                        vector_query=data.get("vector_query", project_description),
                        query_logs=query_logs
                    )
                        
            except Exception as e:
                logger.error(f"Agent loop error: {e}")
                query_logs.append(f"Error: {str(e)}")
                break

        logger.warning("Agent loop finished.")
        return AgentMatchResult(
            candidates=self._to_candidate_matches(best_candidates_found),
            extracted_criteria=requirements_found,
            vector_query=None,
            query_logs=query_logs
        )

    def _search_candidates(self, min_score=0, max_score=100, tech_filter=None, domain_filter=None, readiness_level=None, limit=20):
        """Helper to call SupabaseClient with normalization"""
        if tech_filter:
            tech_filter = [t.lower() for t in tech_filter]
        if domain_filter:
            if isinstance(domain_filter, str): domain_filter = [domain_filter]
            domain_filter = [d.lower() for d in domain_filter]
            
        return self.db.search_candidates(
            min_score=min_score,
            max_score=max_score,
            readiness_level=readiness_level,
            tech_filter=tech_filter,
            domain_filter=domain_filter,
            limit=limit
        )

    def _extract_json(self, text: str) -> Any:
        """Robust JSON extraction"""
        if not text: return {}
        try:
            return json.loads(text)
        except:
            pass
        try:
            match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
            if match: return json.loads(match.group(1))
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match: return json.loads(match.group(0))
        except:
            pass
        return {}

    def _to_candidate_matches(self, results: List[Dict]) -> List[CandidateMatch]:
        matches = []
        for r in results:
            try:
                # Validation: Skip candidates with missing ID
                if not r.get('candidate_id'):
                    continue

                if isinstance(r, CandidateMatch):
                    matches.append(r)
                    continue
                    
                matches.append(CandidateMatch(
                    candidate_id=r.get('candidate_id'),
                    vetted_score=r.get('vetted_score', 0),
                    tech_stack=r.get('tech_stack', []) or [],
                    frameworks=r.get('frameworks', []) or [],
                    domains=r.get('domains', []) or [],
                    readiness_level=r.get('readiness_level', "Unknown"),
                    portfolio_quality=r.get('portfolio_quality', "Unknown"),
                    estimated_hourly_rate=r.get('estimated_hourly_rate'),
                    project_count=r.get('project_count', 0),
                    sql_score=float(r.get('vetted_score', 0))
                ))
            except Exception as e:
                logger.warning(f"Skipping invalid candidate result: {e}")
        return matches