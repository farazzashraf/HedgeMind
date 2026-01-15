
import logging
import json
import os
from typing import List, Dict, Any, Optional

from openai import OpenAI
from pydantic import BaseModel, Field
from database.supabase_client import SupabaseClient
from matching.models import CandidateMatch, AgentMatchResult

logger = logging.getLogger(__name__)

# --- Tool Schema for OpenAI ---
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
                    "description": "Minimum vetted score (0-100). Default 0."
                },
                "max_score": {
                    "type": "integer", 
                    "description": "Maximum vetted score (0-100). Default 100."
                },
                "tech_filter": {
                    "type": "array", 
                    "items": {"type": "string"},
                    "description": "List of specific technologies to look for (e.g. ['python', 'react']). Case-insensitive."
                },
                "domain_filter": {
                    "type": "array", 
                    "items": {"type": "string"},
                    "description": "List of industry domains (e.g. ['healthcare', 'finance']). Case-insensitive."
                },
                "readiness_level": {
                    "type": "string", 
                    "enum": ["ready", "guidance_needed", "not_ready"],
                    "description": "Readiness level ('ready' for Senior/Mid, 'guidance_needed' for Junior/Mid)"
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
    A Custom ReAct Loop Agent that iteratively queries the Supabase database
    to find the best candidates for a given requirement.
    Uses OpenAI API directly (no LangChain).
    """

    def __init__(self):
        # Configure OpenAI Client (supports OpenRouter or standard OpenAI)
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = None
        
        # Check OpenRouter
        if not api_key:
            api_key = os.getenv("OPENROUTER_API_KEY")
            if api_key:
                base_url = "https://openrouter.ai/api/v1"
                self.model = "google/gemini-2.0-flash-001" # Default which works well for tool use
                # Or try "openai/gpt-4o-mini" on OpenRouter
        
        if not api_key:
             # Fallback to a warning instead of crash, maybe user fixes it later
             logger.warning("Missing API Key. agent will fail if run.")
             
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.db = SupabaseClient()
        # Default model selection logic
        if base_url:
             self.model = "openai/gpt-4o-mini" # Robust default for OpenRouter
        else:
             self.model = "gpt-4o-mini"
        
    def find_best_candidates(self, project_description: str) -> AgentMatchResult:
        """
        Main entry point. Runs the agent loop to find candidates.
        Returns AgentMatchResult with candidates and extracted criteria.
        """
        logger.info(f"🤖 Custom SQL Agent starting for project: {project_description}...")
        
        # System Prompt
        system_prompt = """
        You are an expert technical recruiter matching candidates from a database to a project description.
        
        Your Goal: Find the top 5-20 potential candidates. 
        PRIORITY: RECALL > PRECISION. It is better to return 20 loosely matched candidates than 0 perfect ones.
        
        Process:
        1. Analyze the Project Description.
        2. Start with BROAD filters (e.g., just 'python' or 'javascript'). Do not get too specific initially.
        3. Analyze results:
           - If > 20 candidates: Add domains or more specific tech to narrow down.
           - If < 5 candidates: REMOVE filters. Drop domains, drop specific libraries, lower the score.
           - If 0 candidates: Search primarily by the main programming language only.
        4. Repeat until you have 5-20 candidates.
        5. FINAL STEP: Return a JSON object with:
           - `candidates`: The list of IDs and basic info.
           - `requirements`: Summary of tech/domains found.
           - `vector_query`: A REFINED semantic search query. 
           
        CRITICAL: vector_query Instructions:
        - DO NOT just copy the project description.
        - DO NOT just list keywords.
        - PERSPECTIVE: Imagine you are a headhunter writing a "Search Persona". Describe the technical accomplishments, architectural experience, and problem-solving history the ideal candidate must have.
        - FOCUS on technical achievements and specific project complexities.
        - Example 1: For a "Fintech app with high security", use: "Engineer who has built secure, audit-ready financial transaction systems and handled complex compliance requirements."
        - Example 2: For a "Real-time chat with WebSockets", use: "Developer with experience in scaling real-time communication systems, managing websocket state, and ensuring message delivery at high concurrency."
        - Example 3: For "AI RAG pipeline", use: "AI Engineer specialized in building production-grade RAG systems, optimizing vector database retrieval models, and managing LLM context windows."
           
        Format:
           {
             "candidates": [...],
             "requirements": { "tech_stack": [...], "domains": [...], "seniority": "..." },
             "vector_query": "The optimized semantic search query (e.g., 'Experienced engineer who has optimized HLS video streaming for low-latency under high concurrent load')"
           }
           
        Important:
        - The Vector Search stage will do the semantic ranking using your `vector_query`.
        - `readiness_level` enum: 'ready', 'guidance_needed', 'not_ready'.
        - Always return the FINAL JSON object when finished.
        """

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Project Description:\n{project_description}"}
        ]

        # Agent Loop
        max_turns = 5
        candidates_found = []
        requirements_found = {}
        query_logs = []

        for turn in range(max_turns):
            logger.info(f"🔄 Turn {turn + 1}/{max_turns}")

            try:
                # 1. Call LLM
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=[SEARCH_CANDIDATES_TOOL],
                    tool_choice="auto",
                    temperature=0.2,
                )
                
                msg = response.choices[0].message
                messages.append(msg) # Add assistant message to history

                # 2. Check for Tool Calls
                if msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        function_name = tool_call.function.name
                        arguments = json.loads(tool_call.function.arguments)
                        
                        # Capture the filters used in the last successful search as "requirements"
                        if function_name == "search_candidates":
                            requirements_found = {
                                "tech_stack": arguments.get("tech_filter", []),
                                "domains": arguments.get("domain_filter", []),
                                "seniority": arguments.get("readiness_level", "Unknown")
                            }
                            # Log query logic
                            query_logs.append(f"Turn {turn+1}: Querying DB with {json.dumps(arguments)}")
                        
                        logger.info(f"🛠️ Agent calling {function_name}({arguments})")
                        
                        if function_name == "search_candidates":
                            # Execute DB Search
                            results = self._search_candidates(**arguments)
                            
                            # Add Result to History
                            tool_output = {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "name": function_name,
                                "content": json.dumps(results[:20]) # Limit context size
                            }
                            messages.append(tool_output)
                            
                            # Store potentially valid candidates
                            if results:
                                candidates_found = results
                                query_logs.append(f"   -> Found {len(results)} matches")
                                logger.info(f"   -> Found {len(results)} candidates")
                            else:
                                query_logs.append(f"   -> Found 0 matches")
                                logger.info(f"   -> Found 0 candidates")
                                
                else:
                    # 3. No tool call -> Final Answer
                    logger.info("🛑 Agent returned final response")
                    
                    # Extract JSON
                    data = self._extract_json(msg.content)
                    
                    if isinstance(data, dict) and "candidates" in data:
                        # New Format
                        final_cands = data["candidates"]
                        final_reqs = data.get("requirements", requirements_found)
                        logger.info(f"✅ Extracted {len(final_cands)} candidates and requirements")
                        
                        return AgentMatchResult(
                            candidates=self._to_candidate_matches(final_cands),
                            extracted_criteria=final_reqs,
                            vector_query=data.get("vector_query"),
                            query_logs=query_logs
                        )
                        
                    elif isinstance(data, list):
                        # Fallback to old list format
                        logger.warning("Agent returned list format (fallback)")
                        return AgentMatchResult(
                            candidates=self._to_candidate_matches(data),
                            extracted_criteria=requirements_found,
                            vector_query=None, # Fallback doesn't have it
                            query_logs=query_logs
                        )
                    
            except Exception as e:
                logger.error(f"Agent loop error: {e}")
                query_logs.append(f"Error: {str(e)}")
                break

        logger.warning("Agent loop finished. Returning best found candidates.")
        return AgentMatchResult(
            candidates=self._to_candidate_matches(candidates_found),
            extracted_criteria=requirements_found,
            vector_query=None,
            query_logs=query_logs
        )

    def _search_candidates(self, min_score=0, max_score=100, tech_filter=None, domain_filter=None, readiness_level=None, limit=20):
        """Helper to call SupabaseClient with lowercase normalization"""
        
        # Normalize
        if tech_filter:
            tech_filter = [t.lower() for t in tech_filter]
        if domain_filter:
            # Handle list vs string just in case
            if isinstance(domain_filter, str):
                domain_filter = [domain_filter]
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
        """Robus JSON extraction from text"""
        try:
            # 1. Try passing whole text
            return json.loads(text)
        except:
            pass
            
        try:
            # 2. Try markdown block
            import re
            match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL) # Match dict
            if match:
                return json.loads(match.group(1))
            
            match_list = re.search(r'```json\s*(\[.*?\])\s*```', text, re.DOTALL) # Match list
            if match_list:
                return json.loads(match_list.group(1))
            
            # 3. Try finding { ... } or [ ... ]
            match = re.search(r'\{.*?\}', text, re.DOTALL)
            if match:
                return json.loads(match.group())
                
            match_list = re.search(r'\[.*?\]', text, re.DOTALL)
            if match_list:
                return json.loads(match_list.group())
        except:
            pass
            
        return []

    def _to_candidate_matches(self, results: List[Dict]) -> List[CandidateMatch]:
        matches = []
        for r in results:
            try:
                # Handle cases where result is already a CandidateMatch (unlikely but safe)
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
                logger.warning(f"Failed to convert result to CandidateMatch: {e}")
        return matches
