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
EXECUTE_QUERY_TOOL = {
    "type": "function",
    "function": {
        "name": "execute_query",
        "description": "Executes a READ-ONLY SQL query on the candidates database. Use this to find candidates, check column values, or inspect table data.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The raw SQL query to execute (PostgreSQL dialect)."
                }
            },
            "required": ["query"]
        }
    }
}

class CustomSQLAgent:
    """
    A specific Agentic SQL Agent that:
    1. Fetches DB Schema on init.
    2. Writes its own SQL queries based on natural language requests.
    3. Self-corrects if the database returns an SQL error.
    """

    def __init__(self):
        self.client = None
        self.model = "gpt-4o-mini"
        self.db = SupabaseClient()
        
        # 1. Initialize LLM Client (Groq > OpenRouter > OpenAI > Ollama)
        self._init_llm_client()
        
        # 2. Fetch Schema Context (Run once on server start)
        self.schema_context = self._fetch_db_schema()
        logger.info(f"✅ SQL Agent initialized with schema context ({len(self.schema_context)} chars)")

    def _init_llm_client(self):
        """Setup the LLM client based on available env vars"""
        # if os.getenv("GROQ_API_KEY"):
        #     logger.info("SQLAgent: ⚡ Using Cloud Groq (Llama-3)")
        #     self.client = OpenAI(
        #         api_key=os.getenv("GROQ_API_KEY"), 
        #         base_url="https://api.groq.com/openai/v1",
        #     )
        #     self.model = "llama-3.3-70b-versatile"
        if os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"):
            logger.info("SQLAgent: ☁️ Using Cloud (OpenAI/OpenRouter)")
            api_key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY")
            base_url = "https://openrouter.ai/api/v1" if os.getenv("OPENROUTER_API_KEY") else None
            self.client = OpenAI(api_key=api_key, base_url=base_url)
            if os.getenv("OPENROUTER_API_KEY"):
                self.model = "openai/gpt-oss-120b" 
        else:
            logger.info("SQLAgent: 🦙 Using Local Ollama")
            self.client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
            self.model = "deepseek-r1" # Assumes a SQL-tuned local model

    def _fetch_db_schema(self) -> str:
        """
        Runs a query to extract table names and columns to feed into the System Prompt.
        """
        try:
            # Query the information_schema
            schema_query = """
            SELECT table_name, column_name, data_type 
            FROM information_schema.columns 
            WHERE table_schema = 'public' 
            AND table_name IN ('candidates')
            """
            
            # Using execute_query from SupabaseClient
            results = self.db.execute_query(schema_query)
            
            if not results:
                return "Schema information unavailable. Assume table 'candidates' exists."

            # Format into a readable string for the LLM
            formatted_schema = "Database Schema:\n"
            current_table = ""
            for row in results:
                t_name = row.get('table_name')
                c_name = row.get('column_name')
                d_type = row.get('data_type')
                
                if t_name != current_table:
                    formatted_schema += f"\nTable: {t_name}\n"
                    current_table = t_name
                formatted_schema += f" - {c_name} ({d_type})\n"
                
            return formatted_schema

        except Exception as e:
            logger.error(f"Failed to fetch schema: {e}")
            return "Error fetching schema. Assume table 'candidates' with standard columns."

    def _call_llm(self, messages, tools=None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": 0
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
            
        return self.client.chat.completions.create(**kwargs)

    def find_best_candidates(self, project_description: str) -> AgentMatchResult:
        """
        Agentic loop that progressively simplifies queries.
        Returns empty if no real matches found.
        """
        logger.info(f"🤖 Agentic SQL Search starting...")
        
        system_prompt = f"""
    You are an expert SQL Data Analyst and Recruiter.

    **Goal**: Find candidates that ACTUALLY match the project requirements. If no matches exist, that's fine - return empty.

    {self.schema_context}

    **Database Enum Definitions**
    - readiness_level: 'ready', 'guidance_needed', 'not_ready', 'early_stage'
    - supervision_level: 'independent', 'standard', 'active_mentorship', 'learning_focused'
    - portfolio_quality: 'exceptional', 'strong', 'competent', 'junior', 'developing'

    **QUERY STRATEGY**:
    1. **First try**: Match tech_stack + domains + frameworks specifically
    2. **If 0 results**: Try just tech_stack (broader)
    3. **If still 0**: Try just domains
    4. **If still 0**: Give up and return empty - DON'T force unrelated results

    **PostgreSQL Array Matching (CRITICAL)**:
    - ❌ WRONG: `'Python' ILIKE ANY(tech_stack)` (ILIKE doesn't work with ANY)
    - ✅ CORRECT: `tech_stack::text ILIKE '%python%'` (cast to text first)
    - ✅ ALSO OK: `'Python' = ANY(tech_stack)` (exact case-sensitive match)

    **Examples**:
    ```sql
    -- Specific match (try first)
    SELECT * FROM candidates 
    WHERE tech_stack::text ILIKE '%python%' 
    AND domains::text ILIKE '%machine learning%'
    AND frameworks::text ILIKE '%lightgbm%'
    ORDER BY vetted_score DESC
    LIMIT 20;

    -- Broader (if above returns 0)
    SELECT * FROM candidates 
    WHERE tech_stack::text ILIKE '%python%'
    ORDER BY vetted_score DESC
    LIMIT 20;

    -- Domain-only fallback
    SELECT * FROM candidates 
    WHERE domains::text ILIKE '%machine learning%'
    ORDER BY vetted_score DESC
    LIMIT 20;
    ```

    **IMPORTANT**: Do NOT return random candidates. If queries return 0 results, accept it and finish.

    **Project Description**: {project_description}
    """

        messages = [{"role": "system", "content": system_prompt}]
        
        max_turns = 6
        candidates_found = {}
        query_logs = []
        empty_result_count = 0
        
        for turn in range(max_turns):
            logger.info(f"🔄 Turn {turn + 1} (Empty streak: {empty_result_count})")
            
            try:
                # Ask LLM
                response = self._call_llm(messages, tools=[EXECUTE_QUERY_TOOL])
                msg = response.choices[0].message
                messages.append(msg)

                # Handle Tool Calls
                if msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call.function.name == "execute_query":
                            
                            # Parse SQL
                            try:
                                args = json.loads(tool_call.function.arguments)
                                sql_query = args["query"]
                                logger.info(f"📜 SQL: {sql_query[:150]}...")
                                query_logs.append(f"SQL: {sql_query}")
                            except:
                                messages.append({
                                    "role": "tool", 
                                    "tool_call_id": tool_call.id, 
                                    "content": "Invalid JSON in function arguments"
                                })
                                continue

                            # Execute Query
                            try:
                                db_results = self.db.execute_query(sql_query)
                                result_count = len(db_results) if db_results else 0
                                
                                logger.info(f"   -> {result_count} rows returned")
                                
                                # Track empty results
                                if result_count == 0:
                                    empty_result_count += 1
                                    feedback = f"Query returned 0 results (attempt {empty_result_count}). Try simplifying: remove strict filters, use broader tech_stack::text ILIKE '%keyword%' matching, or try domain-only search."
                                else:
                                    empty_result_count = 0  # Reset on success
                                    feedback = json.dumps(db_results, default=str)
                                    if len(feedback) > 5000:
                                        feedback = feedback[:5000] + "... (truncated)"
                                
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": feedback
                                })
                                
                                # Store candidates
                                if db_results:
                                    for r in db_results:
                                        c_id = r.get('candidate_id') or r.get('id')
                                        if c_id:
                                            candidates_found[c_id] = r
                                    logger.info(f"   -> Total pool: {len(candidates_found)} candidates")

                            except Exception as db_err:
                                logger.error(f"❌ DB Error: {db_err}")
                                empty_result_count += 1
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": f"DATABASE ERROR: {str(db_err)}. Fix the SQL syntax (hint: use tech_stack::text ILIKE for arrays) and retry."
                                })

                else:
                    # LLM finished
                    logger.info("🛑 LLM finished")
                    break
                    
            except Exception as e:
                logger.error(f"Loop error: {e}")
                break

        # Return whatever was found (could be empty)
        final_count = len(candidates_found)
        if final_count == 0:
            logger.warning("⚠️ No candidates matched the criteria")
        else:
            logger.info(f"🎯 Found {final_count} matching candidates")
        
        return AgentMatchResult(
            candidates=self._to_candidate_matches(list(candidates_found.values())),
            extracted_criteria={},
            vector_query=project_description,
            query_logs=query_logs
        )
    def _to_candidate_matches(self, results: List[Dict]) -> List[CandidateMatch]:
        """Convert raw DB rows into pydantic models"""
        matches = []
        if not results: return []
        
        for r in results:
            try:
                matches.append(CandidateMatch(
                    candidate_id=r.get('candidate_id') or r.get('id'),
                    vetted_score=r.get('vetted_score', 0),
                    tech_stack=r.get('tech_stack', []),
                    domains=r.get('domains', []),
                    readiness_level=r.get('readiness_level', "Unknown"),
                ))
            except Exception:
                continue
        return matches

    # 👇 THIS IS THE MISSING METHOD 👇
    def extract_requirements(self, job_description: str, job_title: str = "") -> Dict[str, Any]:
        """
        Extract structured requirements from a job description using LLM.
        """
        logger.info("🔍 Extracting job requirements...")
        
        system_prompt = """You are an expert technical recruiter analyzing job postings.

Extract the following from the job description:

1. **required_skills**: List of specific technologies, languages, frameworks, and tools mentioned or implied.
   Examples: React, Python, PostgreSQL, AWS, Docker, GraphQL, TypeScript
   
2. **required_domains**: List of industry domains or application areas.
   Examples: Fintech, E-commerce, Healthcare, SaaS, AI/ML, Mobile, DevOps
   
3. **seniority_level**: The experience level required. Must be one of:
   - "junior" (0-2 years, entry level)
   - "mid" (2-5 years)
   - "senior" (5+ years, lead individual contributor)
   - "lead" (team lead, architect level)

Return ONLY valid JSON in this exact format:
{
    "required_skills": ["skill1", "skill2"],
    "required_domains": ["domain1", "domain2"],
    "seniority_level": "mid"
}

Be thorough - extract ALL technologies mentioned, even if only briefly referenced."""

        user_content = f"""Job Title: {job_title}

Job Description:
{job_description}"""

        try:
            response = self._call_llm([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ])
            
            content = response.choices[0].message.content.strip()
            
            # Clean markdown code blocks if present
            content = re.sub(r"```json\s*", "", content)
            content = re.sub(r"```\s*", "", content)
            
            # Parse JSON
            start = content.find("{")
            end = content.rfind("}") + 1
            if start != -1 and end > start:
                content = content[start:end]
            
            result = json.loads(content)
            
            # Validate and normalize
            valid_seniority = ["junior", "mid", "senior", "lead"]
            if result.get("seniority_level", "").lower() not in valid_seniority:
                result["seniority_level"] = "mid"  # Default
            else:
                result["seniority_level"] = result["seniority_level"].lower()
            
            # Ensure arrays
            result["required_skills"] = result.get("required_skills", []) or []
            result["required_domains"] = result.get("required_domains", []) or []
            
            logger.info(f"✅ Extracted: {len(result['required_skills'])} skills, {len(result['required_domains'])} domains, level={result['seniority_level']}")
            return result
            
        except Exception as e:
            logger.error(f"❌ Extraction failed: {e}")
            return {
                "required_skills": [],
                "required_domains": [],
                "seniority_level": "mid"
            }