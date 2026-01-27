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
        if os.getenv("GROQ_API_KEY"):
            logger.info("SQLAgent: ⚡ Using Cloud Groq (Llama-3)")
            self.client = OpenAI(
                api_key=os.getenv("GROQ_API_KEY"), 
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "llama-3.3-70b-versatile"
        elif os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"):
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
        The main agentic loop.
        """
        logger.info(f"🤖 Agentic SQL Search starting...")
        
        system_prompt = f"""
        You are an expert SQL Data Analyst and Recruiter.
        
        Your Goal: Find the best candidates for the given Project Description by writing and executing SQL queries.
        
        {self.schema_context}
        
        RULES:
        1. Always start by writing a SQL query to find relevant candidates. 
        2. Use the `execute_query` tool to run your SQL.
        3. If the query returns an error, analyze the error message and call `execute_query` again with the fixed SQL.
        4. PostgreSQL Specifics: 
           - Use `ILIKE` for case-insensitive matching.
           - If a column is an array (like tech_stack), use array operators like `@>` or `ANY`.
           - Example: `SELECT * FROM candidates WHERE 'python' = ANY(tech_stack)`
        5. Return the final list of candidates found.
        
        Project Description:
        "{project_description}"
        """

        messages = [{"role": "system", "content": system_prompt}]
        
        max_turns = 6
        candidates_found = {} # Dict[str, Any] for deduplication
        query_logs = []
        
        for turn in range(max_turns):
            logger.info(f"🔄 Turn {turn + 1}")
            
            try:
                # 1. Ask LLM
                response = self._call_llm(messages, tools=[EXECUTE_QUERY_TOOL])
                msg = response.choices[0].message
                messages.append(msg)

                # 2. Handle Tool Calls (SQL Execution)
                if msg.tool_calls:
                    for tool_call in msg.tool_calls:
                        if tool_call.function.name == "execute_query":
                            
                            # Parse SQL
                            try:
                                args = json.loads(tool_call.function.arguments)
                                sql_query = args["query"]
                                logger.info(f"📜 Executing SQL: {sql_query}")
                                query_logs.append(f"SQL: {sql_query}")
                            except:
                                error_msg = "Invalid JSON arguments for tool."
                                messages.append({
                                    "role": "tool", 
                                    "tool_call_id": tool_call.id, 
                                    "content": error_msg
                                })
                                continue

                            # Execute in DB
                            try:
                                db_results = self.db.execute_query(sql_query)
                                result_str = json.dumps(db_results, default=str)
                                
                                if len(result_str) > 5000:
                                    result_str = result_str[:5000] + "... (truncated)"
                                
                                logger.info(f"   -> Got {len(db_results) if db_results else 0} rows")
                                
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": result_str
                                })
                                
                                # Accumulate candidates
                                if db_results and isinstance(db_results, list):
                                    for r in db_results:
                                        c_id = r.get('candidate_id') or r.get('id')
                                        if c_id:
                                            candidates_found[c_id] = r
                                            
                                    logger.info(f"   -> Pool size: {len(candidates_found)} unique candidates")

                            except Exception as db_err:
                                logger.error(f"❌ DB Error: {db_err}")
                                query_logs.append(f"DB Error: {str(db_err)}")
                                messages.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": f"DATABASE ERROR: {str(db_err)}. Please correct your SQL query and try again."
                                })

                else:
                    # 3. No tool call? The LLM is done.
                    logger.info("🛑 LLM decided to finish.")
                    break
                    
            except Exception as e:
                logger.error(f"Agent Loop Panic: {e}")
                break

        # Final Parsing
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