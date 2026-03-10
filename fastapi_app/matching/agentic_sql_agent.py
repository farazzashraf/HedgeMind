"""
Agentic SQL Search Agent - Stage 1A
AI-controlled database search with iterative refinement
"""

import os
import logging
import json
from typing import List, Dict, Any, Optional
from openai import AsyncOpenAI
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Result from SQL search iteration"""
    candidates: List[Dict[str, Any]]
    query_explanation: str
    filters_used: Dict[str, Any]
    result_count: int
    quality_assessment: str


class AgenticSQLAgent:
    """
    AI agent that intelligently searches SQL database
    Dynamically adjusts search terms and filters based on results
    """
    
    def __init__(self):
        """Initialize with LLM client"""
        # if os.getenv("OPENROUTER_API_KEY"):
        #     logger.info("🔍 AgenticSQLAgent: Using OpenRouter")
        #     self.client = AsyncOpenAI(
        #         api_key=os.getenv("OPENROUTER_API_KEY"),
        #         base_url="https://openrouter.ai/api/v1"
        #     )
        #     self.model = "openai/gpt-oss-120b:free"
        if os.getenv("GROQ_API_KEY"):
            logger.info("🔍 AgenticSQLAgent: Using Groq")
            self.client = AsyncOpenAI(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            self.model = "openai/gpt-oss-120b"
        # else:
        #     logger.info("🔍 AgenticSQLAgent: Using Local Ollama")
        #     self.client = AsyncOpenAI(
        #         api_key="ollama",
        #         base_url="http://localhost:11434/v1"
        #     )
        #     self.model = "llama3.2"
        
        # Import database client
        try:
            from database import get_supabase_client
            self.db = get_supabase_client()
        except Exception as e:
            logger.error(f"Database init failed: {e}")
            self.db = None
        
        # Cache schema context
        self.schema_context = None
    
    async def _get_schema_context(self) -> str:
        """
        Query database to get actual schema information and sample data
        This gives the agent real context about what's in the database
        """
        if self.schema_context:
            return self.schema_context
        
        try:
            if not self.db:
                return "Database not available"
            
            # Get sample of tech_stack values (what technologies are actually stored)
            tech_query = self.db.client.from_('candidates').select('tech_stack').limit(20).execute()
            
            # Get sample of domain values
            domain_query = self.db.client.from_('candidates').select('domains').limit(20).execute()
            
            # Get sample of frameworks
            framework_query = self.db.client.from_('candidates').select('frameworks').limit(20).execute()
            
            # Get sample of primary_strengths
            strengths_query = self.db.client.from_('candidates').select('primary_strengths').limit(20).execute()
            
            # Get readiness_level enum values (if available via a separate query)
            # For now, document known values
            
            # Aggregate unique values
            all_tech = set()
            all_domains = set()
            all_frameworks = set()
            all_strengths = set()
            
            for row in (tech_query.data or []):
                if row.get('tech_stack'):
                    all_tech.update(row['tech_stack'])
            
            for row in (domain_query.data or []):
                if row.get('domains'):
                    all_domains.update(row['domains'])
            
            for row in (framework_query.data or []):
                if row.get('frameworks'):
                    all_frameworks.update(row['frameworks'])
            
            for row in (strengths_query.data or []):
                if row.get('primary_strengths'):
                    all_strengths.update(row['primary_strengths'])
            
            # Get count of candidates
            count_query = self.db.client.from_('candidates').select('id', count='exact').limit(1).execute()
            total_candidates = count_query.count if hasattr(count_query, 'count') else "Unknown"
            
            # Build context
            context = f"""
DATABASE SCHEMA CONTEXT:

Table: candidates
Total Candidates in Database: {total_candidates}

COLUMNS:
- id (UUID, Primary Key)
- vetted_score (INTEGER, 0-100) - AI-assessed technical quality score
- readiness_level (ENUM) - Values: "junior", "mid_level", "senior", "expert"
- supervision_level (ENUM) - How much guidance needed
- portfolio_quality (ENUM) - Quality of their portfolio/projects
- estimated_hourly_rate (NUMERIC)
- employment_type (TEXT) - e.g., 'Freelance', 'Full-time', 'Contract', 'Part-time' 
- is_available (BOOLEAN) - Whether the candidate is currently open to new work
- tech_stack (TEXT[]) - Array of technologies (e.g., ["Python", "FastAPI", "PostgreSQL"])
- frameworks (TEXT[]) - Array of frameworks
- domains (TEXT[]) - Array of experience domains
- best_for_projects (TEXT[]) - Types of projects they excel at
- primary_strengths (TEXT[]) - Key technical strengths
- project_count (INTEGER) - Number of projects analyzed
- repo_urls (TEXT[]) - GitHub repository URLs

ACTUAL VALUES IN DATABASE (samples):

Tech Stack Values (first 50):
{list(all_tech)[:50]}

Domain Values:
{list(all_domains)}

Framework Values (first 30):
{list(all_frameworks)[:30]}

Primary Strengths (first 30):
{list(all_strengths)[:30]}

IMPORTANT SEARCH NOTES:
1. Arrays are case-SENSITIVE by default in PostgreSQL
2. To search case-insensitively, use LOWERCASE versions of search terms
3. Database values may be stored as:
   - "Machine Learning" or "machine learning" or "ML"
   - "JavaScript" or "javascript" or "JS"
   - Always include multiple variations in your search!

EXAMPLE VARIATIONS TO INCLUDE:
- AI: ["AI", "ai", "Artificial Intelligence", "artificial intelligence", "ML", "ml"]
- Python: ["Python", "python", "PYTHON", "Py", "py"]
- React: ["React", "react", "ReactJS", "reactjs", "React.js"]
"""
            
            self.schema_context = context
            logger.info("✅ Schema context loaded successfully")
            return context
            
        except Exception as e:
            logger.error(f"Failed to fetch schema context: {e}")
            return f"Error loading schema: {str(e)}"
    
    async def search(
        self,
        job_description: str,
        job_title: str = "",
        max_iterations: int = 3,
        target_count: int = 50
    ) -> List[Dict[str, Any]]:
        """
        Agentically search database with iterative refinement
        
        Args:
            job_description: Job posting text
            job_title: Job title
            max_iterations: Maximum search attempts
            target_count: Target number of candidates
        
        Returns:
            List of candidate profiles from database
        """
        logger.info(f"🔍 Agentic SQL Search: '{job_title or job_description[:60]}...'")
        
        # Get real schema context from database
        schema_context = await self._get_schema_context()
        
        # Conversation history
        messages = []
        search_history = []
        
        # System prompt with schema context
        system_prompt = f"""You are an intelligent database search agent. Your job is to find the best candidate profiles from a SQL database based on job requirements.

{schema_context}

SEARCH STRATEGY:

1. CASE-INSENSITIVE MATCHING:
   ⚠️ CRITICAL: PostgreSQL text[] arrays are case-sensitive!
   
   SOLUTION: Include BOTH uppercase and lowercase variations:
   - "Python" → ["Python", "python", "PYTHON", "Py", "py"]
   - "ML" → ["ML", "ml", "Machine Learning", "machine learning"]
   - "AI" → ["AI", "ai", "Artificial Intelligence", "artificial intelligence"]
   
   ALWAYS provide 3-5 variations per term!

2. SYNONYM EXPANSION:
   Include related terms and abbreviations:
   - "Machine Learning" → ["ML", "ml", "Machine Learning", "machine learning", "Deep Learning", "deep learning"]
   - "JavaScript" → ["JavaScript", "javascript", "JS", "js", "Node.js", "nodejs", "TypeScript", "typescript"]
   - "Database" → ["Database", "database", "DB", "db", "SQL", "sql"]

3. INITIAL QUERY:
   - Extract core requirements from job description
   - Start with reasonable filters (not too strict)
   - Include 3-5 case variations + synonyms per term
   
4. EVALUATE RESULTS:
   - Too few results (<20)? → Relax filters, add more variations
   - Too many results (>100)? → Add more specific filters
   - Wrong skills? → Refine tech_stack array with better synonyms

5. REFINEMENT STRATEGIES:
   - Add more case variations if no results
   - Expand to related technologies (Python → Django, Flask, FastAPI)
   - Relax vetted_score threshold
   - Try broader domains
   - Check actual database values (provided above) for exact spellings

6. ITERATION:
   - Max {max_iterations} attempts
   - Target: {target_count} quality candidates
   - Stop when satisfied with results

JOB REQUIREMENTS:
Title: {job_title or "Not provided"}
Description: {job_description}

TOOLS AVAILABLE:
- query_database(filters): Execute SQL query with filters
- finalize_search(candidates): Return final candidate list

REMEMBER: ALWAYS include case variations and synonyms in tech_stack_terms and domain_terms!"""

        messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": f"Find the best candidates for this job. Start with your first database query. Remember to include case-insensitive variations!"
        })
        
        # Tool definitions
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "query_database",
                    "description": "Execute a SQL query on the candidates table with specified filters. IMPORTANT: Include case variations and synonyms in arrays!",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "min_vetted_score": {
                                "type": "integer",
                                "description": "Minimum vetted score (0-100). Typical ranges: Junior=50-60, Mid=60-75, Senior=75-85, Expert=85+"
                            },
                            "max_hourly_rate": {
                                "type": "integer",
                                "description": "Maximum hourly budget of the client (if specified in the job). Do not use if no budget is mentioned."
                            },
                            "employment_type": {
                                "type": "string",
                                "description": "Filter for 'contract' or 'full_time' if the client specifies a preference."
                            },
                            "tech_stack_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Array of technology terms (ANY match counts). MUST include case variations and synonyms! Example: ['Python', 'python', 'Py', 'py'] or ['ML', 'ml', 'Machine Learning', 'machine learning']"
                            },
                            "domain_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Array of domain terms (ANY match counts). Include variations! Example: ['AI/ML', 'AI', 'ai', 'ML', 'ml']"
                            },
                            "framework_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Array of framework terms to search (optional)"
                            },
                            "strength_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Array of primary_strengths terms to search (optional)"
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Maximum results to return (default: 100)"
                            },
                            "max_hourly_rate": {
                                "type": "number",
                                "description": "Maximum hourly rate allowed for this project."
                            },
                            "must_be_available": {
                                "type": "boolean",
                                "description": "If true, only return candidates who are currently available (is_available=true)"
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Explain why you chose these filters and what variations you included"
                            }
                        },
                        "required": ["reasoning"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "finalize_search",
                    "description": "Finalize the search and return the best candidates found",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "final_reasoning": {
                                "type": "string",
                                "description": "Explain why these candidates are the best match"
                            }
                        },
                        "required": ["final_reasoning"]
                    }
                }
            }
        ]
        
        # Iterative search loop
        current_candidates = []
        
        for iteration in range(max_iterations):
            logger.info(f"   Iteration {iteration + 1}/{max_iterations}")
            
            try:
                # Call LLM
                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.3
                )
                
                choice = response.choices[0]
                
                # Check for tool calls
                if choice.message.tool_calls:
                    # Add assistant message to history
                    messages.append(choice.message)
                    
                    # Process each tool call
                    for tool_call in choice.message.tool_calls:
                        function_name = tool_call.function.name
                        function_args = json.loads(tool_call.function.arguments)
                        
                        logger.info(f"   🔧 Tool: {function_name}")
                        logger.info(f"   📝 Reasoning: {function_args.get('reasoning', function_args.get('final_reasoning', ''))}")
                        
                        if function_name == "query_database":
                            # Execute database query
                            result = await self._execute_query(function_args)
                            current_candidates = result["candidates"]
                            
                            logger.info(f"   📊 Found: {len(current_candidates)} candidates")
                            
                            # Add result to messages
                            messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": json.dumps({
                                    "success": True,
                                    "result_count": len(current_candidates),
                                    "sample_candidates": [
                                        {
                                            "id": c["id"],
                                            "vetted_score": c.get("vetted_score"),
                                            "tech_stack": c.get("tech_stack", [])[:5],  # First 5 only
                                            "domains": c.get("domains", []),
                                            "frameworks": c.get("frameworks", [])[:3],
                                            "primary_strengths": c.get("primary_strengths", [])[:3]
                                        }
                                        for c in current_candidates[:3]  # Show top 3
                                    ],
                                    "message": f"Query returned {len(current_candidates)} candidates. Check if tech_stack matches what you searched for. If not, try different case variations or synonyms."
                                })
                            })
                            
                            search_history.append(result)
                        
                        elif function_name == "finalize_search":
                            # Agent is satisfied - return results
                            logger.info(f"✅ Agent finalized search: {function_args.get('final_reasoning', '')}")
                            return current_candidates
                
                else:
                    # No tool calls - agent gave up or errored
                    logger.warning("Agent did not use tools, returning current candidates")
                    return current_candidates
            
            except Exception as e:
                logger.error(f"Search iteration {iteration + 1} failed: {e}")
                if current_candidates:
                    return current_candidates
                continue
        
        # Max iterations reached
        logger.info(f"✅ Max iterations reached, returning {len(current_candidates)} candidates")
        return current_candidates
    
    async def _execute_query(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Execute SQL query with given filters"""
        try:
            if not self.db:
                return {"candidates": [], "error": "Database not available"}
            
            # query = self.db.client.from_('candidates').select('*')
            # 🚀 BASE QUERY: Only grab available candidates!
            query = self.db.client.from_('candidates').select('*').eq('is_available', True)
            
            # 🚀 APPLY NEW STRICT FILTERS
            max_rate = filters.get("max_hourly_rate")
            if max_rate:
                query = query.lte('estimated_hourly_rate', max_rate)

            emp_type = filters.get("employment_type")
            if emp_type:
                # Use ilike for case-insensitive matching (e.g., matches "freelance" or "Freelance")
                query = query.ilike('employment_type', f"%{emp_type}%")

            # Apply filters
            min_score = filters.get("min_vetted_score")
            if min_score:
                query = query.gte('vetted_score', min_score)
            
            # Tech stack filter
            tech_terms = filters.get("tech_stack_terms", [])
            if tech_terms:
                query = query.overlaps('tech_stack', tech_terms)
            
            # Dealbreaker Filters (New)
            max_rate = filters.get("max_hourly_rate")
            if max_rate:
                query = query.lte('estimated_hourly_rate', max_rate)
            
            must_available = filters.get("must_be_available")
            if must_available:
                query = query.eq('is_available', True)
            
            # Domain filter
            domain_terms = filters.get("domain_terms", [])
            if domain_terms:
                query = query.overlaps('domains', domain_terms)
            
            # Framework filter (optional)
            framework_terms = filters.get("framework_terms", [])
            if framework_terms:
                query = query.overlaps('frameworks', framework_terms)
            
            # Strengths filter (optional)
            strength_terms = filters.get("strength_terms", [])
            if strength_terms:
                query = query.overlaps('primary_strengths', strength_terms)
            
            limit = filters.get("limit", 100)
            query = query.order('vetted_score', desc=True).limit(limit)
            
            # Execute
            response = query.execute()
            candidates = response.data if response.data else []
            
            # Normalize IDs
            for c in candidates:
                if 'id' not in c and 'candidate_id' in c:
                    c['id'] = c['candidate_id']
            
            return {
                "candidates": candidates,
                "filters_used": filters,
                "result_count": len(candidates)
            }
            
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            return {
                "candidates": [],
                "error": str(e),
                "filters_used": filters
            }