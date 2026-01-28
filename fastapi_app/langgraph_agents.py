"""
LangGraph-based Multi-Agent Workflow for Vetted.ai
Implements the 6-agent assessment system using LangGraph and LangChain
Enhanced with structured logging, progress tracking, and error resilience
"""

# Standard library imports
import json
import logging
import os
import re
import time
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

# Third-party imports
import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, SecretStr
from pathlib import Path

# Local imports
from adalflow.core.types import Document

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler('vetted_assessment.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

# Load environment variables
dotenv_path = Path(__file__).parent.parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path, override=True)
    logger.info(f"✅ Loaded environment from {dotenv_path}")
else:
    load_dotenv(override=True)
    logger.warning(f"⚠️ .env not found at {dotenv_path}, falling back to default search")

# ============================================================================
# IMPORTS & CLIENT INITIALIZATION
# ============================================================================

try:
    from api.tools.embedder import get_embedder
except ImportError as e:
    logger.critical(f"CRITICAL: Could not import embedder. Error: {e}")
    sys.exit(1)

# Database imports
try:
    from database import get_supabase_client, get_qdrant_client
    DATABASE_AVAILABLE = True
    logger.info("✅ Database clients available (Supabase + Qdrant)")
except ImportError as e:
    logger.warning(f"Database clients not available: {e}. Data will not be persisted.")
    DATABASE_AVAILABLE = False


# ============================================================================
# HELPER FUNCTIONS & TOOLS
# ============================================================================

# Global cache for database clients to avoid redundant connection/index checks
_QDRANT_CLIENT_CACHE = None
_GP_EMBEDDER_CACHE = None

def qdrant_retrieve(
    query: str,
    candidate_id: Optional[str] = None,
    project_id: Optional[str] = None,
    top_k: int = 5, 
    score_threshold: float = 0.1, 
    file_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity."""
    global _QDRANT_CLIENT_CACHE, _GP_EMBEDDER_CACHE
    try:
        if not DATABASE_AVAILABLE:
            return []

        if _GP_EMBEDDER_CACHE is None:
             _GP_EMBEDDER_CACHE = get_embedder(embedder_type="ollama")
        
        query_vec = _GP_EMBEDDER_CACHE(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(query_vec.data[0], 'embedding') else query_vec.data

        if _QDRANT_CLIENT_CACHE is None:
            _QDRANT_CLIENT_CACHE = get_qdrant_client()
            
        results = _QDRANT_CLIENT_CACHE.search_repo_documents(
            query_embedding=query_vec,
            limit=top_k,
            score_threshold=score_threshold,
            candidate_id=candidate_id,
            project_id=project_id,
            file_type=file_type
        )
        return results
    except Exception as e:
        logger.error(f"Qdrant retrieval error: {e}")
        return []

# ============================================================================
# STATE SCHEMA
# ============================================================================

class ProjectAnalysisState(BaseModel):
    project_id: str
    repo_url: str
    docs: List[Document] = Field(default_factory=list)
    blueprint: str = ""
    questions: List[str] = Field(default_factory=list)
    evidence: str = ""
    report: str = ""
    files_used: set = Field(default_factory=set)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


class CandidateAssessmentState(BaseModel):
    candidate_id: str
    repo_urls: List[str] = Field(default_factory=list)
    projects: List[ProjectAnalysisState] = Field(default_factory=list)
    biography: str = ""
    encoded_data: Dict[str, Any] = Field(default_factory=dict)
    final_report: str = ""
    current_phase: str = "input"
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


# ============================================================================
# LANGGRAPH AGENTS
# ============================================================================

class LangGraphAgents:
    """LangGraph-based multi-agent orchestration system."""

    def __init__(self) -> None:
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

        # Determine initial provider based on available keys
        self.provider_order = ["openrouter", "groq", "ollama"]
        self.provider = "ollama" # Default fallback
        
        if self.openrouter_key:
            self.provider = "openrouter"
        elif self.groq_key:
            self.provider = "groq"
            
        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 2
        logger.info(f"🚀 Initial LLM provider: {self.provider}")
        
        self._init_llm_clients()

    def _init_llm_clients(self):
        # Configuration per provider
        if self.provider == "openrouter":
            self.model = "openai/gpt-oss-120b"
            self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
            self.supported_model = "openai/gpt-oss-120b"
            self.fallback_model = "mistralai/devstral-2512:free"
            base_url = "https://openrouter.ai/api/v1"
            api_key = self.openrouter_key
        elif self.provider == "groq":
            self.model = "llama-3.3-70b-versatile"
            self.reasoning_model = "openai/gpt-oss-120b"
            self.supported_model = "openai/gpt-oss-120b"
            self.fallback_model = "llama-3.3-70b-versatile"
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.groq_key
        else:
            self.model = "MFDoom/deepseek-r1-tool-calling"
            self.reasoning_model = "deepseek-r1"
            self.supported_model = "MFDoom/deepseek-r1-tool-calling"
            self.fallback_model = "MFDoom/deepseek-r1-tool-calling"
            base_url = self.ollama_url
            api_key = "ollama"

        self.llm_primary = ChatOpenAI(model=self.model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_reasoning = ChatOpenAI(model=self.reasoning_model, api_key=api_key, base_url=base_url, temperature=0.2, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_supported = ChatOpenAI(model=self.supported_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_fallback = ChatOpenAI(model=self.fallback_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})

    def _switch_to_next_provider(self) -> bool:
        """Attempts to switch to the next available provider in the chain."""
        current = self.provider_index
        for i in range(current + 1, len(self.provider_order)):
            candidate = self.provider_order[i]
            
            # Check for keys before switching
            if candidate == "openrouter" and not self.openrouter_key: continue
            if candidate == "groq" and not self.groq_key: continue
            
            # if candidate == "ollama": 
            #     logger.info("⚠️ Falling back to local Ollama")

            self.provider = candidate
            self.provider_index = i
            logger.warning(f"🔄 Switching LLM provider to: {self.provider}")
            self._init_llm_clients()
            return True
        
        logger.error("❌ No more LLM providers available.")
        return False

    def _invoke_llm(self, agent_type: str, messages, config: dict = None, tools: list = None):
        def call_once():
            attr = {
                "primary": "llm_primary",
                "reasoning": "llm_reasoning",
                "supported": "llm_supported",
                "fallback": "llm_fallback",
            }.get(agent_type, "llm_primary")
            llm = getattr(self, attr)
            if config: llm = llm.with_config(config)
            if tools: llm = llm.bind_tools(tools)
            return llm.invoke(messages, stream=False)

        try:
            response = call_once()
            if hasattr(response, 'content') and isinstance(response.content, str):
                # Clean <think> tags from DeepSeek R1 models
                content = re.sub(r'(?i)<think>.*?</think>', '', response.content, flags=re.DOTALL)
                content = re.sub(r'(?i).*?</think>', '', content, flags=re.DOTALL)
                response.content = content.strip()
            return response 
        except Exception as e:
            error_str = str(e).lower()
            
            # CHECK 1: Credit / Token Limit Issues (402)
            if "402" in error_str or "payment_required" in error_str or "credits" in error_str:
                logger.warning(f"💰 Provider {self.provider} rejected due to payment/credits: {e}")
                
                if self._switch_to_next_provider():
                     return self._invoke_llm(agent_type, messages, config, tools)
                else:
                    # Last ditch effort: Try current provider with tiny context
                    logger.warning("📉 Trying last resort: Reducing max_tokens to 512")
                    self._init_llm_clients(override_max_tokens=512)
                    try:
                        return call_once()
                    except:
                        raise e

            # CHECK 2: Retryable Errors (Rate Limit, Server Error)
            is_retryable = ("rate_limit" in error_str or "429" in error_str or "500" in error_str or "503" in error_str)
            if is_retryable and self._switch_to_next_provider():
                return self._invoke_llm(agent_type, messages, config, tools)
            else:
                raise e

    def _get_llm(self, agent_type: str = "primary", temperature: float = None):
        class LLMProxy:
            def __init__(self, parent, type_):
                self.parent = parent
                self.type = type_
                self._config = {}
                self._tools = []
            def with_config(self, cfg): self._config = cfg; return self
            def bind_tools(self, tools): self._tools = tools; return self
            def invoke(self, msgs): return self.parent._invoke_llm(self.type, msgs, config=self._config, tools=self._tools)
        
        proxy = LLMProxy(self, agent_type)
        if temperature: proxy.with_config({"temperature": temperature})
        return proxy

    # =========================================================================
    # AGENT 1: ARCHITECT
    # =========================================================================
    def architect_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        start_time = time.time()
        logger.info(f"🏗️ Agent 1: Architect - Processing {state.repo_url}")
        try:
            file_tree = "\n".join([d.meta_data.get('file_path', '') for d in state.docs])
            readme = next((d.text for d in state.docs if 'README' in d.meta_data.get('file_path', '')), "No README found")
            
            system_prompt = """You are a Lead Systems Architect reviewing a codebase structure.
        
        Your goal is to list specific TECHNICAL CLAIMS that need verification.
        Analyze the file tree and README to identify complex patterns, libraries, or architectural choices.
        
        OUTPUT FORMAT:
        - Architecture: (e.g., "Uses Clean Architecture with domain isolation")
        - Security: (e.g., "Claims to handle JWT refresh tokens")
        - Performance: (e.g., "Mentions Redis caching strategy")
        - Database: (e.g., "Uses Supabase with Row Level Security")
        
        Do NOT write a general summary. List specific items that can be proven True or False."""
            user_prompt = f"PORTFOLIO STRUCTURE:\n{file_tree}\n\nREADME:\n{readme}\n\nCreate Technical Skills Profile."
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            
            response = self._get_llm("primary").invoke(messages)
            state.blueprint = response.content
            logger.info(f"✅ Blueprint generated in {time.time() - start_time:.2f}s")
            return state
        except Exception as e:
            logger.error(f"❌ Architect node failed: {e}"); raise

    # =========================================================================
    # AGENT 2: INVESTIGATOR (Combined Detective + Analyst)
    # =========================================================================
    def investigator_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Combined Detective + Analyst: Adaptively investigates codebase claims.
        """
        start_time = time.time()
        logger.info(f"🔍 Agent 2: Investigator - Investigating {state.project_id}")
        
        # Track all searches for logging
        search_log = []
        
        @tool
        def search_codebase(query: str) -> str:
            """Search the project codebase for evidence. 
            Args:
                query: The keyword or code snippet to search for (e.g., "JWT", "Redis cache", "pytest")
            """
            cid = state.metadata.get('candidate_id')
            pid = state.project_id
            
            # LOG: Question being asked
            logger.info(f"    📝 Q{len(search_log)+1}: Searching for '{query}'")

            results = qdrant_retrieve(
                query=query, 
                project_id=pid, 
                candidate_id=cid,
                top_k=5,            
                score_threshold=0.1
            )
            
            if results:
                # LOG: Answer summary
                files_found = [r.get('file_path', 'unknown') for r in results]
                logger.info(f"    ✅ A{len(search_log)+1}: Found {len(results)} matches in: {', '.join(files_found[:3])}")
                
                formatted = []
                for r in results:
                    path = r.get('file_path', 'unknown')
                    state.files_used.add(path)
                    code_snippet = r.get('text', '')[:1000]
                    formatted.append(f"File: {path}\nContent:\n{code_snippet}")
                
                # Store in search log
                search_log.append({
                    "query": query,
                    "found": True,
                    "file_count": len(results),
                    "files": files_found
                })
                    
                return "\n---\n".join(formatted)
            else:
                # LOG: No results
                logger.info(f"    ❌ A{len(search_log)+1}: No matches found for '{query}'")
                
                search_log.append({
                    "query": query,
                    "found": False,
                    "file_count": 0,
                    "files": []
                })
                
                return "No matching code found."
        
        llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])
        
        system_prompt = """You are a Code Auditor performing technical verification.

INPUT: A technical blueprint listing claims about a codebase.
TOOL: search_codebase(query) - semantic search returning file paths + code snippets.

INVESTIGATION PROTOCOL:
1. Read the blueprint and identify 10-15 TESTABLE claims (e.g., "Uses Redis for caching")
2. For each claim, perform 1-2 searches with specific questions
3. Record findings in this EXACT format:

   CLAIM: [Original statement from blueprint]
   SEARCH: [Question(s) used]
   FINDING: [Quote file path + relevant code snippet, OR "No evidence found"]
   VERDICT: [VERIFIED / PARTIAL / NOT FOUND]

SEARCH STRATEGY:
- Use concrete terms: "Redis", "cache", "JWT", "test", "docker"
- Avoid generic terms: "architecture", "implementation", "code quality"
- If first search fails, try ONE alternate keyword, then move on
- Maximum 2 searches per claim

STOPPING RULES:
- After investigating 5 claims, OR
- After 10 total searches, OR  
- When no more testable claims remain

EXAMPLES:

Bad Search: search_codebase("architecture patterns")  # Too vague
Good Search: search_codebase("is this a factory pattern")

Bad Verdict: "The code seems to implement auth well"  # Subjective
Good Verdict: "VERIFIED: auth.py implements JWT validation at line 47"

OUTPUT FORMAT:
Return ONLY the investigation results in the format above. No preamble."""
        
        history = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"BLUEPRINT:\n{state.blueprint}\n\nBegin investigation.")
        ]
        
        # LOG: Starting investigation
        logger.info(f"    📋 Blueprint to investigate:\n{state.blueprint[:300]}...")
        
        search_count = 0
        max_searches = 10
        
        for turn in range(15):  # Max 15 turns (allows for retries)
            # Safety valve: Stop if context gets too long
            if len(history) > 25:
                logger.warning(f"⚠️ Investigation exceeded context limit at turn {turn+1}")
                logger.info(f"   📋 Completed searches: {[s['query'] for s in search_log]}")
                final_msg = HumanMessage(content="SYSTEM: Maximum turns reached. Summarize all findings now in the specified format.")
                history.append(final_msg)
                final = llm_with_tools.invoke(history)
                state.evidence = final.content
                break
            
            try:
                ai_msg = llm_with_tools.invoke(history)
            except Exception as e:
                logger.error(f"❌ LLM invocation failed: {e}")
                state.evidence = "Investigation failed due to LLM error."
                break
                
            history.append(ai_msg)
            
            # Check if agent is done (no tool calls)
            if not ai_msg.tool_calls:
                # LOG: Agent reached conclusion
                logger.info(f"    🏁 Investigation complete: Agent provided final analysis after {search_count} searches")
                state.evidence = ai_msg.content
                break
            
            # Execute tool calls
            for tool_call in ai_msg.tool_calls:
                if tool_call.get("name") == "search_codebase":
                    search_count += 1
                    
                    # Hard limit on searches
                    if search_count > max_searches:
                        logger.warning(f"⚠️ Search limit ({max_searches}) reached after turn {turn+1}")
                        logger.info(f"   📋 Searches performed: {[s['query'] for s in search_log]}")
                        final_msg = HumanMessage(content="SYSTEM: Search budget exhausted. Finalize your report with current findings.")
                        history.append(final_msg)
                        final = llm_with_tools.invoke(history)
                        state.evidence = final.content
                        return state
                    
                    try:
                        result = search_codebase.invoke(tool_call)
                        history.append(ToolMessage(content=result, tool_call_id=tool_call.get("id")))
                    except Exception as e:
                        error_msg = f"Search error: {e}"
                        logger.warning(f"⚠️ {error_msg}")
                        history.append(ToolMessage(content=error_msg, tool_call_id=tool_call.get("id")))
        
        duration = time.time() - start_time
        
        # LOG: Final investigation summary
        successful_searches = sum(1 for s in search_log if s["found"])
        logger.info(f"✅ Investigator completed in {duration:.2f}s")
        logger.info(f"   📊 Statistics: {search_count} searches, {successful_searches} found results, {search_count - successful_searches} found nothing")
        
        # Store search log in metadata for debugging
        if "search_history" not in state.metadata:
            state.metadata["search_history"] = []
        state.metadata["search_history"].extend(search_log)
        
        return state

    # =========================================================================
    # AGENT 3: REPORTER
    # =========================================================================
    def reporter_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        start_time = time.time()
        logger.info(f"📋 Agent 3: Reporter - Generating report for {state.project_id}")
        try:
            system_prompt = """You are a Technical Auditor writing a final compliance report.
        
        INPUTS:
        1. Blueprint: What the code *claimed* to do.
        2. Evidence: What the Investigator *actually found* in the code.
        
        YOUR JOB:
        Compare the claims vs. the evidence.
        
        RULES:
        1. STRICTLY FACTUAL: Do not use adjectives like "passionate," "enthusiastic," or "great communicator." You have not met the human.
        2. VERDICT BASED: For each claim, state if it is "Verified," "Partially Verified," or "Unsubstantiated."
        3. If evidence is missing, explicitly state: "Code implementation not found."
        
        Tone: Professional, clinical, and objective."""
            user_prompt = f"TECHNICAL PROFILE:\n{state.blueprint}\n\nEVIDENCE:\n{state.evidence}\n\nWrite Client Report."
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            response = self._get_llm("primary").invoke(messages)
            state.report = response.content
            logger.info(f"✅ Report generated in {time.time() - start_time:.2f}s")
            return state
        except Exception as e:
            logger.error(f"❌ Reporter node failed: {e}"); raise

    # =========================================================================
    # AGENT 4: BIOGRAPHER
    # =========================================================================
    def biographer_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        logger.info("✍️ Agent 4: Biographer - Synthesizing narrative")
        project_reports = "\n\n".join([f"## Project {i+1}: {p.repo_url}\n{p.report}" for i, p in enumerate(state.projects)])
        system_prompt = """You are a CTO looking for patterns in a developer's work history.
        You have reports from multiple projects.
        
        Identify the EVOLUTION and CONSISTENCY of the candidate:
        1. Do they consistently use the same stack, or do they adapt tools to the problem?
        2. Is there a recurring weakness? (e.g., "Consistently skips writing tests in all 3 projects")
        3. Is there a recurring strength? (e.g., "Strong focus on security across all repos")
        
        Write an Executive Narrative focusing on technical habits and maturity."""
        user_prompt = f"REPORTS:\n{project_reports}\n\nWrite Executive Narrative."
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = self._get_llm("primary").invoke(messages)
        state.biography = response.content
        logger.info("✅ Narrative created")
        return state

    # =========================================================================
    # AGENT 5: ENCODER
    # =========================================================================
    def encoder_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        logger.info("🔢 Agent 5: Encoder - Extracting structured data")
        context = f"BIO:\n{state.biography}\nREPORTS:\n{json.dumps([p.report for p in state.projects])}"
        
        # Valid enum values
        VALID_READINESS_LEVELS = ['ready', 'guidance_needed', 'not_ready', 'early_stage']
        VALID_SUPERVISION_LEVELS = ['independent', 'standard', 'active_mentorship', 'learning_focused']
        VALID_PORTFOLIO_QUALITY = ['exceptional', 'strong', 'competent', 'junior', 'developing']
        
        system_prompt = """You are a Data Extraction Specialist. 
Extract structured data from the candidate's analysis. Return STRICT JSON only.

JSON SCHEMA:
{
    "vetted_score": <int 0-100>,
    "readiness_level": <enum: "ready" | "guidance_needed" | "not_ready" | "early_stage">,
    "supervision_level": <enum: "independent" | "standard" | "active_mentorship" | "learning_focused">,
    "portfolio_quality": <enum: "exceptional" | "strong" | "competent" | "junior" | "developing">,
    "estimated_hourly_rate": <number 15-150>,
    "primary_strengths": [<str>],
    "tech_stack": [<str>],
    "domains": [<str>],
    "frameworks": [<str>],
    "best_for_projects": [<str>]
}

DEFINITIONS & RULES:
- vetted_score: 0-100 technical competency score based on code evidence.
- supervision_level: 'independent' (Lead), 'standard' (Senior), 'active_mentorship' (Mid), 'learning_focused' (Junior).
- portfolio_quality: 'exceptional' (Top 1%), 'strong' (Top 10%), 'competent' (Avg), 'junior' (Beginner).
- primary_strengths: List exactly 3-5 DISTINCT technical or architectural strengths found in the code (e.g., "Event-Driven Architecture", "High Test Coverage", "Clean API Design"). AVOID generic terms like "Hard working".
- best_for_projects: Specific project types (e.g., "MVP Development", "Legacy Migration", "High-Scale Systems").
- estimated_hourly_rate: Fair market rate USD based on quality.

CRITICAL VALIDATION:
1. readiness_level, supervision_level, and portfolio_quality MUST match their specific enums exactly.
2. primary_strengths must be specific and evidence-based.
3. Do not include Markdown formatting (```json) in output."""
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=context)]
        response = self._get_llm("reasoning").invoke(messages)
        
        try:
            # Clean response
            content = re.sub(r"```json\s*|```\s*", "", response.content)
            start, end = content.find("{"), content.rfind("}")
            if start != -1 and end != -1: content = content[start:end+1]
            
            state.encoded_data = json.loads(content)
            
            # --- VALIDATION & NORMALIZATION ---
            
            # 1. Readiness Level
            raw_ready = state.encoded_data.get("readiness_level", "").lower().replace(" ", "_")
            if raw_ready not in VALID_READINESS_LEVELS:
                logger.warning(f"Invalid readiness '{raw_ready}', defaulting to 'guidance_needed'")
                state.encoded_data["readiness_level"] = "guidance_needed"
            else:
                state.encoded_data["readiness_level"] = raw_ready

            # 2. Supervision Level
            raw_super = state.encoded_data.get("supervision_level", "").lower().replace(" ", "_")
            if raw_super not in VALID_SUPERVISION_LEVELS:
                state.encoded_data["supervision_level"] = "active_mentorship"
            else:
                state.encoded_data["supervision_level"] = raw_super
                
            # 3. Portfolio Quality
            raw_quality = state.encoded_data.get("portfolio_quality", "").lower()
            if raw_quality not in VALID_PORTFOLIO_QUALITY:
                state.encoded_data["portfolio_quality"] = "competent"
            else:
                state.encoded_data["portfolio_quality"] = raw_quality

            # 4. Primary Strengths Safety Check
            if "primary_strengths" not in state.encoded_data or not isinstance(state.encoded_data["primary_strengths"], list):
                state.encoded_data["primary_strengths"] = []
                
            # 5. Hourly Rate (Normalize)
            try:
                rate = float(state.encoded_data.get("estimated_hourly_rate", 30))
                state.encoded_data["estimated_hourly_rate"] = max(15, min(150, rate))
            except:
                state.encoded_data["estimated_hourly_rate"] = 30.0

        except Exception as e:
            logger.error(f"JSON parse failed: {e}")
            # Fallback data structure
            state.encoded_data = {
                "error": "parse_failed",
                "vetted_score": 50,
                "readiness_level": "guidance_needed",
                "supervision_level": "active_mentorship",
                "portfolio_quality": "competent",
                "estimated_hourly_rate": 30.0,
                "primary_strengths": ["Code Analysis Inconclusive"],
                "tech_stack": [],
                "domains": []
            }
            
        logger.info(f"✅ Data extracted: Score={state.encoded_data.get('vetted_score')}")
        return state

    # =========================================================================
    # AGENT 6: PERSISTENCE
    # =========================================================================
    def persistence_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        if not DATABASE_AVAILABLE:
            logger.warning("Persistence skipped: DATABASE NOT AVAILABLE")
            state.metadata["persistence_status"] = "skipped"
            return state

        logger.info("💾 Agent 6: Persistence - Saving SQL and Vectors")

        supabase_success = False
        qdrant_success = False
        errors = []

        try:
            db = get_supabase_client()
            vector_db = get_qdrant_client()
            
            # SWITCHED to Ollama Embedder as requested
            try:
                embedder = get_embedder(embedder_type="ollama") 
                logger.info("✅ Ollama Embedder loaded successfully")
            except Exception as e:
                logger.error(f"❌ Ollama Embedder initialization failed: {e}")
                embedder = None
            
            # --- PART 1: SUPABASE (SQL) ---
            repo_urls = [p.repo_url for p in state.projects if p.repo_url]
            
            sql_data = { 
                "id": state.candidate_id, 
                "repo_urls": repo_urls, 
                "project_count": len(state.projects),
                **state.encoded_data 
            }
            
            try: 
                db.create_candidate(sql_data)
                logger.info(f"   ✓ Supabase: Saved candidate {state.candidate_id}")
                supabase_success = True
            except Exception as e: 
                error_msg = f"Supabase failed: {e}"
                logger.error(error_msg)
                errors.append(error_msg)

            # --- PART 2: VECTOR (Qdrant) ---
            
            def get_embedding_safe(text_input):
                """Generates embeddings using ONLY the Ollama embedder."""
                if not text_input or not str(text_input).strip():
                    return None
                
                if not embedder:
                    logger.error("⚠️ No Ollama embedder available for vector storage")
                    return None

                try:
                    # Note: Local Ollama does not require rate limit sleep
                    res = embedder(text_input)
                    if hasattr(res, 'data') and res.data and len(res.data) > 0:
                        return res.data[0].embedding if hasattr(res.data[0], 'embedding') else res.data[0]
                    elif isinstance(res, list):
                        return res
                except Exception as e:
                    logger.error(f"⚠️ Embedding failed: {e}")
                
                return None

            try:
                # A. Store Biography (Specialized + Unified)
                full_bio = state.biography
                bio_vec = get_embedding_safe(full_bio)
                
                if bio_vec:
                    vector_db.store_biography(
                        candidate_id=state.candidate_id,
                        biography_text=full_bio,
                        embedding=bio_vec,
                        metadata={"score": state.encoded_data.get("vetted_score")}
                    )
                    
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="biography",
                        text=full_bio,
                        embedding=bio_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored Biography (Dual Write)")

                # B. Store Projects
                for p in state.projects:
                    # Blueprint
                    if p.blueprint:
                        bp_vec = get_embedding_safe(p.blueprint)
                        if bp_vec:
                            vector_db.store_blueprint(
                                candidate_id=state.candidate_id,
                                project_id=p.project_id,
                                blueprint_text=p.blueprint,
                                embedding=bp_vec,
                                tech_stack=state.encoded_data.get("tech_stack")
                            )
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="blueprint",
                                project_id=p.project_id,
                                text=p.blueprint,
                                embedding=bp_vec,
                                tech_stack=state.encoded_data.get("tech_stack"),
                                vetted_score=state.encoded_data.get("vetted_score")
                            )

                    # Evidence
                    if p.evidence:
                        ev_vec = get_embedding_safe(p.evidence)
                        if ev_vec:
                            vector_db.store_evidence(
                                candidate_id=state.candidate_id,
                                project_id=p.project_id,
                                evidence_text=p.evidence,
                                embedding=ev_vec
                            )
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="evidence",
                                project_id=p.project_id,
                                text=p.evidence,
                                embedding=ev_vec,
                                vetted_score=state.encoded_data.get("vetted_score")
                            )

                    # Report
                    if p.report:
                        rpt_vec = get_embedding_safe(p.report)
                        if rpt_vec:
                            vector_db.store_report(
                                candidate_id=state.candidate_id,
                                project_id=p.project_id,
                                report_text=p.report,
                                embedding=rpt_vec,
                                vetted_score=state.encoded_data.get("vetted_score"),
                                readiness_level=state.encoded_data.get("readiness_level")
                            )
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="report",
                                project_id=p.project_id,
                                text=p.report,
                                embedding=rpt_vec,
                                vetted_score=state.encoded_data.get("vetted_score")
                            )

                # C. Store Skills
                skills_text = "\n".join([
                    f"Tech Stack: {', '.join(state.encoded_data.get('tech_stack', []))}",
                    f"Domains: {', '.join(state.encoded_data.get('domains', []))}",
                    f"Primary Strengths: {', '.join(state.encoded_data.get('primary_strengths', []))}",
                    f"Best For: {', '.join(state.encoded_data.get('best_for_projects', []))}"
                ])
                skills_vec = get_embedding_safe(skills_text)
                
                if skills_vec:
                    opps = state.encoded_data.get("best_for_projects", [])
                    
                    vector_db.store_skills(
                        candidate_id=state.candidate_id,
                        skills_text=skills_text,
                        embedding=skills_vec,
                        tech_stack=state.encoded_data.get("tech_stack"),
                        domains=state.encoded_data.get("domains"),
                        freelance_opportunities=opps, 
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="skills",
                        text=skills_text,
                        embedding=skills_vec,
                        tech_stack=state.encoded_data.get("tech_stack"),
                        domains=state.encoded_data.get("domains"),
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored Skills (Dual Write)")
                
                qdrant_success = True

            except Exception as e:
                error_msg = f"Qdrant failed: {e}"
                logger.error(error_msg)
                errors.append(error_msg)

            # --- PART 3: FINAL STATUS ---
            if supabase_success and qdrant_success:
                state.metadata["persistence_status"] = "success"
                logger.info("✅ Persistence complete - All data saved")
            elif supabase_success or qdrant_success:
                state.metadata["persistence_status"] = "partial"
                logger.warning(f"⚠️ Persistence partial: {errors}")
            else:
                state.metadata["persistence_status"] = "error"
                logger.error("❌ Persistence failed completely")

        except Exception as e:
            logger.error(f"❌ Persistence Critical Fail: {e}")
            state.metadata["persistence_status"] = "error"
            
        return state


def create_assessment_workflow():
    """Create the LangGraph workflow with the investigator agent."""
    agents = LangGraphAgents()
    workflow = StateGraph(CandidateAssessmentState)
    
    # Add nodes - NOTE: Using 'investigator' instead of separate detective/analyst
    workflow.add_node("architect", agents.architect_node)
    workflow.add_node("investigator", agents.investigator_node)  # Combined agent
    workflow.add_node("reporter", agents.reporter_node)
    workflow.add_node("biographer", agents.biographer_node)
    workflow.add_node("encoder", agents.encoder_node)
    workflow.add_node("persistence", agents.persistence_node)

    # Define edges - NOTE: Updated to use investigator
    workflow.add_edge("architect", "investigator")  # Changed from "detective"
    workflow.add_edge("investigator", "reporter")    # Changed from "analyst"
    workflow.add_edge("reporter", "biographer")
    workflow.add_edge("biographer", "encoder")
    workflow.add_edge("encoder", "persistence")
    workflow.add_edge("persistence", END)
    
    workflow.set_entry_point("architect")
    return workflow.compile()