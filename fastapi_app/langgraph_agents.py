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


def setup_task_logger(name: str, log_file: str):
    """Sets up a specific logger for agent traces."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False # Prevent double logging to root

    # Clear existing handlers to prevent duplicate lines if node runs twice
    if logger.hasHandlers():
        logger.handlers.clear()

    handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    formatter = logging.Formatter('%(asctime)s | %(name)s | \n%(message)s\n' + '-'*80)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger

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
    file_type: Optional[str] = None,
    task_type: str = "SEMANTIC_SIMILARITY"
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity."""
    global _QDRANT_CLIENT_CACHE, _GP_EMBEDDER_CACHE
    try:
        if not DATABASE_AVAILABLE:
            return []

        if _GP_EMBEDDER_CACHE is None:
             _GP_EMBEDDER_CACHE = get_embedder(embedder_type="google")

        # 2. Pass task_type in model_kwargs to override the default config
        # AdalFlow embedders typically accept model_kwargs in the call
        query_vec = _GP_EMBEDDER_CACHE(query, model_kwargs={"task_type": task_type})
        
        # query_vec = _GP_EMBEDDER_CACHE(query)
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
        # self.deepinfra_key = os.getenv("DEEPINFRA_API_KEY")

        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

        # Determine initial provider based on available keys
        self.provider_order = ["openrouter", "groq", "deepinfra", "ollama"]
        self.provider = "ollama" # Default fallback
        
        if self.openrouter_key:
            self.provider = "openrouter"
        elif self.groq_key:
            self.provider = "groq"
        # elif self.deepinfra_key:
        #     self.provider = "deepinfra"

        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 2
        logger.info(f"🚀 Initial LLM provider: {self.provider}")
        
        self._init_llm_clients()

    def _init_llm_clients(self):
        # Configuration per provider
        if self.provider == "openrouter":
            self.model = "meta-llama/llama-3.3-70b-instruct:free"
            self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
            self.supported_model = "tngtech/tng-r1t-chimera:free"
            self.fallback_model = "mistralai/mistral-small-3.1-24b-instruct:free"
            base_url = "https://openrouter.ai/api/v1"
            api_key = self.openrouter_key
        elif self.provider == "groq":
            self.model = "llama-3.3-70b-versatile"
            self.reasoning_model = "openai/gpt-oss-120b"
            self.supported_model = "openai/gpt-oss-120b"
            self.fallback_model = "llama-3.3-70b-versatile"
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.groq_key
        # elif self.provider == "deepinfra":
        #     self.model = "deepseek-ai/DeepSeek-V3.2"
        #     self.reasoning_model = "deepseek-ai/DeepSeek-R1-0528"
        #     self.supported_model = "openai/gpt-oss-120b"
        #     self.fallback_model = "openai/gpt-oss-120b"
        #     base_url = "https://api.deepinfra.com/v1/openai"
        #     api_key = self.deepinfra_key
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
            
        #     system_prompt = """You are a Lead Systems Architect reviewing a codebase structure.
        
        # Your goal is to list specific TECHNICAL CLAIMS that need verification.
        # Analyze the file tree and README to identify complex patterns, libraries, or architectural choices.
        
        # OUTPUT FORMAT:
        # - Architecture: (e.g., "Uses Clean Architecture with domain isolation")
        # - Security: (e.g., "Claims to handle JWT refresh tokens")
        # - Performance: (e.g., "Mentions Redis caching strategy")
        # - Database: (e.g., "Uses Supabase with Row Level Security")
        
        # Do NOT write a general summary. List specific items that can be proven True or False."""
            system_prompt = """You are a Technical Portfolio Analyst at a freelancer vetting platform.

            CONTEXT:
            You're evaluating a graduate/entry-level developer's portfolio project to assess their readiness for client work. This candidate was pre-selected from hundreds based on their portfolio quality. Your job is to identify WHAT THEY BUILT and HOW THEY BUILT IT.

            YOUR GOAL:
            Extract 6-10 SPECIFIC, VERIFIABLE technical claims about this project that demonstrate:
            1. Problem-solving approach (What real-world problem does this solve?)
            2. Technical execution (What technologies and patterns did they use?)
            3. Project completeness (Is this a finished product or abandoned experiment?)
            4. Skill demonstration (What capabilities does this prove they have?)

            FOCUS AREAS:
            ✅ Architecture & Design Decisions
            ✅ Technologies & Frameworks Used
            ✅ Problem Domain & Use Case
            ✅ Data Handling & APIs
            ✅ Deployment & Infrastructure (if any)
            ✅ User Experience & Interface Design

            AVOID:
            ❌ Code style critique ("needs better comments")
            ❌ Perfectionist standards ("should use TypeScript instead of JavaScript")
            ❌ Missing features ("doesn't have OAuth" - unless they claimed it)
            ❌ Academic theory ("violates SOLID principles")

            OUTPUT FORMAT (Use EXACT structure):

            PROJECT SUMMARY:
            [1-2 sentence description of what this project does and why it exists]

            TECHNICAL PROFILE:
            - Problem Domain: "[e.g., 'Healthcare assistant for hospital equipment tracking']"
            - Core Technologies: "[e.g., 'Python, Streamlit, Supabase PostgreSQL, Groq LLM API']"
            - Architecture Pattern: "[e.g., 'Two-agent system with tool calling for SQL generation']"
            - Data Management: "[e.g., 'PostgreSQL with stored procedures for query execution']"
            - User Interface: "[e.g., 'Streamlit chat interface with voice input support']"
            - Deployment Status: "[e.g., 'Production-ready with Docker configuration' OR 'Local development only']"

            KEY CAPABILITIES DEMONSTRATED:
            [List 4-6 specific skills this project proves, e.g.:]
            - "LLM integration with function calling for structured outputs"
            - "Database schema design for multi-table hospital management"
            - "Real-time voice transcription using Whisper API"
            - "Error handling with retry logic for API failures"

            SEARCHABLE VERIFICATION POINTS:
            [List specific things an investigator can search for to verify claims:]
            1. "Groq API client configuration and LLM model selection"
            2. "Supabase RPC function for SQL execution"
            3. "Streamlit audio recorder integration"
            4. "Agent system prompt engineering for SQL generation"
            5. "Voice-to-text pipeline using Whisper model"

            COMPLETENESS ASSESSMENT:
            [State if this is: "Fully functional product" / "MVP with core features" / "Proof of concept" / "Learning project"]

            Remember: These are graduates trying to get their first freelance work. Focus on what they CAN do, not what they haven't done yet. Every searchable claim must reference a specific technology, pattern, or implementation detail."""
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
#     def investigator_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
#         """
#         Combined Detective + Analyst: Adaptively investigates codebase claims.
#         """
#         start_time = time.time()
#         logger.info(f"🔍 Agent 2: Investigator - Investigating {state.project_id}")
        
#         # Track all searches for logging
#         search_log = []
        
#         @tool
#         def search_codebase(query: str) -> str:
#             """Search the project codebase for evidence. 
#             Args:
#                 query: The keyword or code snippet to search for (e.g., "JWT", "Redis cache", "pytest")
#             """
#             cid = state.metadata.get('candidate_id')
#             pid = state.project_id
            
#             # LOG: Question being asked
#             logger.info(f"    📝 Q{len(search_log)+1}: Searching for '{query}'")

#             results = qdrant_retrieve(
#                 query=query, 
#                 project_id=pid, 
#                 candidate_id=cid,
#                 top_k=5,            
#                 score_threshold=0.1
#             )
            
#             if results:
#                 # LOG: Answer summary
#                 files_found = [r.get('file_path', 'unknown') for r in results]
#                 logger.info(f"    ✅ A{len(search_log)+1}: Found {len(results)} matches in: {', '.join(files_found[:3])}")
                
#                 formatted = []
#                 for r in results:
#                     path = r.get('file_path', 'unknown')
#                     state.files_used.add(path)
#                     code_snippet = r.get('text', '')[:1000]
#                     formatted.append(f"File: {path}\nContent:\n{code_snippet}")
                
#                 # Store in search log
#                 search_log.append({
#                     "query": query,
#                     "found": True,
#                     "file_count": len(results),
#                     "files": files_found
#                 })
                    
#                 return "\n---\n".join(formatted)
#             else:
#                 # LOG: No results
#                 logger.info(f"    ❌ A{len(search_log)+1}: No matches found for '{query}'")
                
#                 search_log.append({
#                     "query": query,
#                     "found": False,
#                     "file_count": 0,
#                     "files": []
#                 })
                
#                 return "No matching code found."
        
#         llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])
        
#         system_prompt = """You are a Code Auditor performing technical verification.

# INPUT: A technical blueprint listing claims about a codebase.
# TOOL: search_codebase(query) - semantic search returning file paths + code snippets.

# INVESTIGATION PROTOCOL:
# 1. Read the blueprint and identify 10-15 TESTABLE claims (e.g., "Uses Redis for caching")
# 2. For each claim, perform 1-2 searches with specific questions
# 3. Record findings in this EXACT format:

#    CLAIM: [Original statement from blueprint]
#    SEARCH: [Question(s) used]
#    FINDING: [Quote file path + relevant code snippet, OR "No evidence found"]
#    VERDICT: [VERIFIED / PARTIAL / NOT FOUND]

# SEARCH STRATEGY:
# - Use concrete terms: "Redis", "cache", "JWT", "test", "docker"
# - Avoid generic terms: "architecture", "implementation", "code quality"
# - If first search fails, try ONE alternate keyword, then move on
# - Maximum 2 searches per claim

# STOPPING RULES:
# - After investigating 5 claims, OR
# - After 10 total searches, OR  
# - When no more testable claims remain

# EXAMPLES:

# Bad Search: search_codebase("architecture patterns")  # Too vague
# Good Search: search_codebase("is this a factory pattern")

# Bad Verdict: "The code seems to implement auth well"  # Subjective
# Good Verdict: "VERIFIED: auth.py implements JWT validation at line 47"

# OUTPUT FORMAT:
# Return ONLY the investigation results in the format above. No preamble."""
        
#         history = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=f"BLUEPRINT:\n{state.blueprint}\n\nBegin investigation.")
#         ]
        
#         # LOG: Starting investigation
#         logger.info(f"    📋 Blueprint to investigate:\n{state.blueprint[:300]}...")
        
#         search_count = 0
#         max_searches = 10
        
#         for turn in range(15):  # Max 15 turns (allows for retries)
#             # Safety valve: Stop if context gets too long
#             if len(history) > 25:
#                 logger.warning(f"⚠️ Investigation exceeded context limit at turn {turn+1}")
#                 logger.info(f"   📋 Completed searches: {[s['query'] for s in search_log]}")
#                 final_msg = HumanMessage(content="SYSTEM: Maximum turns reached. Summarize all findings now in the specified format.")
#                 history.append(final_msg)
#                 final = llm_with_tools.invoke(history)
#                 state.evidence = final.content
#                 break
            
#             try:
#                 ai_msg = llm_with_tools.invoke(history)
#             except Exception as e:
#                 logger.error(f"❌ LLM invocation failed: {e}")
#                 state.evidence = "Investigation failed due to LLM error."
#                 break
                
#             history.append(ai_msg)
            
#             # Check if agent is done (no tool calls)
#             if not ai_msg.tool_calls:
#                 # LOG: Agent reached conclusion
#                 logger.info(f"    🏁 Investigation complete: Agent provided final analysis after {search_count} searches")
#                 state.evidence = ai_msg.content
#                 break
            
#             # Execute tool calls
#             for tool_call in ai_msg.tool_calls:
#                 if tool_call.get("name") == "search_codebase":
#                     search_count += 1
                    
#                     # Hard limit on searches
#                     if search_count > max_searches:
#                         logger.warning(f"⚠️ Search limit ({max_searches}) reached after turn {turn+1}")
#                         logger.info(f"   📋 Searches performed: {[s['query'] for s in search_log]}")
#                         final_msg = HumanMessage(content="SYSTEM: Search budget exhausted. Finalize your report with current findings.")
#                         history.append(final_msg)
#                         final = llm_with_tools.invoke(history)
#                         state.evidence = final.content
#                         return state
                    
#                     try:
#                         result = search_codebase.invoke(tool_call)
#                         history.append(ToolMessage(content=result, tool_call_id=tool_call.get("id")))
#                     except Exception as e:
#                         error_msg = f"Search error: {e}"
#                         logger.warning(f"⚠️ {error_msg}")
#                         history.append(ToolMessage(content=error_msg, tool_call_id=tool_call.get("id")))
        
#         duration = time.time() - start_time
        
#         # LOG: Final investigation summary
#         successful_searches = sum(1 for s in search_log if s["found"])
#         logger.info(f"✅ Investigator completed in {duration:.2f}s")
#         logger.info(f"   📊 Statistics: {search_count} searches, {successful_searches} found results, {search_count - successful_searches} found nothing")
        
#         # Store search log in metadata for debugging
#         if "search_history" not in state.metadata:
#             state.metadata["search_history"] = []
#         state.metadata["search_history"].extend(search_log)
        
#         return state

    def investigator_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Combined Detective + Analyst with enforced minimum searches.
        Fixed: No infinite loops, cleaner control flow, better prompts.
        """
        start_time = time.time()

        # Setup specific logger for tracing
        trace_log = setup_task_logger(f"investigator_{state.project_id}", "like.log")
        
        trace_log.info(f"🚀 STARTING INVESTIGATION\nPROJECT: {state.repo_url}\nBLUEPRINT: {state.blueprint[:200]}...")
        logger.info(f"🔍 Agent 2: Investigator - Investigating {state.project_id}")
        
        search_log = []
        MIN_SEARCHES = 5
        MAX_SEARCHES = 10
        MAX_TURNS = 20
        
        # ═══════════════════════════════════════════════════════════════
        # TOOL DEFINITION
        # ═══════════════════════════════════════════════════════════════
        @tool
        def search_codebase(query: str) -> str:
            """Search the project codebase for evidence.
            
            Args:
                query: Natural language search query describing what to find
            
            Returns:
                Formatted code snippets from matching files
            """
            cid = state.metadata.get('candidate_id')
            pid = state.project_id
            
            trace_log.info(f"❓ SEARCH QUERY: {query}")
            logger.info(f"    📝 Search {len(search_log)+1}: '{query}'")
            
            results = qdrant_retrieve(
                query=query, 
                project_id=pid, 
                candidate_id=cid,
                top_k=5,            
                score_threshold=0.1,
                task_type="RETRIEVAL_QUERY"
            )
            
            if results:
                files_found = [r.get('file_path', 'unknown') for r in results]
                doc_trace = "\n".join([
                    f"   📄 [{r.get('file_path')}]: {r.get('text', '')[:300]}..." 
                    for r in results
                ])
                trace_log.info(f"✅ FOUND DOCUMENTS:\n{doc_trace}")
                logger.info(f"    ✅ Found {len(results)} matches in: {', '.join(files_found[:3])}")
                
                formatted = []
                for r in results:
                    path = r.get('file_path', 'unknown')
                    state.files_used.add(path)
                    code_snippet = r.get('text', '')[:1000]
                    formatted.append(f"File: {path}\nContent:\n{code_snippet}")
                
                search_log.append({
                    "query": query,
                    "found": True,
                    "file_count": len(results),
                    "files": files_found
                })
                    
                return "\n---\n".join(formatted)
            else:
                trace_log.info("❌ NO MATCHES FOUND")
                logger.info(f"    ❌ No matches found")
                
                search_log.append({
                    "query": query,
                    "found": False,
                    "file_count": 0,
                    "files": []
                })
                
                return "No matching code found."
        
        llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])
        
        # ═══════════════════════════════════════════════════════════════
        # IMPROVED SYSTEM PROMPT - Direct, not antagonistic
        # ═══════════════════════════════════════════════════════════════
        system_prompt = """You are a Technical Evidence Collector for portfolio verification.

    MISSION:
    Verify technical claims in the blueprint by searching the actual codebase. You cannot see the code directly - you MUST use the search_codebase() tool.

    PROTOCOL:
    1. Read the blueprint's verification points
    2. For EACH claim, call search_codebase() with a specific query
    3. Record what you find (or don't find)
    4. You MUST perform at least 5 searches before providing your final report
    5. Maximum 10 searches total - be strategic

    SEARCH QUERY BEST PRACTICES:

    Good queries (specific + technical):
    ✅ "Groq API client initialization with model configuration"
    ✅ "PostgreSQL connection with Supabase RPC function calls"
    ✅ "error handling with retry logic and exponential backoff"
    ✅ "Streamlit audio recorder widget for voice input"

    Bad queries (too vague):
    ❌ "API"
    ❌ "database"  
    ❌ "good code"

    EVIDENCE FORMAT:
    For each claim you investigate, record:

    CLAIM: [From blueprint]
    SEARCH: "[Query you used]"
    RESULT: [Quote file path + code snippet OR "No evidence found"]
    VERDICT: ✅ VERIFIED / ⚠️ PARTIAL / ❌ NOT FOUND

    RULES:
    - Quote ACTUAL CODE from search results
    - If 2 searches find nothing for a claim, move to next claim
    - Focus on whether features EXIST and WORK, not code style
    - Keep searching until you hit 5 minimum or 10 maximum

    Start by identifying the first searchable claim from the blueprint."""

        # ═══════════════════════════════════════════════════════════════
        # CONVERSATION INITIALIZATION
        # ═══════════════════════════════════════════════════════════════
        history = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"BLUEPRINT:\n{state.blueprint}\n\nBegin investigation. Call search_codebase() for your first claim.")
        ]
        
        logger.info(f"    📋 Blueprint to investigate:\n{state.blueprint[:300]}...")
        
        search_count = 0
        
        # ═══════════════════════════════════════════════════════════════
        # MAIN AGENT LOOP - FIXED CONTROL FLOW
        # ═══════════════════════════════════════════════════════════════
        for turn in range(MAX_TURNS):
            # Safety: Stop if context explodes
            if len(history) > 30:
                logger.warning(f"⚠️ Context limit reached at turn {turn+1}")
                trace_log.warning("⚠️ Context size limit - forcing conclusion")
                break
            
            # Invoke LLM
            try:
                ai_msg = llm_with_tools.invoke(history)
            except Exception as e:
                logger.error(f"❌ LLM invocation failed: {e}")
                trace_log.error(f"❌ CRITICAL ERROR: {e}")
                state.evidence = f"Investigation failed: {e}"
                break

            # Log agent's reasoning
            if ai_msg.content:
                trace_log.info(f"🤔 AGENT REASONING:\n{ai_msg.content}")
            
            history.append(ai_msg)
            
            # ═══════════════════════════════════════════════════════════════
            # DECISION POINT: Did agent try to finish?
            # ═══════════════════════════════════════════════════════════════
            if not ai_msg.tool_calls:
                # Agent wants to conclude
                
                if search_count >= MIN_SEARCHES:
                    # ✅ Allowed to finish - enough searches done
                    final_content = ai_msg.content.strip() if ai_msg.content else ""
                    
                    if not final_content:
                        # Fallback if model returned empty (e.g., <think> tag stripped)
                        final_content = (
                            f"Investigation concluded after {search_count} searches.\n"
                            f"Files examined: {', '.join(list(state.files_used)[:10])}"
                        )
                        trace_log.warning("⚠️ Empty content - using fallback summary")

                    trace_log.info(f"🏁 INVESTIGATION COMPLETE ({search_count} searches)\nFINAL EVIDENCE:\n{final_content}")
                    state.evidence = final_content
                    logger.info(f"    🏁 Complete: {search_count} searches performed")
                    break
                
                else:
                    # ❌ Not enough searches yet - force continuation
                    remaining = MIN_SEARCHES - search_count
                    logger.info(f"    ⚠️ Only {search_count}/{MIN_SEARCHES} searches - forcing continuation")
                    
                    force_msg = HumanMessage(content=f"""You have only searched {search_count} times. You need {remaining} more searches.

    Look at the blueprint and identify specific technical claims to verify. Call search_codebase() NOW with one of these patterns:

    Examples:
    - search_codebase("database schema with table definitions and relationships")
    - search_codebase("API endpoint handlers and route definitions") 
    - search_codebase("authentication middleware and JWT token validation")

    Continue investigation.""")
                    history.append(force_msg)
                    continue  # Loop again without concluding
            
            # ═══════════════════════════════════════════════════════════════
            # TOOL EXECUTION: Agent made search calls
            # ═══════════════════════════════════════════════════════════════
            for tool_call in ai_msg.tool_calls:
                if tool_call.get("name") == "search_codebase":
                    search_count += 1
                    
                    # Hard limit on total searches
                    if search_count > MAX_SEARCHES:
                        logger.warning(f"⚠️ Max searches ({MAX_SEARCHES}) reached")
                        trace_log.warning(f"⚠️ Search budget exhausted at {MAX_SEARCHES}")
                        final_msg = HumanMessage(content="SYSTEM: You've reached the search limit. Provide your final evidence summary now based on what you've found.")
                        history.append(final_msg)
                        
                        # Force final response
                        final_response = llm_with_tools.invoke(history)
                        state.evidence = final_response.content if final_response.content else "Investigation reached search limit."
                        return state
                    
                    # Execute the search
                    try:
                        result = search_codebase.invoke(tool_call)
                        history.append(ToolMessage(
                            content=result, 
                            tool_call_id=tool_call.get("id")
                        ))
                    except Exception as e:
                        error_msg = f"Search error: {e}"
                        logger.warning(f"⚠️ {error_msg}")
                        trace_log.error(f"❌ Search failed: {e}")
                        history.append(ToolMessage(
                            content=error_msg, 
                            tool_call_id=tool_call.get("id")
                        ))
        
        # ═══════════════════════════════════════════════════════════════
        # FALLBACK: Loop exited without clean conclusion
        # ═══════════════════════════════════════════════════════════════
        if not state.evidence:
            logger.warning("⚠️ Investigation loop ended without final evidence")
            trace_log.warning("⚠️ Loop ended abnormally")
            state.evidence = (
                f"Investigation incomplete. Performed {search_count} searches but "
                f"no final analysis generated. Files examined: {', '.join(list(state.files_used)[:10])}"
            )
        
        # ═══════════════════════════════════════════════════════════════
        # FINAL LOGGING & METADATA
        # ═══════════════════════════════════════════════════════════════
        duration = time.time() - start_time
        successful_searches = sum(1 for s in search_log if s["found"])
        
        logger.info(f"✅ Investigator completed in {duration:.2f}s")
        logger.info(f"   📊 {search_count} searches | {successful_searches} found results | {search_count - successful_searches} found nothing")
        
        trace_log.info(f"📊 INVESTIGATION SUMMARY:\n"
                    f"Duration: {duration:.2f}s\n"
                    f"Searches: {search_count}\n"
                    f"Successful: {successful_searches}\n"
                    f"Files Used: {len(state.files_used)}")
        
        # Store search history for debugging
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
        #     system_prompt = """You are a Technical Auditor writing a final compliance report.
        
        # INPUTS:
        # 1. Blueprint: What the code *claimed* to do.
        # 2. Evidence: What the Investigator *actually found* in the code.
        
        # YOUR JOB:
        # Compare the claims vs. the evidence.
        
        # RULES:
        # 1. STRICTLY FACTUAL: Do not use adjectives like "passionate," "enthusiastic," or "great communicator." You have not met the human.
        # 2. VERDICT BASED: For each claim, state if it is "Verified," "Partially Verified," or "Unsubstantiated."
        # 3. If evidence is missing, explicitly state: "Code implementation not found."
        
        # Tone: Professional, clinical, and objective."""
            system_prompt = """You are a Client-Facing Technical Advisor for a freelancer vetting platform.

CONTEXT:
A client needs to hire a freelance developer for their project. They've been given this candidate as one of their TOP 5 pre-vetted options. Your report will directly influence their hiring decision.

INPUTS YOU HAVE:
1. Blueprint - What the candidate's project was supposed to demonstrate
2. Evidence - What we actually found in their code

YOUR JOB:
Write a clear, honest assessment that helps the client answer: "Can this person handle my project?"

REPORT STRUCTURE:

═══════════════════════════════════════
PROJECT: [Project Name/Description]
═══════════════════════════════════════

📌 WHAT THEY BUILT:
[2-3 sentences explaining the project in plain English - no jargon]

Example: "Built an AI-powered hospital assistant that helps staff locate medical equipment using natural language queries. The system converts questions like 'Where is the ventilator?' into database queries and speaks responses back using voice synthesis."

🎯 CORE COMPETENCIES VERIFIED:
[List 4-6 concrete skills we found evidence for]

Example:
✅ LLM Integration - Successfully implemented Groq API with function calling for structured outputs
✅ Database Design - Created multi-table schema with relationships for hospital equipment tracking
✅ Error Handling - Implemented retry logic with exponential backoff for API failures
✅ Voice Interface - Integrated speech-to-text and text-to-speech for hands-free operation

📊 TECHNICAL STACK ANALYSIS:

CONFIRMED TECHNOLOGIES:
- [List actual technologies found in code, e.g. "Python, Streamlit, PostgreSQL, Groq API"]

ARCHITECTURE APPROACH:
- [Describe the system design in 1-2 sentences, e.g. "Two-agent system where Agent 1 generates SQL queries and Agent 2 formats results for users"]

NOTEWORTHY IMPLEMENTATIONS:
- [Highlight 2-3 impressive technical choices, e.g. "Custom retry mechanism for handling API rate limits" or "Dynamic prompt engineering based on user context"]

⚠️ GAPS & LIMITATIONS:
[Be honest about what's missing - but frame it constructively]

Examples:
⚠️ "No automated testing found - candidate would need guidance on writing tests for client projects"
⚠️ "Limited error messages for users - UX could be improved with better feedback"
⚠️ "Deployment configuration present but no evidence of live hosting experience"

NOT LIKE THIS:
❌ "Code lacks proper documentation" (too vague)
❌ "Should use TypeScript" (irrelevant opinion)
❌ "Doesn't follow clean code principles" (perfectionist nonsense)

🎓 READINESS ASSESSMENT:

BEST SUITED FOR:
[What type of projects can they handle NOW?]
Example: "MVP development, chatbot integrations, database-driven applications, AI prototype projects"

WOULD NEED SUPPORT WITH:
[What would they need help with?]
Example: "Scaling to production traffic, implementing comprehensive test coverage, security hardening for sensitive data"

ESTIMATED SUPERVISION LEVEL:
[Choose ONE and explain briefly]
- 🟢 Independent: Can own features end-to-end with minimal guidance
- 🟡 Standard: Needs code review and architecture guidance but executes well
- 🟠 Active Mentorship: Strong foundations but needs frequent check-ins
- 🔴 Learning-Focused: Early stage, best for small, well-defined tasks

💼 RECOMMENDED PROJECT TYPES:
[List 3-5 specific project scenarios where this candidate would excel]

Examples:
✅ "Building internal tools with Streamlit or simple web UIs"
✅ "Integrating LLM APIs into existing applications"
✅ "Creating proof-of-concept prototypes for client validation"
✅ "Database schema design and SQL query optimization"

═══════════════════════════════════════

WRITING RULES:
1. NO FLUFF - Every sentence must be useful for hiring decisions
2. NO ASSUMPTIONS - Only state what we have evidence for
3. NO PERSONALITY GUESSES - We haven't met them; stick to technical facts
4. NO CORPORATE BS - Write like you're advising a friend making a hire

TONE:
- Professional but conversational
- Honest without being harsh
- Focused on "what they CAN do" not "what they're missing"
- Optimistic but realistic

BAD EXAMPLE:
"This passionate developer shows great enthusiasm and would be a culture fit..."
(We don't know their personality!)

GOOD EXAMPLE:
"This candidate demonstrates practical LLM integration skills and database design thinking. Their code shows production awareness with retry logic and error handling, though they would benefit from guidance on test coverage and security best practices."

Remember: Clients are choosing between 5 pre-vetted candidates. Your job is to help them understand THIS candidate's specific strengths and where they fit best. Be honest, be specific, be useful."""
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
        # system_prompt = """You are a CTO looking for patterns in a developer's work history.
        # You have reports from multiple projects.
        
        # Identify the EVOLUTION and CONSISTENCY of the candidate:
        # 1. Do they consistently use the same stack, or do they adapt tools to the problem?
        # 2. Is there a recurring weakness? (e.g., "Consistently skips writing tests in all 3 projects")
        # 3. Is there a recurring strength? (e.g., "Strong focus on security across all repos")
        
        # Write an Executive Narrative focusing on technical habits and maturity."""
        system_prompt = """You are a Career Trajectory Analyst for a freelancer vetting platform.

CONTEXT:
You've seen technical reports from 2-4 of this candidate's portfolio projects. Now you need to identify patterns, growth, and readiness across their entire body of work.

YOUR GOAL:
Answer the BIG QUESTIONS for clients:
1. Is this person improving over time, or stuck at one skill level?
2. Do they have a coherent technical identity, or are they scattered?
3. What are their consistent strengths across projects?
4. What are their consistent gaps across projects?
5. Are they ready for paid client work?

ANALYSIS FRAMEWORK:

═══════════════════════════════════════
TECHNICAL MATURITY NARRATIVE
═══════════════════════════════════════

📈 PROGRESSION ANALYSIS:
[Compare their earliest vs. latest projects]

Questions to answer:
- Are later projects more complex than earlier ones?
- Do they show learning from previous work?
- Is there evidence of skill compounding?

Example:
"Started with a basic gender detection model (supervised learning fundamentals), then built a recommendation system with advanced feature engineering, culminating in a production-ready hospital assistant with multi-agent architecture. Clear progression from academic exercises to real-world applications."

🎯 TECHNICAL IDENTITY:
[What's their "thing"? What do they consistently do well?]

Examples:
✅ "Python-first developer with strong data pipeline and ML integration skills"
✅ "Full-stack generalist comfortable with UI/UX and backend APIs"
✅ "AI application builder focused on LLM integration and prompt engineering"

NOT:
❌ "Passionate coder who loves technology" (meaningless)
❌ "Quick learner with strong problem-solving" (generic)

🔄 CONSISTENCY PATTERNS:

RECURRING STRENGTHS (found across 2+ projects):
[What skills show up repeatedly?]
Example:
✅ "API Integration - Every project demonstrates clean third-party API usage (Groq, Supabase, KaggleHub)"
✅ "Data Handling - Consistent pattern of working with structured datasets and databases"
✅ "User Interface - Multiple projects show attention to end-user experience (Streamlit, Gradio)"

RECURRING GAPS (found across 2+ projects):
[What's consistently missing?]
Example:
⚠️ "Testing - None of the 3 projects include automated tests or test files"
⚠️ "Documentation - READMEs exist but lack setup instructions and architecture diagrams"
⚠️ "Security - No evidence of authentication, input validation, or security considerations"

🏗️ ARCHITECTURAL THINKING:
[How do they approach system design?]

Questions to answer:
- Do they plan before coding, or hack things together?
- Do they understand trade-offs (e.g., speed vs. accuracy)?
- Can they break problems into components?

Example:
"Shows solid architectural instincts - hospital assistant project demonstrates understanding of separation of concerns (Agent 1 for SQL generation, Agent 2 for response formatting). However, all projects are monolithic single-file implementations, suggesting limited experience with modular codebases."

💼 CLIENT READINESS ASSESSMENT:

READY TO DELIVER:
[What can they handle RIGHT NOW without support?]
Example:
✅ "Can build working MVPs from requirements"
✅ "Can integrate AI/ML APIs into applications"
✅ "Can design and implement database schemas"
✅ "Can create functional user interfaces"

NEEDS GUIDANCE ON:
[What requires client or senior dev support?]
Example:
⚠️ "Writing production-grade tests"
⚠️ "Scaling beyond prototype phase"
⚠️ "Security implementation for sensitive data"
⚠️ "Code organization for team collaboration"

🎯 IDEAL PROJECT FIT:

EXCELLENT MATCH FOR:
[Specific project types where they'd thrive]
Example:
✅ "Internal tools and automation scripts"
✅ "AI/ML proof-of-concepts and prototypes"
✅ "Data processing pipelines and ETL workflows"
✅ "MVP development for early-stage startups"

POOR MATCH FOR:
[Project types they're not ready for]
Example:
❌ "Mission-critical financial systems (lacks security/testing rigor)"
❌ "High-scale distributed systems (no experience with infrastructure)"
❌ "Enterprise codebases requiring extensive documentation"

📊 SUPERVISION RECOMMENDATION:
[Be specific about what level of oversight they need]

Example:
"Recommended Supervision: STANDARD (Code Review + Architecture Guidance)

This candidate can execute features independently once requirements are clear, but would benefit from:
- Code review to catch edge cases and security considerations
- Architectural guidance for larger features (>500 lines)
- Mentorship on testing and documentation practices

Not suitable for fully autonomous work on client-facing production systems yet, but ready for supervised feature development with regular check-ins."

═══════════════════════════════════════

WRITING RULES:
1. EVIDENCE-BASED - Every claim must reference specific projects
2. COMPARATIVE - Highlight patterns by comparing projects
3. ACTIONABLE - Clients should know exactly how to work with this person
4. HONEST - Don't oversell, but don't be harsh either

AVOID:
❌ Personality speculation ("highly motivated", "team player")
❌ Generic praise ("shows great promise")
❌ Vague criticism ("needs improvement in multiple areas")
❌ Career advice ("should learn X next")

TONE:
You're a senior developer briefing a client who's about to hire someone for a 3-month project. They need facts, patterns, and practical guidance - not corporate HR speak.

Remember: This narrative helps clients pick between 5 candidates. Make it useful, make it specific, make it honest."""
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
        
#         system_prompt = """You are a Data Extraction Specialist. 
# Extract structured data from the candidate's analysis. Return STRICT JSON only.

# JSON SCHEMA:
# {
#     "vetted_score": <int 0-100>,
#     "readiness_level": <enum: "ready" | "guidance_needed" | "not_ready" | "early_stage">,
#     "supervision_level": <enum: "independent" | "standard" | "active_mentorship" | "learning_focused">,
#     "portfolio_quality": <enum: "exceptional" | "strong" | "competent" | "junior" | "developing">,
#     "estimated_hourly_rate": <number 15-150>,
#     "primary_strengths": [<str>],
#     "tech_stack": [<str>],
#     "domains": [<str>],
#     "frameworks": [<str>],
#     "best_for_projects": [<str>]
# }

# DEFINITIONS & RULES:
# - vetted_score: 0-100 technical competency score based on code evidence.
# - supervision_level: 'independent' (Lead), 'standard' (Senior), 'active_mentorship' (Mid), 'learning_focused' (Junior).
# - portfolio_quality: 'exceptional' (Top 1%), 'strong' (Top 10%), 'competent' (Avg), 'junior' (Beginner).
# - primary_strengths: List exactly 3-5 DISTINCT technical or architectural strengths found in the code (e.g., "Event-Driven Architecture", "High Test Coverage", "Clean API Design"). AVOID generic terms like "Hard working".
# - best_for_projects: Specific project types (e.g., "MVP Development", "Legacy Migration", "High-Scale Systems").
# - estimated_hourly_rate: Fair market rate USD based on quality.

# CRITICAL VALIDATION:
# 1. readiness_level, supervision_level, and portfolio_quality MUST match their specific enums exactly.
# 2. primary_strengths must be specific and evidence-based.
# 3. Do not include Markdown formatting (```json) in output."""

        system_prompt = """You are a Structured Data Extraction Specialist for a freelancer vetting platform.

        CONTEXT:
        You've read detailed technical analysis of a candidate's portfolio. Now extract PRECISE, QUERYABLE data points that clients can use to search and filter candidates.

        CRITICAL: This data feeds into a matching algorithm. Garbage in = garbage out.

        EXTRACTION RULES:

        1. VETTED SCORE (0-100):
        Base it on EVIDENCE, not potential:
        - 70-80: Multiple working projects, production-ready code, demonstrates growth
        - 60-70: Solid fundamentals, some gaps in testing/docs
        - 50-60: Basic skills proven, needs active mentorship
        - 40-50: Early stage, learning-focused projects only

        2. READINESS LEVEL (enum: ready / guidance_needed / not_ready / early_stage):
        - ready: Can own features end-to-end, minimal guidance
        - guidance_needed: Executes well but needs architecture/security review
        - not_ready: Foundations present but can't deliver independently
        - early_stage: Learning projects only, not client-ready

        3. PRIMARY STRENGTHS (array, 3-5 items):
        Must be SPECIFIC and TECHNICAL:
        ✅ "LLM function calling with structured outputs"
        ✅ "Multi-table PostgreSQL schema design"
        ✅ "Streamlit rapid prototyping"
        ❌ "Strong problem solver"
        ❌ "Quick learner"
        ❌ "Attention to detail"

        4. TECH STACK (array):
        ONLY list technologies with evidence:
        ✅ ["Python", "PostgreSQL", "Streamlit", "Groq API", "Docker"]
        ❌ ["Python", "maybe React", "possibly AWS"]

        5. BEST FOR PROJECTS (array):
        Be hyper-specific:
        ✅ "Chatbot MVPs with LLM integration"
        ✅ "Database-driven internal tools"
        ✅ "AI prototypes for client validation"
        ❌ "Web development"
        ❌ "Software projects"

        JSON OUTPUT SCHEMA:
        {
            "vetted_score": <int 0-100>,
            "readiness_level": "ready" | "guidance_needed" | "not_ready" | "early_stage",
            "supervision_level": "independent" | "standard" | "active_mentorship" | "learning_focused",
            "portfolio_quality": "exceptional" | "strong" | "competent" | "junior" | "developing",
            "estimated_hourly_rate": <number 15-150>,
            "primary_strengths": [<specific technical skills>],
            "tech_stack": [<verified technologies>],
            "domains": [<problem domains they've worked in>],
            "frameworks": [<specific frameworks found in code>],
            "best_for_projects": [<concrete project types>]
        }

        EXAMPLES:

        GOOD:
        {
            "vetted_score": 72,
            "readiness_level": "guidance_needed",
            "primary_strengths": [
                "Multi-agent LLM architectures with tool calling",
                "Real-time voice interface integration",
                "PostgreSQL schema design with RPC functions"
            ],
            "best_for_projects": [
                "AI assistant MVPs using Claude/GPT/Groq",
                "Voice-enabled applications with Whisper",
                "Database-backed chat interfaces"
            ]
        }

        BAD:
        {
            "vetted_score": 95,  // Too high without evidence
            "readiness_level": "ready",  // Contradicts "needs testing guidance"
            "primary_strengths": [
                "Passionate about coding",  // Not technical
                "Quick learner",  // Meaningless
                "Team player"  // Not verifiable
            ],
            "best_for_projects": [
                "Any web development",  // Too vague
                "Building cool apps"  // Useless
            ]
        }

        Return ONLY valid JSON. No markdown, no explanation, no preamble."""
        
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
            # try:
            #     embedder = get_embedder(embedder_type="ollama") 
            #     logger.info("✅ Ollama Embedder loaded successfully")
            # except Exception as e:
            #     logger.error(f"❌ Ollama Embedder initialization failed: {e}")
            #     embedder = None

            try:
                embedder = get_embedder(embedder_type="google") 
                logger.info("✅ Google Embedder loaded successfully")
            except Exception as e:
                logger.error(f"❌ Google Embedder initialization failed: {e}")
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
                """Generates embeddings using ONLY the Google embedder."""
                if not text_input or not str(text_input).strip():
                    return None
                
                if not embedder:
                    logger.error("⚠️ No Google embedder available for vector storage")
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