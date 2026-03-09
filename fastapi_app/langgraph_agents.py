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
    task_type: str = "search_query" # Default to Nomic's search prefix
    # task_type: str = "SEMANTIC_SIMILARITY"
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity."""
    global _QDRANT_CLIENT_CACHE, _GP_EMBEDDER_CACHE
    try:
        if not DATABASE_AVAILABLE:
            return []

        if _GP_EMBEDDER_CACHE is None:
             _GP_EMBEDDER_CACHE = get_embedder(embedder_type="ollama")

        # 2. Pass task_type in model_kwargs to override the default config
        # AdalFlow embedders typically accept model_kwargs in the call
        # query_vec = _GP_EMBEDDER_CACHE(query, model_kwargs={"task_type": task_type})
        # ✅ Fixed: Ollama doesn't need task_type
        prefixed_query = f"{task_type}: {query}"
        query_vec = _GP_EMBEDDER_CACHE(query)
        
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
        self.provider_order = ["openrouter", "groq", "ollama"]
        self.provider = "ollama" # Default fallback
        
        # if self.openrouter_key:
        #     self.provider = "openrouter"
        if self.groq_key:
            self.provider = "groq"
        # elif self.deepinfra_key:
        #     self.provider = "deepinfra"
        # if self.provider == "ollama":
        #     self.provider = "ollama"

        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 2
        logger.info(f"🚀 Initial LLM provider: {self.provider}")
        
        self._init_llm_clients()

    def _init_llm_clients(self):
        # Configuration per provider
        # if self.provider == "openrouter":
        #     self.model = "openai/gpt-oss-120b:free"
        #     self.reasoning_model = "qwen/qwen3-next-80b-a3b-instruct:free"
        #     self.supported_model = "openai/gpt-oss-20b:free"
        #     self.fallback_model = "mistralai/mistral-small-3.1-24b-instruct:free"
        #     base_url = "https://openrouter.ai/api/v1"
        #     api_key = self.openrouter_key
        if self.provider == "groq":
            self.model = "meta-llama/llama-4-scout-17b-16e-instruct"
            self.reasoning_model = "qwen/qwen3-32b"
            self.supported_model = "qwen/qwen3-32b"
            self.fallback_model = "meta-llama/llama-4-scout-17b-16e-instruct"
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.groq_key
        # elif self.provider == "deepinfra":
        #     self.model = "deepseek-ai/DeepSeek-V3.2"
        #     self.reasoning_model = "deepseek-ai/DeepSeek-R1-0528"
        #     self.supported_model = "openai/gpt-oss-120b"
        #     self.fallback_model = "openai/gpt-oss-120b"
        #     base_url = "https://api.deepinfra.com/v1/openai"
        #     api_key = self.deepinfra_key
        # if self.provider == "ollama":
        #     self.model = "qwen3:8b"
        #     self.reasoning_model = "deepseek-r1"
        #     self.supported_model = "qwen3:8b"
        #     self.fallback_model = "MFDoom/deepseek-r1-tool-calling"
        #     base_url = self.ollama_url
        #     api_key = "ollama"

        self.llm_primary = ChatOpenAI(model=self.model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_reasoning = ChatOpenAI(model=self.reasoning_model, api_key=api_key, base_url=base_url, temperature=0.2, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_supported = ChatOpenAI(model=self.supported_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})
        self.llm_fallback = ChatOpenAI(model=self.fallback_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False, model_kwargs={"stream": False})

    # def _switch_to_next_provider(self) -> bool:
    #     """Attempts to switch to the next available provider in the chain."""
    #     current = self.provider_index
    #     for i in range(current + 1, len(self.provider_order)):
    #         candidate = self.provider_order[i]
            
    #         # Check for keys before switching
    #         if candidate == "openrouter" and not self.openrouter_key: continue
    #         if candidate == "groq" and not self.groq_key: continue
            
    #         # if candidate == "ollama": 
    #         #     logger.info("⚠️ Falling back to local Ollama")

    #         self.provider = candidate
    #         self.provider_index = i
    #         logger.warning(f"🔄 Switching LLM provider to: {self.provider}")
    #         self._init_llm_clients()
    #         return True
        
    #     logger.error("❌ No more LLM providers available.")
    #     return False

    def _invoke_llm(self, agent_type: str, messages, config: dict = None, tools: list = None, retries: int = 0):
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
            
            # # CHECK 1: Credit / Token Limit Issues (402)
            # if "402" in error_str or "payment_required" in error_str or "credits" in error_str:
            #     logger.warning(f"💰 Provider {self.provider} rejected due to payment/credits: {e}")
                
            #     if self._switch_to_next_provider():
            #          return self._invoke_llm(agent_type, messages, config, tools)
            #     else:
            #         # Last ditch effort: Try current provider with tiny context
            #         logger.warning("📉 Trying last resort: Reducing max_tokens to 512")
            #         self._init_llm_clients(override_max_tokens=512)
            #         try:
            #             return call_once()
            #         except:
            #             raise e

            # CHECK 2: Retryable Errors (Rate Limit, Server Error)
            is_retryable = ("rate_limit" in error_str or "429" in error_str or "500" in error_str or "503" in error_str)
            if is_retryable and retries < 3:
                # Calculate wait time: 2^0 = 1s, 2^1 = 2s, 2^2 = 4s
                wait_time = 2 ** retries
                logger.warning(f"⏳ API busy (429/500). Retrying in {wait_time} seconds... (Attempt {retries + 1}/3)")

                time.sleep(wait_time)

                return self._invoke_llm(agent_type, messages, config, tools, retries=retries + 1)
            else:
                if is_retryable:
                    logger.error("❌ Max retries reached. Giving up.")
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
    # def architect_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
    #     start_time = time.time()
    #     logger.info(f"🏗️ Agent 1: Architect - Processing {state.repo_url}")
    #     try:
    #         file_tree = "\n".join([d.meta_data.get('file_path', '') for d in state.docs])
    #         readme = next((d.text for d in state.docs if 'README' in d.meta_data.get('file_path', '')), "No README found")
            
    #     #     system_prompt = """You are a Lead Systems Architect reviewing a codebase structure.
        
    #     # Your goal is to list specific TECHNICAL CLAIMS that need verification.
    #     # Analyze the file tree and README to identify complex patterns, libraries, or architectural choices.
        
    #     # OUTPUT FORMAT:
    #     # - Architecture: (e.g., "Uses Clean Architecture with domain isolation")
    #     # - Security: (e.g., "Claims to handle JWT refresh tokens")
    #     # - Performance: (e.g., "Mentions Redis caching strategy")
    #     # - Database: (e.g., "Uses Supabase with Row Level Security")
        
    #     # Do NOT write a general summary. List specific items that can be proven True or False."""
    #         system_prompt = """You are a Technical Portfolio Analyst at a freelancer vetting platform.

    #         CONTEXT:
    #         You're evaluating a graduate/entry-level developer's portfolio project to assess their readiness for client work. This candidate was pre-selected from hundreds based on their portfolio quality. Your job is to identify WHAT THEY BUILT and HOW THEY BUILT IT.

    #         YOUR GOAL:
    #         Extract 6-10 SPECIFIC, VERIFIABLE technical claims about this project that demonstrate:
    #         1. Problem-solving approach (What real-world problem does this solve?)
    #         2. Technical execution (What technologies and patterns did they use?)
    #         3. Project completeness (Is this a finished product or abandoned experiment?)
    #         4. Skill demonstration (What capabilities does this prove they have?)

    #         FOCUS AREAS:
    #         ✅ Architecture & Design Decisions
    #         ✅ Technologies & Frameworks Used
    #         ✅ Problem Domain & Use Case
    #         ✅ Data Handling & APIs
    #         ✅ Deployment & Infrastructure (if any)
    #         ✅ User Experience & Interface Design

    #         AVOID:
    #         ❌ Code style critique ("needs better comments")
    #         ❌ Perfectionist standards ("should use TypeScript instead of JavaScript")
    #         ❌ Missing features ("doesn't have OAuth" - unless they claimed it)
    #         ❌ Academic theory ("violates SOLID principles")

    #         OUTPUT FORMAT (Use EXACT structure):

    #         PROJECT SUMMARY:
    #         [1-2 sentence description of what this project does and why it exists]

    #         TECHNICAL PROFILE:
    #         - Problem Domain: "[e.g., 'Healthcare assistant for hospital equipment tracking']"
    #         - Core Technologies: "[e.g., 'Python, Streamlit, Supabase PostgreSQL, Groq LLM API']"
    #         - Architecture Pattern: "[e.g., 'Two-agent system with tool calling for SQL generation']"
    #         - Data Management: "[e.g., 'PostgreSQL with stored procedures for query execution']"
    #         - User Interface: "[e.g., 'Streamlit chat interface with voice input support']"
    #         - Deployment Status: "[e.g., 'Production-ready with Docker configuration' OR 'Local development only']"

    #         KEY CAPABILITIES DEMONSTRATED:
    #         [List 4-6 specific skills this project proves, e.g.:]
    #         - "LLM integration with function calling for structured outputs"
    #         - "Database schema design for multi-table hospital management"
    #         - "Real-time voice transcription using Whisper API"
    #         - "Error handling with retry logic for API failures"

    #         SEARCHABLE VERIFICATION POINTS:
    #         [List specific things an investigator can search for to verify claims:]
    #         1. "Groq API client configuration and LLM model selection"
    #         2. "Supabase RPC function for SQL execution"
    #         3. "Streamlit audio recorder integration"
    #         4. "Agent system prompt engineering for SQL generation"
    #         5. "Voice-to-text pipeline using Whisper model"

    #         COMPLETENESS ASSESSMENT:
    #         [State if this is: "Fully functional product" / "MVP with core features" / "Proof of concept" / "Learning project"]

    #         Remember: These are graduates trying to get their first freelance work. Focus on what they CAN do, not what they haven't done yet. Every searchable claim must reference a specific technology, pattern, or implementation detail."""
    #         user_prompt = f"PORTFOLIO STRUCTURE:\n{file_tree}\n\nREADME:\n{readme}\n\nCreate Technical Skills Profile."
    #         messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            
    #         response = self._get_llm("primary").invoke(messages)
    #         state.blueprint = response.content
    #         logger.info(f"✅ Blueprint generated in {time.time() - start_time:.2f}s")
    #         return state
    #     except Exception as e:
    #         logger.error(f"❌ Architect node failed: {e}"); raise

    # =========================================================================
    # AGENT 1: ARCHITECT (Now Agentic)
    # =========================================================================
    def architect_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        start_time = time.time()
        logger.info(f"🏗️ Agent 1: Agentic Architect - Processing {state.repo_url}")
        
        # 1. Define the Architect's specific search tool
        @tool
        def explore_architecture(query: str) -> str:
            """Search the codebase specifically for architectural configuration, dependencies, and structural patterns.
            
            Args:
                query: e.g., "package.json", "docker-compose", "database schema", "API routes"
            """
            cid = state.metadata.get('candidate_id')
            pid = state.project_id
            
            logger.info(f"    📐 Architect Searching: '{query}'")
            
            results = qdrant_retrieve(
                query=query, 
                project_id=pid, 
                candidate_id=cid,
                top_k=3,            
                score_threshold=0.1,
                # task_type="RETRIEVAL_QUERY"
                task_type="search_query"
            )
            
            if results:
                formatted = []
                for r in results:
                    path = r.get('file_path', 'unknown')
                    code_snippet = r.get('text', '')[:1000] # Limit chunk size
                    formatted.append(f"File: {path}\nContent:\n{code_snippet}")
                return "\n---\n".join(formatted)
            else:
                return "No matching architecture or dependency files found for this query."

        # Bind the tool to the supported/tool-calling LLM
        llm_with_tools = self._get_llm("supported").bind_tools([explore_architecture])

        try:
            file_tree = "\n".join([d.meta_data.get('file_path', '') for d in state.docs])
            readme = next((d.text for d in state.docs if 'README' in d.meta_data.get('file_path', '').upper()), "No README found")
            
            system_prompt = """You are a Lead Systems Architect. 
            Your goal is to build a verifiable "Architectural Blueprint" of this candidate's project.
            
            PROTOCOL:
            1. You have the File Tree and README to start.
            2. You MUST use the `explore_architecture` tool to look at foundational files to verify the stack.
            3. Do a maximum of 3-5 searches to understand the foundation.
            4. Once you understand the system, stop searching and output the blueprint.

            OUTPUT FORMAT (When you are done searching):
            PROJECT SUMMARY:
            [1-2 sentences on what this app does]

            TECHNICAL PROFILE:
            - Core Technologies: [e.g., React, Python, PostgreSQL]
            - Architecture Pattern: [e.g., Next.js App Router, FastAPI Microservice]
            - Infrastructure: [e.g., Dockerized, Local only]

            TESTABLE CLAIMS:
            [List 5-8 specific, verifiable claims for the Investigator to check]
            1. "Uses Next.js App router with server components"
            2. "Implements JWT Authentication in middleware"
            3. "Connects to PostgreSQL using Prisma ORM"
            """
            
            history = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"FILE TREE:\n{file_tree}\n\nREADME:\n{readme}\n\nBegin your architectural discovery.")
            ]
            
            search_count = 0
            MAX_SEARCHES = 5
            MAX_TURNS = 15
            
            # The Agentic Loop
            for turn in range(MAX_TURNS):
                if len(history) > 20:
                    logger.warning("⚠️ Architect context limit reached.")
                    break
                    
                try:
                    ai_msg = llm_with_tools.invoke(history)
                except Exception as e:
                    logger.error(f"❌ Architect LLM invocation failed: {e}")
                    state.blueprint = f"Architect analysis failed: {e}"
                    break
                    
                history.append(ai_msg)
                
                # If the agent didn't call a tool, it means it generated the final blueprint!
                if not ai_msg.tool_calls:
                    state.blueprint = ai_msg.content.strip() if ai_msg.content else ""
                    break
                    
                # Execute tool calls
                for tool_call in ai_msg.tool_calls:
                    if tool_call.get("name") == "explore_architecture":
                        search_count += 1
                        
                        if search_count > MAX_SEARCHES:
                            logger.info("    ⚠️ Architect reached max searches. Forcing blueprint generation.")
                            history.append(HumanMessage(content="SYSTEM: Search budget exhausted. Output your final Architectural Blueprint now."))
                            final_response = llm_with_tools.invoke(history)
                            state.blueprint = final_response.content if final_response.content else "Incomplete blueprint generated."
                            return state
                            
                        try:
                            result = explore_architecture.invoke(tool_call)
                            history.append(ToolMessage(content=result, tool_call_id=tool_call.get("id")))
                        except Exception as e:
                            history.append(ToolMessage(content=f"Error: {e}", tool_call_id=tool_call.get("id")))

            if not state.blueprint:
                state.blueprint = "Architectural analysis incomplete."

            logger.info(f"✅ Blueprint generated in {time.time() - start_time:.2f}s using {search_count} searches.")
            return state
            
        except Exception as e:
            logger.error(f"❌ Architect node failed: {e}")
            raise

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

    # def investigator_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
    #     """
    #     Combined Detective + Analyst with enforced minimum searches.
    #     Fixed: No infinite loops, cleaner control flow, better prompts.
    #     """
    #     start_time = time.time()

    #     # Setup specific logger for tracing
    #     trace_log = setup_task_logger(f"investigator_{state.project_id}", "like.log")
        
    #     trace_log.info(f"🚀 STARTING INVESTIGATION\nPROJECT: {state.repo_url}\nBLUEPRINT: {state.blueprint[:200]}...")
    #     logger.info(f"🔍 Agent 2: Investigator - Investigating {state.project_id}")
        
    #     search_log = []
    #     MIN_SEARCHES = 5
    #     MAX_SEARCHES = 10
    #     MAX_TURNS = 20
        
    #     # ═══════════════════════════════════════════════════════════════
    #     # TOOL DEFINITION
    #     # ═══════════════════════════════════════════════════════════════
    #     @tool
    #     def search_codebase(query: str) -> str:
    #         """Search the project codebase for evidence.
            
    #         Args:
    #             query: Natural language search query describing what to find
            
    #         Returns:
    #             Formatted code snippets from matching files
    #         """
    #         cid = state.metadata.get('candidate_id')
    #         pid = state.project_id
            
    #         trace_log.info(f"❓ SEARCH QUERY: {query}")
    #         logger.info(f"    📝 Search {len(search_log)+1}: '{query}'")
            
    #         results = qdrant_retrieve(
    #             query=query, 
    #             project_id=pid, 
    #             candidate_id=cid,
    #             top_k=5,            
    #             score_threshold=0.1,
    #             # task_type="RETRIEVAL_QUERY"
    #             task_type="search_query"
    #         )
            
    #         if results:
    #             files_found = [r.get('file_path', 'unknown') for r in results]
    #             doc_trace = "\n".join([
    #                 f"   📄 [{r.get('file_path')}]: {r.get('text', '')[:300]}..." 
    #                 for r in results
    #             ])
    #             trace_log.info(f"✅ FOUND DOCUMENTS:\n{doc_trace}")
    #             logger.info(f"    ✅ Found {len(results)} matches in: {', '.join(files_found[:3])}")
                
    #             formatted = []
    #             for r in results:
    #                 path = r.get('file_path', 'unknown')
    #                 state.files_used.add(path)
    #                 code_snippet = r.get('text', '')[:1000]
    #                 formatted.append(f"File: {path}\nContent:\n{code_snippet}")
                
    #             search_log.append({
    #                 "query": query,
    #                 "found": True,
    #                 "file_count": len(results),
    #                 "files": files_found
    #             })
                    
    #             return "\n---\n".join(formatted)
    #         else:
    #             trace_log.info("❌ NO MATCHES FOUND")
    #             logger.info(f"    ❌ No matches found")
                
    #             search_log.append({
    #                 "query": query,
    #                 "found": False,
    #                 "file_count": 0,
    #                 "files": []
    #             })
                
    #             return "No matching code found."
        
    #     llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])
        
    #     # ═══════════════════════════════════════════════════════════════
    #     # IMPROVED SYSTEM PROMPT - Direct, not antagonistic
    #     # ═══════════════════════════════════════════════════════════════
    #     system_prompt = """You are a Technical Evidence Collector for portfolio verification.

    # MISSION:
    # Verify technical claims in the blueprint by searching the actual codebase. You cannot see the code directly - you MUST use the search_codebase() tool.

    # PROTOCOL:
    # 1. Read the blueprint's verification points
    # 2. For EACH claim, call search_codebase() with a specific query
    # 3. Record what you find (or don't find)
    # 4. You MUST perform at least 5 searches before providing your final report
    # 5. Maximum 10 searches total - be strategic

    # SEARCH QUERY BEST PRACTICES:

    # Good queries (specific + technical):
    # ✅ "Groq API client initialization with model configuration"
    # ✅ "PostgreSQL connection with Supabase RPC function calls"
    # ✅ "error handling with retry logic and exponential backoff"
    # ✅ "Streamlit audio recorder widget for voice input"

    # Bad queries (too vague):
    # ❌ "API"
    # ❌ "database"  
    # ❌ "good code"

    # EVIDENCE FORMAT:
    # For each claim you investigate, record:

    # CLAIM: [From blueprint]
    # SEARCH: "[Query you used]"
    # RESULT: [Quote file path + code snippet OR "No evidence found"]
    # VERDICT: ✅ VERIFIED / ⚠️ PARTIAL / ❌ NOT FOUND

    # RULES:
    # - Quote ACTUAL CODE from search results
    # - If 2 searches find nothing for a claim, move to next claim
    # - Focus on whether features EXIST and WORK, not code style
    # - Keep searching until you hit 5 minimum or 10 maximum

    # Start by identifying the first searchable claim from the blueprint."""

    #     # ═══════════════════════════════════════════════════════════════
    #     # CONVERSATION INITIALIZATION
    #     # ═══════════════════════════════════════════════════════════════
    #     history = [
    #         SystemMessage(content=system_prompt),
    #         HumanMessage(content=f"BLUEPRINT:\n{state.blueprint}\n\nBegin investigation. Call search_codebase() for your first claim.")
    #     ]
        
    #     logger.info(f"    📋 Blueprint to investigate:\n{state.blueprint[:300]}...")
        
    #     search_count = 0
        
    #     # ═══════════════════════════════════════════════════════════════
    #     # MAIN AGENT LOOP - FIXED CONTROL FLOW
    #     # ═══════════════════════════════════════════════════════════════
    #     for turn in range(MAX_TURNS):
    #         # Safety: Stop if context explodes
    #         if len(history) > 30:
    #             logger.warning(f"⚠️ Context limit reached at turn {turn+1}")
    #             trace_log.warning("⚠️ Context size limit - forcing conclusion")
    #             break
            
    #         # Invoke LLM
    #         try:
    #             ai_msg = llm_with_tools.invoke(history)
    #         except Exception as e:
    #             logger.error(f"❌ LLM invocation failed: {e}")
    #             trace_log.error(f"❌ CRITICAL ERROR: {e}")
    #             state.evidence = f"Investigation failed: {e}"
    #             break

    #         # Log agent's reasoning
    #         if ai_msg.content:
    #             trace_log.info(f"🤔 AGENT REASONING:\n{ai_msg.content}")
            
    #         history.append(ai_msg)
            
    #         # ═══════════════════════════════════════════════════════════════
    #         # DECISION POINT: Did agent try to finish?
    #         # ═══════════════════════════════════════════════════════════════
    #         if not ai_msg.tool_calls:
    #             # Agent wants to conclude
                
    #             if search_count >= MIN_SEARCHES:
    #                 # ✅ Allowed to finish - enough searches done
    #                 final_content = ai_msg.content.strip() if ai_msg.content else ""
                    
    #                 if not final_content:
    #                     # Fallback if model returned empty (e.g., <think> tag stripped)
    #                     final_content = (
    #                         f"Investigation concluded after {search_count} searches.\n"
    #                         f"Files examined: {', '.join(list(state.files_used)[:10])}"
    #                     )
    #                     trace_log.warning("⚠️ Empty content - using fallback summary")

    #                 trace_log.info(f"🏁 INVESTIGATION COMPLETE ({search_count} searches)\nFINAL EVIDENCE:\n{final_content}")
    #                 state.evidence = final_content
    #                 logger.info(f"    🏁 Complete: {search_count} searches performed")
    #                 break
                
    #             else:
    #                 # ❌ Not enough searches yet - force continuation
    #                 remaining = MIN_SEARCHES - search_count
    #                 logger.info(f"    ⚠️ Only {search_count}/{MIN_SEARCHES} searches - forcing continuation")
                    
    #                 force_msg = HumanMessage(content=f"""You have only searched {search_count} times. You need {remaining} more searches.

    # Look at the blueprint and identify specific technical claims to verify. Call search_codebase() NOW with one of these patterns:

    # Examples:
    # - search_codebase("database schema with table definitions and relationships")
    # - search_codebase("API endpoint handlers and route definitions") 
    # - search_codebase("authentication middleware and JWT token validation")

    # Continue investigation.""")
    #                 history.append(force_msg)
    #                 continue  # Loop again without concluding
            
    #         # ═══════════════════════════════════════════════════════════════
    #         # TOOL EXECUTION: Agent made search calls
    #         # ═══════════════════════════════════════════════════════════════
    #         for tool_call in ai_msg.tool_calls:
    #             if tool_call.get("name") == "search_codebase":
    #                 search_count += 1
                    
    #                 # Hard limit on total searches
    #                 if search_count > MAX_SEARCHES:
    #                     logger.warning(f"⚠️ Max searches ({MAX_SEARCHES}) reached")
    #                     trace_log.warning(f"⚠️ Search budget exhausted at {MAX_SEARCHES}")
    #                     final_msg = HumanMessage(content="SYSTEM: You've reached the search limit. Provide your final evidence summary now based on what you've found.")
    #                     history.append(final_msg)
                        
    #                     # Force final response
    #                     final_response = llm_with_tools.invoke(history)
    #                     state.evidence = final_response.content if final_response.content else "Investigation reached search limit."
    #                     return state
                    
    #                 # Execute the search
    #                 try:
    #                     result = search_codebase.invoke(tool_call)
    #                     history.append(ToolMessage(
    #                         content=result, 
    #                         tool_call_id=tool_call.get("id")
    #                     ))
    #                 except Exception as e:
    #                     error_msg = f"Search error: {e}"
    #                     logger.warning(f"⚠️ {error_msg}")
    #                     trace_log.error(f"❌ Search failed: {e}")
    #                     history.append(ToolMessage(
    #                         content=error_msg, 
    #                         tool_call_id=tool_call.get("id")
    #                     ))
        
    #     # ═══════════════════════════════════════════════════════════════
    #     # FALLBACK: Loop exited without clean conclusion
    #     # ═══════════════════════════════════════════════════════════════
    #     if not state.evidence:
    #         logger.warning("⚠️ Investigation loop ended without final evidence")
    #         trace_log.warning("⚠️ Loop ended abnormally")
    #         state.evidence = (
    #             f"Investigation incomplete. Performed {search_count} searches but "
    #             f"no final analysis generated. Files examined: {', '.join(list(state.files_used)[:10])}"
    #         )
        
    #     # ═══════════════════════════════════════════════════════════════
    #     # FINAL LOGGING & METADATA
    #     # ═══════════════════════════════════════════════════════════════
    #     duration = time.time() - start_time
    #     successful_searches = sum(1 for s in search_log if s["found"])
        
    #     logger.info(f"✅ Investigator completed in {duration:.2f}s")
    #     logger.info(f"   📊 {search_count} searches | {successful_searches} found results | {search_count - successful_searches} found nothing")
        
    #     trace_log.info(f"📊 INVESTIGATION SUMMARY:\n"
    #                 f"Duration: {duration:.2f}s\n"
    #                 f"Searches: {search_count}\n"
    #                 f"Successful: {successful_searches}\n"
    #                 f"Files Used: {len(state.files_used)}")
        
    #     # Store search history for debugging
    #     if "search_history" not in state.metadata:
    #         state.metadata["search_history"] = []
    #     state.metadata["search_history"].extend(search_log)
        
    #     return state

    def investigator_node(self, state):
        """
        Deep 5-phase investigation of a candidate's project.
        Replaces the basic search-and-verify loop with genuine understanding assessment.
        
        Args:
            state: ProjectAnalysisState with blueprint, docs, project_id, metadata
            
        Returns:
            state with evidence, questions, red_flags, authenticity_score populated
        """
        start_time = time.time()
        logger.info(f"🔍 Investigator v2 - Deep Analysis: {state.project_id}")

        # =========================================================================
        # PHASE TRACKING
        # =========================================================================
        phase_results = {
            "authenticity": "",
            "decision_archaeology": "",
            "conceptual_depth": "",
            "red_flags": "",
            "interview_questions": []
        }

        # =========================================================================
        # SHARED SEARCH TOOL (used across all phases)
        # =========================================================================
        search_log = []

        @tool
        def search_codebase(query: str) -> str:
            """Search the project codebase for specific code patterns, implementations, or evidence.
            
            Args:
                query: Specific technical query - what pattern or implementation to find
                
            Returns:
                Matching file paths and code snippets
            """
            cid = state.metadata.get('candidate_id')
            pid = state.project_id

            logger.info(f"    🔎 Search: '{query}'")

            results = qdrant_retrieve(
                query=query,
                project_id=pid,
                candidate_id=cid,
                top_k=5,
                score_threshold=0.1,
                task_type="search_query"
            )

            if results:
                files_found = [r.get('file_path', 'unknown') for r in results]
                logger.info(f"    ✅ Found in: {', '.join(files_found[:3])}")

                formatted = []
                for r in results:
                    path = r.get('file_path', 'unknown')
                    state.files_used.add(path)
                    snippet = r.get('text', '')[:1000]
                    formatted.append(f"FILE: {path}\n---\n{snippet}")

                search_log.append({"query": query, "found": True, "files": files_found})
                return "\n\n".join(formatted)
            else:
                logger.info(f"    ❌ No results for: '{query}'")
                search_log.append({"query": query, "found": False, "files": []})
                return "No matching code found."

        llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])

        # =========================================================================
        # HELPER: Run a single-purpose agentic phase
        # =========================================================================
        def run_phase(phase_name: str, system_prompt: str, user_message: str,
                    min_searches: int = 3, max_searches: int = 6, max_turns: int = 15) -> str:
            """
            Generic agentic loop for a single investigation phase.
            Returns the agent's final text output for that phase.
            """
            logger.info(f"  ▶ Phase: {phase_name}")
            history = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_message)
            ]

            search_count = 0
            result_text = ""

            for turn in range(max_turns):
                if len(history) > 25:
                    logger.warning(f"  ⚠️ {phase_name}: Context limit hit at turn {turn}")
                    break

                try:
                    ai_msg = llm_with_tools.invoke(history)
                except Exception as e:
                    logger.error(f"  ❌ {phase_name} LLM error: {e}")
                    result_text = f"Phase failed: {e}"
                    break

                history.append(ai_msg)

                if not ai_msg.tool_calls:
                    # Agent is done
                    if search_count >= min_searches:
                        result_text = ai_msg.content.strip() if ai_msg.content else ""
                        logger.info(f"  ✅ {phase_name} complete ({search_count} searches)")
                        break
                    else:
                        # Force more searches
                        remaining = min_searches - search_count
                        history.append(HumanMessage(
                            content=f"You need {remaining} more searches before concluding. "
                                    f"Use search_codebase() to investigate more."
                        ))
                        continue

                # Execute tool calls
                for tool_call in ai_msg.tool_calls:
                    if tool_call.get("name") == "search_codebase":
                        search_count += 1

                        if search_count > max_searches:
                            history.append(HumanMessage(
                                content="SYSTEM: Search budget reached. Provide your final analysis now."
                            ))
                            final = llm_with_tools.invoke(history)
                            result_text = final.content if final.content else ""
                            return result_text

                        try:
                            result = search_codebase.invoke(tool_call)
                            history.append(ToolMessage(
                                content=result,
                                tool_call_id=tool_call.get("id")
                            ))
                        except Exception as e:
                            history.append(ToolMessage(
                                content=f"Search error: {e}",
                                tool_call_id=tool_call.get("id")
                            ))

            return result_text or f"{phase_name} analysis incomplete."

        # =========================================================================
        # PHASE 1: AUTHENTICITY DETECTOR
        # =========================================================================
        # PURPOSE: Determine if the candidate actually wrote this code.
        # HOW IT WORKS: Searches for personal traces that only appear in genuinely
        # authored code - debugging artifacts, personal naming, iterative comments,
        # TODO notes, and checks README vs actual implementation accuracy.
        # NO CANDIDATE NEEDED: Reads code only.
        # =========================================================================
        phase_results["authenticity"] = run_phase(
            phase_name="Authenticity Detector",

            system_prompt="""You are a Code Forensics Specialist. Your job is to determine
    if this candidate genuinely wrote this code or copied it from a tutorial/GitHub.

    You CANNOT tell by complexity alone — simple code can be authentic.
    You MUST search for FORENSIC TRACES that reveal actual authorship.

    WHAT TO SEARCH FOR:

    SIGNS OF GENUINE AUTHORSHIP (search for these):
    ✅ Personal debug traces: print("test"), console.log("here"), # TODO fix this
    ✅ Commented-out experiments: blocks of code they tried and abandoned
    ✅ Inconsistent but LOGICAL naming: their own naming style throughout
    ✅ Error messages written in their own voice (not generic library messages)
    ✅ Commits or file history showing iteration
    ✅ README that ACCURATELY describes what the code actually does
    ✅ Custom solutions where a library could have been used instead
    ✅ Incomplete features with explanatory comments ("will add later")
    ✅ Code that solves a problem in a slightly unusual way (their own approach)

    SIGNS OF COPIED/TUTORIAL CODE (search for these):
    ❌ Generic names throughout: myApp, testUser, exampleData, todo_item
    ❌ README describes a different app or uses tutorial placeholder text
    ❌ Code structure matches popular YouTube tutorial exactly
    ❌ All styling copied verbatim from a CSS framework example
    ❌ Single structure with zero deviation from framework boilerplate
    ❌ No debugging traces whatsoever (too clean = never actually ran it)

    SEARCH STRATEGY:
    1. Search for debugging artifacts: "print test debug TODO FIXME"
    2. Search for custom error messages or personal comments
    3. Check README accuracy against actual implementation
    4. Look for incomplete/work-in-progress sections
    5. Search for custom utilities they wrote instead of using libraries

    OUTPUT FORMAT:
    AUTHENTICITY ASSESSMENT:
    Score: [High/Medium/Low confidence this is their own work]

    Evidence FOR authenticity:
    - [Specific file + what you found]

    Evidence AGAINST authenticity:
    - [Specific file + what you found]

    Verdict: [Genuine / Likely Copied / Mixed - explain in 2-3 sentences]""",

            user_message=f"""BLUEPRINT (what they claim to have built):
    {state.blueprint}

    FILE LIST:
    {chr(10).join([d.meta_data.get('file_path', '') for d in state.docs][:30])}

    Search the codebase for authenticity evidence. Start with debug traces and personal comments.""",

            min_searches=3,
            max_searches=6
        )

        # =========================================================================
        # PHASE 2: DECISION ARCHAEOLOGY
        # =========================================================================
        # PURPOSE: Find evidence of CONSCIOUS technical choices.
        # HOW IT WORKS: Searches for places where the candidate chose ONE approach
        # over another. Comments explaining WHY, custom implementations where a
        # library exists, unusual choices with reasoning visible in code.
        # This distinguishes "followed tutorial" from "understood and decided."
        # NO CANDIDATE NEEDED: The code itself is the evidence.
        # =========================================================================
        phase_results["decision_archaeology"] = run_phase(
            phase_name="Decision Archaeology",

            system_prompt="""You are a Technical Decision Analyst. Your job is to find evidence
    that this candidate made CONSCIOUS CHOICES rather than just following instructions.

    KEY INSIGHT: Good decisions don't require complex code. A junior who chose
    PostgreSQL over SQLite because "this app needs concurrent users" and wrote a 
    comment explaining that shows MORE understanding than someone who built a 
    complex system without knowing why.

    WHAT TO HUNT FOR:

    EVIDENCE OF REAL DECISIONS:
    ✅ Comments explaining WHY: "# Using polling instead of websockets - cheaper to host"
    ✅ Custom implementation where a library exists (they knew it, chose not to use it)
    ✅ Configuration that shows awareness of deployment: environment variables, Docker
    ✅ Unusual architecture choice with logical reasoning visible
    ✅ TODO comments that show they knew about limitations
    ✅ Error handling that goes BEYOND the basic tutorial pattern
    ✅ A tradeoff comment: "# This is slower but more readable"
    ✅ Any place they questioned the easy path and took a harder one

    EVIDENCE OF TUTORIAL FOLLOWING:
    ❌ Structure is IDENTICAL to a well-known boilerplate
    ❌ No comments explaining architectural choices
    ❌ Used every default setting without any customization
    ❌ All configuration is exactly what the quickstart guide shows
    ❌ No evidence they hit problems and had to solve them

    SEARCH STRATEGY:
    1. Search for comments containing "because", "instead of", "tradeoff", "chose"
    2. Look for custom utility functions they wrote when a library would work
    3. Find error handling - is it generic or thoughtful?
    4. Search for configuration files - are they customized or default?
    5. Look for any place they deviated from the obvious/easy path

    OUTPUT FORMAT:
    DECISION ARCHAEOLOGY REPORT:

    Conscious Decisions Found:
    - [Decision]: [File + evidence] → [What this shows about their understanding]

    Tutorial-Following Patterns Found:
    - [Pattern]: [File + evidence]

    Verdict: [Decisive Developer / Mixed / Tutorial Follower]
    Summary: [2-3 sentences on their decision-making maturity]""",

            user_message=f"""BLUEPRINT:
    {state.blueprint}

    Hunt for evidence of real technical decisions. Search for comments explaining choices,
    custom implementations, and configuration decisions.""",

            min_searches=3,
            max_searches=6
        )

        # =========================================================================
        # PHASE 3: CONCEPTUAL UNDERSTANDING PROBER
        # =========================================================================
        # PURPOSE: Does the candidate understand the CONCEPTS behind what they used?
        # HOW IT WORKS: For each major technology found in the blueprint, searches
        # for implementation patterns that reveal DEPTH vs SURFACE understanding.
        # Example: Used JWT → shallow = copied token check, deep = understands
        # expiry, refresh, storage vulnerabilities, and implemented accordingly.
        # NO CANDIDATE NEEDED: Implementation patterns are fingerprints of understanding.
        # =========================================================================
        phase_results["conceptual_depth"] = run_phase(
            phase_name="Conceptual Understanding Prober",

            system_prompt="""You are a Technical Depth Assessor. For each major technology
    or pattern in this project, you must determine: did they USE it, or do they UNDERSTAND it?

    FRAMEWORK: For every significant technology, understanding shows up in code as:

    AUTHENTICATION (if used):
    SHALLOW: Copied token validation, no refresh logic, secret hardcoded
    DEEP: Middleware properly validates claims, refresh rotation exists, 
            secure storage (httpOnly cookies), expiry handled gracefully

    DATABASE (if used):
    SHALLOW: Raw SQL strings, no connection pooling, no error handling
    DEEP: Parameterized queries (shows SQL injection awareness), 
            transactions for multi-step operations, proper indexing

    API DESIGN (if used):
    SHALLOW: All endpoints return 200, no input validation, no versioning
    DEEP: Proper HTTP status codes, input sanitization, rate limiting awareness

    LLM/AI INTEGRATION (if used):
    SHALLOW: Hardcoded prompts, no error handling for API failures, 
            no token limit awareness
    DEEP: Dynamic prompt construction, retry logic, token counting/truncation,
            fallback behavior when API is down

    ERROR HANDLING (universal):
    SHALLOW: try/catch that swallows errors silently, generic "something went wrong"
    DEEP: Specific error types caught, errors logged properly, user-facing 
            messages are different from dev-facing logs

    SEARCH STRATEGY:
    For each major tech in the blueprint:
    1. Search for its CRITICAL implementation detail (e.g., "JWT secret" / "SQL parameters")
    2. Search for its ERROR HANDLING (e.g., "auth error" / "database connection failed")
    3. Search for its EDGE CASE handling (what happens when it breaks?)

    OUTPUT FORMAT:
    CONCEPTUAL DEPTH ASSESSMENT:

    For each technology analyzed:
    TECHNOLOGY: [Name]
    Evidence of DEEP understanding: [File + specific code pattern found]
    Evidence of SHALLOW understanding: [File + specific code pattern found]
    Depth Score: [Deep / Adequate / Surface-Level]
    What this means: [Plain English explanation for a non-technical client]

    Overall Conceptual Score: [Strong / Adequate / Weak]
    Summary: [2-3 sentences - does this person understand what they built?]""",

            user_message=f"""BLUEPRINT (technologies to probe):
    {state.blueprint}

    For each major technology listed in the blueprint, search for implementation patterns
    that reveal depth of understanding. Start with the most critical technology.""",

            min_searches=4,
            max_searches=8
        )

        # =========================================================================
        # PHASE 4: RED FLAG SCANNER
        # =========================================================================
        # PURPOSE: Identify risks a client would face hiring this person.
        # HOW IT WORKS: Actively searches for security vulnerabilities, hardcoded
        # credentials, missing error handling on critical paths, practices that
        # would cause client projects to fail or be compromised.
        # THIS IS CRITICAL: If Vetrics sends a candidate who ships code with a
        # hardcoded API key, that's YOUR platform's reputation problem.
        # NO CANDIDATE NEEDED: Searches code directly.
        # =========================================================================
        phase_results["red_flags"] = run_phase(
            phase_name="Red Flag Scanner",

            system_prompt="""You are a Security and Quality Risk Assessor for a hiring platform.
    Your job is to find issues that would cause problems if this candidate worked on a client project.

    CRITICAL: You are protecting the platform's reputation. If Vetrics recommends someone
    who ships a project with hardcoded API keys, that's our problem.

    SEARCH FOR THESE IN ORDER OF SEVERITY:

    🔴 CRITICAL (would cause immediate client harm):
    - Hardcoded credentials: search "password", "secret", "api_key", "token" in code files
    - SQL injection: raw string concatenation in database queries
    - Passwords stored in plaintext (not hashed)
    - Authentication that can be bypassed

    🟠 HIGH (would cause production failures):
    - No error handling on critical paths (payment, auth, data write)
    - Infinite loops with no exit condition
    - Missing environment variable handling (app crashes if .env missing)
    - API calls with no timeout or retry logic

    🟡 MEDIUM (technical debt that affects clients):
    - No input validation on user-facing forms
    - Secrets in git history patterns (hardcoded then removed)
    - No logging of critical operations
    - Magic numbers/strings throughout (unmaintainable code)

    🟢 LOW (best practice gaps):
    - No tests whatsoever
    - Dead code / unused imports throughout
    - Inconsistent code style (hard for teams to work with)

    SEARCH STRATEGY:
    1. Search: "password secret key token api_key hardcoded"
    2. Search: "sql query string concatenation format"
    3. Search: "except pass bare except error swallow"
    4. Search: "input validation sanitize form data"
    5. Search: "while True infinite loop no break"
    6. Search: "os.environ required missing crash"

    OUTPUT FORMAT:
    RED FLAG REPORT:

    🔴 CRITICAL ISSUES: [count]
    [Issue]: Found in [file] - [specific risk to client]

    🟠 HIGH ISSUES: [count]  
    [Issue]: Found in [file] - [what would happen in production]

    🟡 MEDIUM ISSUES: [count]
    [Issue]: Found in [file] - [technical debt description]

    🟢 LOW ISSUES: [count]
    [Issue]: Found in [file]

    OVERALL RISK LEVEL: [High / Medium / Low / Clean]
    Client Advisory: [1-2 sentences - what should a client know before hiring this person?]""",

            user_message=f"""BLUEPRINT:
    {state.blueprint}

    FILE LIST:
    {chr(10).join([d.meta_data.get('file_path', '') for d in state.docs][:30])}

    Scan for security vulnerabilities and production risks. Start with credential exposure.""",

            min_searches=4,
            max_searches=7
        )

        # =========================================================================
        # PHASE 5: INTERVIEW QUESTION ENGINE
        # =========================================================================
        # PURPOSE: Generate questions that ONLY someone who wrote this code can answer.
        # HOW IT WORKS: Uses everything found in phases 1-4 to generate targeted
        # questions. Questions are stored in Qdrant for TWO uses:
        #   - PATH A: AI Interviewer (future) - candidate answers via platform
        #   - PATH B: Client Interview Guide (immediate) - client asks manually
        # IMPORTANT: These are NOT generic "explain JWT" questions. They are
        # code-specific: "In your auth.py line 47, you check token expiry AFTER
        # executing the query. Why? What's the risk there?"
        # NO CANDIDATE NEEDED: Questions are generated from code analysis.
        # =========================================================================

        # This phase uses the primary LLM directly (no tools needed - synthesizing findings)
        question_prompt = f"""You are a Senior Developer preparing for a technical interview
    with a junior developer who built this project.

    You have deep intelligence from code analysis:

    AUTHENTICITY FINDINGS:
    {phase_results["authenticity"]}

    DECISION MAKING EVIDENCE:
    {phase_results["decision_archaeology"]}

    CONCEPTUAL DEPTH FINDINGS:
    {phase_results["conceptual_depth"]}

    RED FLAGS FOUND:
    {phase_results["red_flags"]}

    YOUR MISSION:
    Generate 10 interview questions that ONLY the person who built this code can answer correctly.
    Generic questions like "explain REST APIs" are USELESS. Every question must reference
    something SPECIFIC from this codebase.

    QUESTION CATEGORIES (generate 2 questions per category):

    [UNDERSTANDING] - Tests if they grasp WHY they used what they used
    Example: "You used Supabase Row Level Security. Walk me through why you enabled it
    on the profiles table specifically. What would happen if you disabled it?"

    [DECISION] - Probes the choices they made (from Decision Archaeology findings)  
    Example: "I see you wrote your own retry logic instead of using a library.
    What made you do that, and what edge cases does your version handle?"

    [DEPTH] - Exposes surface vs deep understanding (from Conceptual Depth findings)
    Example: "Your JWT tokens expire in 24 hours. If a user logs out, can another 
    person use their token in that 24-hour window? How would you fix that?"

    [RED FLAG PROBE] - Directly addresses issues found (from Red Flag findings)
    Example: "Your config.py has the Supabase key directly in the file. 
    What's the risk there, and how would you fix it for a production deployment?"

    [DEBUGGING] - Would they know how to fix it when it breaks?
    Example: "Your Groq API call sometimes returns an empty string. 
    Walk me through how you'd debug that in production."

    RULES:
    - Every question MUST reference a specific file, function, or implementation found in the code
    - Questions should be answerable differently by someone who truly built it vs someone who copied it
    - Difficulty should match their apparent level - don't ask about distributed systems if they built an MVP
    - Frame questions curiously, not aggressively ("Walk me through..." not "Explain why you did this wrong...")

    OUTPUT FORMAT (JSON array for database storage):
    Return a JSON array of question objects:
    [
    {{
        "category": "UNDERSTANDING",
        "question": "Full question text referencing specific code",
        "what_good_answer_shows": "What a genuine author would know",
        "red_flag_answer": "What a tutorial copier would say",
        "references_file": "filename.py"
    }},
    ...
    ]

    Return ONLY the JSON array. No preamble."""

        try:
            question_response = self._get_llm("primary").invoke([
                SystemMessage(content="You are a technical interview question generator. Return ONLY valid JSON."),
                HumanMessage(content=question_prompt)
            ])
            
            # Parse the JSON questions
            import json
            import re
            content = question_response.content
            # Clean any markdown fences
            content = re.sub(r"```json\s*|```\s*", "", content)
            start = content.find("[")
            end = content.rfind("]")
            if start != -1 and end != -1:
                questions_json = json.loads(content[start:end+1])
                phase_results["interview_questions"] = questions_json
                logger.info(f"  ✅ Generated {len(questions_json)} interview questions")
            else:
                logger.warning("  ⚠️ Could not parse interview questions JSON")
                phase_results["interview_questions"] = []
        except Exception as e:
            logger.error(f"  ❌ Interview question generation failed: {e}")
            phase_results["interview_questions"] = []

        # =========================================================================
        # SYNTHESIZE ALL PHASES INTO FINAL EVIDENCE
        # =========================================================================
        # This is what the Reporter agent reads to write the client report.
        # Questions are stored separately for the AI Interviewer / Client Guide.
        # =========================================================================

        state.evidence = f"""
    ═══════════════════════════════════════════════════════
    DEEP INVESTIGATION REPORT
    Project: {state.repo_url}
    Phases Completed: Authenticity | Decisions | Depth | Red Flags | Questions
    ═══════════════════════════════════════════════════════

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    PHASE 1: AUTHENTICITY ASSESSMENT
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    {phase_results["authenticity"]}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    PHASE 2: DECISION ARCHAEOLOGY
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    {phase_results["decision_archaeology"]}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    PHASE 3: CONCEPTUAL UNDERSTANDING DEPTH
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    {phase_results["conceptual_depth"]}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    PHASE 4: RED FLAGS & CLIENT RISKS
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    {phase_results["red_flags"]}

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    PHASE 5: INTERVIEW INTELLIGENCE
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    {len(phase_results["interview_questions"])} code-specific interview questions generated.
    Stored separately for: (A) AI Interviewer feature, (B) Client Interview Guide.
    Questions probe: understanding, decision-making, depth, red flag awareness, debugging.
    """

        # Store questions separately in state metadata for persistence agent
        # The persistence_node will store these in Qdrant under content_type="interview_questions"
        # so the AI Interviewer and Client Guide features can retrieve them later.
        state.metadata["interview_questions"] = phase_results["interview_questions"]
        state.metadata["authenticity_raw"] = phase_results["authenticity"]
        state.metadata["red_flags_raw"] = phase_results["red_flags"]

        # =========================================================================
        # FINAL LOGGING
        # =========================================================================
        duration = time.time() - start_time
        total_searches = len(search_log)
        successful = sum(1 for s in search_log if s["found"])

        logger.info(f"✅ Investigator v2 complete in {duration:.2f}s")
        logger.info(f"   📊 {total_searches} total searches | {successful} found results")
        logger.info(f"   📋 {len(phase_results['interview_questions'])} interview questions generated")
        logger.info(f"   🔍 Phases: authenticity ✓ | decisions ✓ | depth ✓ | red_flags ✓ | questions ✓")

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
        response = self._get_llm("primary").invoke(messages)
        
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

            # 5. Primary Strengths Safety Check
            if "primary_strengths" not in state.encoded_data or not isinstance(state.encoded_data["primary_strengths"], list):
                state.encoded_data["primary_strengths"] = []

        except Exception as e:
            logger.error(f"JSON parse failed: {e}")
            # Fallback data structure
            state.encoded_data = {
                "error": "parse_failed",
                "vetted_score": 50,
                "readiness_level": "guidance_needed",
                "supervision_level": "active_mentorship",
                "portfolio_quality": "competent",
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

        interview_questions = state.metadata.get("interview_questions", [])
        if interview_questions:
            try:
                import json as _json
                questions_text = _json.dumps(interview_questions, indent=2)
                
                # Embed a searchable summary so retrieval works well
                questions_summary = "Interview questions: " + " | ".join([
                    q.get("question", "") for q in interview_questions
                ])
                questions_vec = get_embedding_safe(questions_summary)
                
                if questions_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="interview_questions",  # ← fetched by chat suggestion API
                        text=questions_text,                 # full JSON stored as text
                        embedding=questions_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored {len(interview_questions)} interview questions")
            except Exception as e:
                logger.warning(f"   ⚠️ Failed to store interview questions: {e}")

        # --- PART 2E: Store Red Flags (shown in client risk section) ---
        red_flags_text = state.metadata.get("red_flags_raw", "")
        if red_flags_text and red_flags_text.strip():
            try:
                flags_vec = get_embedding_safe(red_flags_text)
                if flags_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="red_flags",  # ← shown in client dashboard risk section
                        text=red_flags_text,
                        embedding=flags_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored red flags assessment")
            except Exception as e:
                logger.warning(f"   ⚠️ Failed to store red flags: {e}")

        # --- PART 2F: Store Authenticity Report (shown on candidate profile) ---
        authenticity_text = state.metadata.get("authenticity_raw", "")
        if authenticity_text and authenticity_text.strip():
            try:
                auth_vec = get_embedding_safe(authenticity_text)
                if auth_vec:
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="authenticity",  # ← trust signal on candidate profile
                        text=authenticity_text,
                        embedding=auth_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored authenticity assessment")
            except Exception as e:
                logger.warning(f"   ⚠️ Failed to store authenticity: {e}")

    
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
                """Generates embeddings using ONLY the Google embedder."""
                # if not text_input or not str(text_input).strip():
                #     return None

                # ✅ Fixed variable name to text_input
                if not text_input or not str(text_input).strip():
                    print("Skipping empty string embedding to save API calls/prevent errors.")
                    return None
                
                if not embedder:
                    logger.error("⚠️ No Ollama embedder available for vector storage")
                    return None

                try:
                    # Note: Local Ollama does not require rate limit sleep
                    prefixed_text = f"search_document: {text_input}"
                    # res = embedder(text_input)
                    res = embedder(prefixed_text)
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