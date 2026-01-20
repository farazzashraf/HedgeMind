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
    top_k: int = 3, # Reduced from 5 to save context space
    score_threshold: float = 0.35,
    file_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity."""
    global _QDRANT_CLIENT_CACHE, _GP_EMBEDDER_CACHE
    try:
        if not DATABASE_AVAILABLE:
            return []

        if _GP_EMBEDDER_CACHE is None:
             _GP_EMBEDDER_CACHE = get_embedder(embedder_type="google")
        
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

def semantic_retrieve(
    documents: List[Document],
    query: str,
    top_k: int = 5,
    candidate_id: Optional[str] = None,
    project_id: Optional[str] = None,
    use_qdrant: bool = True
) -> List[Document]:
    """Retrieve relevant documents using semantic similarity (Qdrant or Local Fallback)."""
    if not documents:
        return []

    if use_qdrant and DATABASE_AVAILABLE:
        try:
            qdrant_results = qdrant_retrieve(
                query=query,
                candidate_id=candidate_id,
                project_id=project_id,
                top_k=top_k,
                score_threshold=0.5
            )
            if qdrant_results:
                docs = []
                for r in qdrant_results:
                    doc = Document(
                        text=r.get('text', ''),
                        meta_data={
                            'file_path': r.get('file_path', ''),
                            'file_type': r.get('file_type', ''),
                            'is_code': r.get('is_code', True),
                            'score': r.get('score', 0.0),
                            'candidate_id': r.get('candidate_id'),
                            'project_id': r.get('project_id')
                        }
                    )
                    docs.append(doc)
                return docs
        except Exception as e:
            logger.warning(f"Qdrant retrieval failed, falling back to local: {e}")

    # Fallback: Local in-memory
    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(query_vec.data[0], 'embedding') else query_vec.data

        scored = []
        for doc in documents:
            if hasattr(doc, 'vector') and doc.vector:
                q, d = np.array(query_vec).flatten(), np.array(doc.vector).flatten()
                norm = np.linalg.norm(q) * np.linalg.norm(d)
                similarity = np.dot(q, d) / norm if norm != 0 else 0.0
                scored.append((doc, similarity))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]
    except Exception as e:
        logger.error(f"Local retrieval error: {e}")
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

        if self.openrouter_key:
            self.provider = "openrouter"
        elif self.groq_key:
            self.provider = "groq"
        else:
            self.provider = "ollama"

        logger.info(f"LLM provider selection: {self.provider}")
        
        self.provider_order = ["openrouter", "groq", "ollama"]
        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 0
        self._init_llm_clients()

    def _init_llm_clients(self):
        # Configuration per provider
        # if self.provider == "openrouter":
        #     self.model = "openai/gpt-oss-120b"
        #     self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
        #     self.supported_model = "meta-llama/llama-3.3-70b-instruct:free"
        #     self.fallback_model = "mistralai/devstral-2512:free"
        #     base_url = "https://openrouter.ai/api/v1"
        #     api_key = self.openrouter_key
        # elif self.provider == "groq":
        #     self.model = "llama-3.3-70b-versatile"
        #     self.reasoning_model = "deepseek-r1-distill-llama-70b"
        #     self.supported_model = "llama-3.1-8b-instant"
        #     self.fallback_model = "llama-3.1-8b-instant"
        #     base_url = "https://api.groq.com/openai/v1"
        #     api_key = self.groq_key
        # else:
        self.model = "MFDoom/deepseek-r1-tool-calling"
        self.reasoning_model = "deepseek-r1"
        self.supported_model = "MFDoom/deepseek-r1-tool-calling"
        self.fallback_model = "MFDoom/deepseek-r1-tool-calling"
        base_url = self.ollama_url
        api_key = "ollama"

        # Initialize clients with reasonable max_tokens to prevent pre-emptive credit rejection
        # Explicitly disable streaming to avoid 400 errors when tools are bound
        self.llm_primary = ChatOpenAI(model=self.model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False)
        self.llm_reasoning = ChatOpenAI(model=self.reasoning_model, api_key=api_key, base_url=base_url, temperature=0.2, max_tokens=4096, streaming=False)
        self.llm_supported = ChatOpenAI(model=self.supported_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False)
        self.llm_fallback = ChatOpenAI(model=self.fallback_model, api_key=api_key, base_url=base_url, temperature=0.1, max_tokens=4096, streaming=False)

    def _switch_to_next_provider(self) -> bool:
        current = self.provider_index
        for i in range(current + 1, len(self.provider_order)):
            candidate = self.provider_order[i]
            if candidate == "openrouter" and not self.openrouter_key: continue
            if candidate == "groq" and not self.groq_key: continue
            
            # Note: Ollama doesn't require a key check as it's the final local fallback
            if candidate == "ollama":
                 logger.info("Reaching final local fallback: Ollama")

            self.provider = candidate
            self.provider_index = i
            logger.warning(f"Switching LLM provider to: {self.provider}")
            self._init_llm_clients()
            return True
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
            if config: 
                llm = llm.with_config(config)
            if tools:
                llm = llm.bind_tools(tools)
            return llm.invoke(messages)

        try:
            response = call_once()
            # Clean up <think> tags from reasoning models (like DeepSeek-R1)
            if hasattr(response, 'content') and isinstance(response.content, str):
                # 1. Remove full <think>...</think> blocks
                content = re.sub(r'(?i)<think>.*?</think>', '', response.content, flags=re.DOTALL)
                # 2. Safety: remove anything left before a stray </think> (handles missing opening tag)
                content = re.sub(r'(?i).*?</think>', '', content, flags=re.DOTALL)
                response.content = content.strip()
            return response 
        except Exception as e:
            # Check for rate limit, payment required, or provider error
            error_str = str(e).lower()
            is_retryable = (
                "rate_limit" in error_str or "429" in error_str or "too many requests" in error_str or
                "402" in error_str or "payment_required" in error_str or "credits" in error_str
            )
            
            if is_retryable and self._switch_to_next_provider():
                logger.warning(f"Retrying assessment task with new provider: {self.provider}")
                return self._invoke_llm(agent_type, messages, config, tools)
            else:
                raise e

    def _get_llm(self, agent_type: str = "primary", temperature: float = None):
        """Returns a proxy to the LLM that handles invocation logic."""
        class LLMProxy:
            def __init__(self, parent, type_):
                self.parent = parent
                self.type = type_
                self._config = {}
                self._tools = []

            def with_config(self, cfg):
                self._config = cfg
                return self

            def bind_tools(self, tools):
                # We store tools and bind them at invocation time to ensure fallback works
                self._tools = tools
                return self

            def invoke(self, msgs):
                return self.parent._invoke_llm(self.type, msgs, config=self._config, tools=self._tools)
        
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
            
            system_prompt = """You are a Senior Technical Recruiter. Analyze this portfolio project.
            Output a "Technical Skills Profile" in markdown with:
            - **Tech Stack Identified**: List all technologies
            - **Project Complexity**: Simple / Intermediate / Advanced
            - **Architecture Quality**: Assessment
            - **Notable Strengths**: What stands out
            - **First Impressions**: Client delivery readiness"""

            user_prompt = f"PORTFOLIO STRUCTURE:\n{file_tree}\n\nREADME:\n{readme}\n\nCreate Technical Skills Profile."
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            
            response = self._get_llm("primary").invoke(messages)
            state.blueprint = response.content
            logger.info(f"✅ Blueprint generated in {time.time() - start_time:.2f}s")
            return state
        except Exception as e:
            logger.error(f"❌ Architect node failed: {e}")
            raise

    # =========================================================================
    # AGENT 2: DETECTIVE
    # =========================================================================
    def detective_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        logger.info(f"🕵️ Agent 2: Detective - Analyzing {state.project_id}")
        
        system_prompt = """You are a Portfolio Evaluation Reasoning Engine.
        DERIVE assessment questions from the Technical Skills Profile.
        
        Rules:
        - Return ONLY a JSON array of strings.
        - Questions must be verifiable in code.
        - Example: ["Does the project implement proper error handling?", "Is the database schema normalized?"]
        """
        
        user_prompt = f"TECHNICAL SKILLS PROFILE:\n{state.blueprint}\n\nGenerate verification questions as JSON array."
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = self._get_llm("reasoning").invoke(messages)
        
        try:
            json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
            state.questions = json.loads(json_match.group()) if json_match else [response.content]
        except:
            state.questions = [response.content]
            
        logger.info(f"✅ Generated {len(state.questions)} questions")
        return state

    # =========================================================================
    # AGENT 3: ANALYST (UPDATED TO BE AGENTIC)
    # =========================================================================
    def analyst_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Analyst Agent: Agentic RAG implementation.
        The Agent has a tool `search_codebase` and decides what to search for
        to answer the specific questions generated by the Detective.
        """
        start_time = time.time()
        logger.info(f"👨‍⚖️ Agent 3: Analyst - Agentic Investigation for {state.project_id}")

        # 1. Define the tool for the Agent
        @tool
        def search_codebase(query: str) -> str:
            """
            Search the project codebase...
            """
            # DEBUG LOG: See exactly what we are searching for
            cid = state.metadata.get('candidate_id')
            pid = state.project_id
            logger.info(f"    🔍 Qdrant Query: '{query}' | ProjID: {pid} | CandID: {cid}")

            results = qdrant_retrieve(
                query=query, 
                project_id=pid, 
                candidate_id=cid,
                top_k=5, # Increase top_k slightly
                score_threshold=0.35 # Explicitly lower it here too
            )
            # --- ADD THIS LOG ---
            if results:
                logger.info(f"    ✅ Tool found {len(results)} matches for '{query}'")
                # Optional: Log the first match path to be sure
                logger.debug(f"       First match: {results[0].get('file_path')}")
            else:
                logger.warning(f"    ❌ Tool found NO matches for '{query}'")

            if not results:
                return "No matching code found."
            
            # Format results for the LLM
            formatted = []
            for r in results:
                path = r.get('file_path', 'unknown')
                state.files_used.add(path) # Track usage
                formatted.append(f"--- File: {path} ---\n{r.get('text', '')[:1000]}")
            return "\n\n".join(formatted)

        # We use the 'supported' model (Llama 3.3 70B) as it's better at tool use logic
        # and less finicky about message order than Mistral.
        llm_with_tools = self._get_llm("supported").bind_tools([search_codebase])
        
        full_evidence_report = []

        # 3. Investigate each question (Agentic Loop)
        for i, question in enumerate(state.questions, 1):
            logger.info(f"  🔍 Investigating Q{i}: {question}")
            
            # Agent prompt for this specific question
            history = [
                SystemMessage(content="""You are a Senior Code Auditor.
Your goal is to find EVIDENCE in the codebase to answer the user's question.

Process:
1. Read the question.
2. Decide what code keywords or patterns to search for (using the `search_codebase` tool).
3. Review the search results.
4. If needed, search again (refine query).
5. Final Answer: Summarize the evidence found. If no evidence, state "Missing".

Output:
- Provide a concise paragraph summarizing the code evidence found.
"""),
                HumanMessage(content=f"Question to investigate: {question}")
            ]

            # Run the Agent Loop (Limit to 3 turns to prevent infinite loops)
            final_answer = ""
            for turn in range(3):
                # Call LLM
                ai_msg = llm_with_tools.invoke(history)
                history.append(ai_msg)

                # Check if it wants to use a tool
                if ai_msg.tool_calls:
                    for tool_call in ai_msg.tool_calls:
                        call_id = tool_call.get("id")
                        name = tool_call.get("name")
                        
                        if name == "search_codebase":
                            query_arg = tool_call["args"].get("query")
                            logger.info(f"    🤖 Searching for: '{query_arg}'")
                            # Execute Tool
                            try:
                                tool_output = search_codebase.invoke(tool_call)
                            except Exception as e:
                                tool_output = f"Error executing tool: {e}"
                            
                            # Add result to history
                            history.append(ToolMessage(content=tool_output, tool_call_id=call_id))
                        else:
                            # IMPORTANT: Mistral requires a response for EVERY tool call, even if the name is wrong
                            logger.warning(f"    ⚠️ Agent hallucinated tool name: '{name}'. Providing error response to satisfy provider logic.")
                            history.append(ToolMessage(
                                content=f"Error: Tool '{name}' not found. Available tools: search_codebase", 
                                tool_call_id=call_id
                            ))
                else:
                    # No tool call means the agent is done and giving the answer
                    final_answer = ai_msg.content
                    break
            
            # If loop finished without final answer (hit max turns), use the last content
            if not final_answer and history and isinstance(history[-1], AIMessage):
                final_answer = history[-1].content
            elif not final_answer:
                final_answer = "Analysis inconclusive (max turns reached)."

            full_evidence_report.append(f"## Question: {question}\n\nEvidence Found:\n{final_answer}")

        # 4. Save aggregated evidence to state
        state.evidence = "\n\n".join(full_evidence_report)
        
        duration = time.time() - start_time
        logger.info(f"✅ Agentic Analysis complete in {duration:.2f}s")
        return state

    # =========================================================================
    # AGENT 4: REPORTER
    # =========================================================================
    def reporter_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        start_time = time.time()
        logger.info(f"📋 Agent 4: Reporter - Generating report for {state.project_id}")

        try:
            system_prompt = """You are a Hiring Manager. Write a Candidate Assessment Report.
            Structure:
            # 📊 SKILL SUMMARY
            # 💪 CORE STRENGTHS
            # ⚠️ SKILL GAPS (if any)
            # 🎯 BEST FIT FOR (Project types)
            # 🚨 HIRING CONSIDERATIONS
            """
            user_prompt = f"TECHNICAL PROFILE:\n{state.blueprint}\n\nEVIDENCE:\n{state.evidence}\n\nWrite Client Report."
            
            messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
            response = self._get_llm("primary").invoke(messages)
            state.report = response.content
            logger.info(f"✅ Report generated in {time.time() - start_time:.2f}s")
            return state
        except Exception as e:
            logger.error(f"❌ Reporter node failed: {e}")
            raise

    # =========================================================================
    # AGENT 5: BIOGRAPHER
    # =========================================================================
    def biographer_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        logger.info("✍️ Agent 5: Biographer - Synthesizing narrative")
        
        project_reports = "\n\n".join([f"## Project {i+1}: {p.repo_url}\n{p.report}" for i, p in enumerate(state.projects)])
        
        system_prompt = """Synthesize multiple project reports into ONE Executive Summary.
        Identify patterns, engineering philosophy, and cross-project themes.
        """
        user_prompt = f"REPORTS:\n{project_reports}\n\nWrite Executive Narrative."
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = self._get_llm("primary").invoke(messages)
        state.biography = response.content
        logger.info("✅ Narrative created")
        return state

    # =========================================================================
    # AGENT 6: ENCODER
    # =========================================================================
    def encoder_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        logger.info("🔢 Agent 6: Encoder - Extracting structured data")
        
        context = f"BIO:\n{state.biography}\nREPORTS:\n{json.dumps([p.report for p in state.projects])}"
        
        # Constrain readiness_level to valid PostgreSQL enum values
        system_prompt = """Extract valid JSON only.
        Schema:
        {
          "vetted_score": <0-100>,
          "readiness_level": <MUST be one of: "ready", "guidance_needed", "not_ready", "early_stage">,
          "supervision_level": <MUST be one of: "independent", "standard", "active_mentorship", "learning_focused">,
          "portfolio_quality": <MUST be one of: "exceptional", "strong", "competent", "junior", "developing">,
          "estimated_hourly_rate": <number>,
          "tech_stack": [<strings>],
          "frameworks": [<strings>],
          "domains": [<strings>],
          "best_for_projects": [<strings>],
          "primary_strengths": [<strings>],
          "client_match_profile": <string>
        }
        
        IMPORTANT: Use only the specified enum values for levels and quality.
        - readiness_level: "ready", "guidance_needed", "not_ready", "early_stage"
        - supervision_level: "independent", "standard", "active_mentorship", "learning_focused"
        - portfolio_quality: "exceptional", "strong", "competent", "junior", "developing"
        """
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=context)]
        response = self._get_llm("reasoning").invoke(messages)
        
        try:
            # More robust JSON extraction
            content = response.content
            # Remove markdown blocks
            content = re.sub(r"```json\s*", "", content)
            content = re.sub(r"```\s*", "", content)
            # Find the first { and last }
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1:
                content = content[start:end+1]
            
            state.encoded_data = json.loads(content)
            
            # Normalize readiness_level to valid enum values
            raw_level = state.encoded_data.get("readiness_level", "").lower().strip()
            valid_levels = {"ready", "guidance_needed", "not_ready", "early_stage"}
            
            if raw_level not in valid_levels:
                level_mapping = {
                    "good": "ready", "excellent": "ready", "strong": "ready",
                    "moderate": "guidance_needed", "needs improvement": "guidance_needed", "needs guidance": "guidance_needed",
                    "poor": "not_ready", "weak": "not_ready",
                    "beginner": "early_stage", "junior": "early_stage", "learning": "early_stage",
                }
                normalized = level_mapping.get(raw_level, "guidance_needed")
                logger.warning(f"Normalized readiness_level '{raw_level}' -> '{normalized}'")
                state.encoded_data["readiness_level"] = normalized
            
            # Normalize portfolio_quality to valid enum values
            raw_quality = state.encoded_data.get("portfolio_quality", "").lower().strip()
            valid_qualities = {"exceptional", "strong", "competent", "junior", "developing"}
            if raw_quality not in valid_qualities:
                quality_mapping = {
                    "high": "strong", "very high": "exceptional", "mid": "competent", "low": "junior", "very low": "developing"
                }
                normalized_q = quality_mapping.get(raw_quality, "competent")
                state.encoded_data["portfolio_quality"] = normalized_q
            
            # Ensure numeric types
            if "vetted_score" in state.encoded_data:
                try:
                    state.encoded_data["vetted_score"] = int(state.encoded_data["vetted_score"])
                except:
                    pass
            
            if "estimated_hourly_rate" in state.encoded_data:
                try:
                    # Clean handle cases like "$50/hr"
                    rate_str = str(state.encoded_data["estimated_hourly_rate"])
                    rate_clean = re.sub(r"[^\d.]", "", rate_str)
                    if rate_clean:
                        state.encoded_data["estimated_hourly_rate"] = float(rate_clean)
                except:
                    pass

        except Exception as e:
            logger.error(f"JSON parse failed: {e}. Raw response: {response.content}")
            state.encoded_data = {"error": f"parse_failed: {str(e)}", "readiness_level": "guidance_needed"}
            
        logger.info("✅ Data extracted")
        return state

    # =========================================================================
    # AGENT 7: PERSISTENCE
    # =========================================================================
    def persistence_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        if not DATABASE_AVAILABLE:
            logger.warning("💾 Persistence skipped - DATABASE_AVAILABLE is False")
            state.metadata["persistence_status"] = "skipped"
            return state
            
        logger.info("💾 Agent 7: Persistence")
        
        supabase_success = False
        qdrant_success = False
        errors = []
        
        try:
            db = get_supabase_client()
            vector_db = get_qdrant_client()
            embedder = get_embedder(embedder_type="google")
            
            # === SUPABASE: Store structured candidate data ===
            repo_urls = [p.repo_url for p in state.projects if p.repo_url]
            data = {
                "candidate_id": state.candidate_id, 
                "repo_urls": repo_urls, 
                "project_count": len(state.projects),
                **state.encoded_data
            }
            try:
                db.create_candidate(data)
                logger.info(f"   ✓ Supabase: Saved candidate {state.candidate_id}")
                supabase_success = True
            except Exception as e:
                error_msg = f"Supabase failed: {e}"
                logger.error(f"   ✗ {error_msg}")
                errors.append(error_msg)

            # Helper for safe embedding extraction with fallback
            def get_embedding_safe(text_input):
                if not text_input or not str(text_input).strip():
                    return None
                
                # Setup potential embedders to try
                embedders_to_try = [embedder] # Primary (Google)
                
                # Add fallbacks if primary isn't already one of these
                try:
                    if self.provider == "openrouter":
                        # If we have an openrouter/openai key, it might be safer than ollama
                        embedders_to_try.append(get_embedder(embedder_type="openai"))
                except:
                    pass
                    
                try:
                    # Always keep ollama as a final local backup
                    embedders_to_try.append(get_embedder(embedder_type="ollama"))
                except:
                    pass

                last_error = None
                for current_embedder in embedders_to_try:
                    try:
                        res = current_embedder(text_input)
                        if hasattr(res, 'data') and res.data and len(res.data) > 0:
                            return res.data[0].embedding if hasattr(res.data[0], 'embedding') else res.data[0]
                        
                        if hasattr(res, 'data') and not res.data:
                            continue # Try next one
                    except Exception as ex:
                        last_error = ex
                        continue # Try next one
                
                if last_error:
                    logger.warning(f"All embedding attempts failed for text length {len(text_input)}. Last error: {last_error}")
                return None

            # === QDRANT: Store vector embeddings ===
            try:
                # 1. Store Biography embedding
                full_bio = f"{state.biography}\n{state.encoded_data.get('client_match_profile','')}"
                bio_vec = get_embedding_safe(full_bio)
                
                if bio_vec:
                    # Store in specialized collection
                    vector_db.store_biography(
                        candidate_id=state.candidate_id,
                        biography_text=full_bio,
                        embedding=bio_vec,
                        metadata={"score": state.encoded_data.get("vetted_score")}
                    )
                    
                    # Store in UNIFIED collection
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="biography",
                        text=full_bio,
                        embedding=bio_vec,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored biography (individual + unified) for {state.candidate_id}")
                
                # 2. Store Projects (Blueprint/Evidence/Report)
                for p in state.projects:
                    if p.blueprint:
                        bp_vec = get_embedding_safe(p.blueprint)
                        if bp_vec:
                            # 1. Specialized collection
                            vector_db.store_blueprint(state.candidate_id, p.project_id, p.blueprint, bp_vec)
                            
                            # 2. UNIFIED collection (NEW)
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="blueprint",
                                project_id=p.project_id,
                                text=p.blueprint,
                                embedding=bp_vec,
                                tech_stack=state.encoded_data.get("tech_stack"), # Inherit tech stack context
                                vetted_score=state.encoded_data.get("vetted_score")
                            )
                            logger.info(f"   ✓ Qdrant: Stored blueprint (individual + unified) for project {p.project_id}")
                    
                    if p.evidence:
                        ev_vec = get_embedding_safe(p.evidence)
                        if ev_vec:
                            # 1. Specialized collection
                            vector_db.store_evidence(state.candidate_id, p.project_id, p.evidence, ev_vec)
                            
                            # 2. UNIFIED collection (NEW)
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="evidence",
                                project_id=p.project_id,
                                text=p.evidence,
                                embedding=ev_vec,
                                vetted_score=state.encoded_data.get("vetted_score")
                            )
                            logger.info(f"   ✓ Qdrant: Stored evidence (individual + unified) for project {p.project_id}")
                    
                    # 3. Store Report embedding (NEW)
                    if p.report:
                        rpt_vec = get_embedding_safe(p.report)
                        if rpt_vec:
                            # Store in specialized collection
                            vector_db.store_report(
                                candidate_id=state.candidate_id,
                                project_id=p.project_id,
                                report_text=p.report,
                                embedding=rpt_vec,
                                vetted_score=state.encoded_data.get("vetted_score"),
                                readiness_level=state.encoded_data.get("readiness_level")
                            )
                            
                            # Store in UNIFIED collection
                            vector_db.store_unified_profile(
                                candidate_id=state.candidate_id,
                                content_type="report",
                                project_id=p.project_id,
                                text=p.report,
                                embedding=rpt_vec,
                                vetted_score=state.encoded_data.get("vetted_score"),
                                readiness_level=state.encoded_data.get("readiness_level")
                            )
                            logger.info(f"   ✓ Qdrant: Stored report (individual + unified) for project {p.project_id}")
                
                # 4. Store Skills embedding (NEW)
                skills_text = "\n".join([
                    f"Tech Stack: {', '.join(state.encoded_data.get('tech_stack', []))}",
                    f"Domains: {', '.join(state.encoded_data.get('domains', []))}",
                    f"Strengths: {', '.join(state.encoded_data.get('primary_strengths', []))}",
                    f"Client Profile: {state.encoded_data.get('client_match_profile', '')}"
                ])
                skills_vec = get_embedding_safe(skills_text)
                
                if skills_vec:
                    # Extract freelance opportunities as list of project types
                    freelance_opps = state.encoded_data.get("freelance_opportunities", [])
                    opp_types = [o.get("project_type", "") for o in freelance_opps if isinstance(o, dict)]
                    
                    # Store in specialized collection
                    vector_db.store_skills(
                        candidate_id=state.candidate_id,
                        skills_text=skills_text,
                        embedding=skills_vec,
                        tech_stack=state.encoded_data.get("tech_stack"),
                        domains=state.encoded_data.get("domains"),
                        freelance_opportunities=opp_types,
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    
                    # Store in UNIFIED collection
                    vector_db.store_unified_profile(
                        candidate_id=state.candidate_id,
                        content_type="skills",
                        text=skills_text,
                        embedding=skills_vec,
                        tech_stack=state.encoded_data.get("tech_stack"),
                        domains=state.encoded_data.get("domains"),
                        vetted_score=state.encoded_data.get("vetted_score")
                    )
                    logger.info(f"   ✓ Qdrant: Stored skills (individual + unified) for {state.candidate_id}")
                
                qdrant_success = True
                
            except Exception as e:
                error_msg = f"Qdrant failed: {e}"
                logger.error(f"   ✗ {error_msg}")
                errors.append(error_msg)

            # === Set persistence status based on results ===
            if supabase_success and qdrant_success:
                state.metadata["persistence_status"] = "success"
                logger.info("✅ Persistence complete - all data saved")
            elif supabase_success or qdrant_success:
                state.metadata["persistence_status"] = "partial"
                state.metadata["persistence_errors"] = errors
                logger.warning(f"⚠️ Persistence partial - some operations failed: {errors}")
            else:
                state.metadata["persistence_status"] = "error"
                state.metadata["persistence_errors"] = errors
                logger.error(f"❌ Persistence failed completely: {errors}")
                
        except Exception as e:
            logger.error(f"❌ Persistence initialization failed: {e}")
            state.metadata["persistence_status"] = "error"
            state.metadata["persistence_errors"] = [str(e)]
            
        return state

# ============================================================================
# WORKFLOW CREATION
# ============================================================================

def create_assessment_workflow():
    agents = LangGraphAgents()
    workflow = StateGraph(CandidateAssessmentState)

    workflow.add_node("architect", agents.architect_node)
    workflow.add_node("detective", agents.detective_node)
    workflow.add_node("analyst", agents.analyst_node)
    workflow.add_node("reporter", agents.reporter_node)
    workflow.add_node("biographer", agents.biographer_node)
    workflow.add_node("encoder", agents.encoder_node)
    workflow.add_node("persistence", agents.persistence_node)

    workflow.add_edge("architect", "detective")
    workflow.add_edge("detective", "analyst")
    workflow.add_edge("analyst", "reporter")
    workflow.add_edge("reporter", "biographer")
    workflow.add_edge("biographer", "encoder")
    workflow.add_edge("encoder", "persistence")
    workflow.add_edge("persistence", END)

    workflow.set_entry_point("architect")
    return workflow.compile()

def get_assessment_workflow():
    return create_assessment_workflow()

if __name__ == "__main__":
    print("✅ System Ready. Use cli.py to run.")