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
from datetime import datetime
from typing import Any, Dict, List, Optional

# Third-party imports
import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, SecretStr
import sys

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

# Load environment variables from the project root
from pathlib import Path
dotenv_path = Path(__file__).parent.parent / ".env"
if dotenv_path.exists():
    load_dotenv(dotenv_path=dotenv_path, override=True)
    logger.info(f"✅ Loaded environment from {dotenv_path}")
else:
    load_dotenv(override=True)  # Fallback to default search
    logger.warning(f"⚠️ .env not found at {dotenv_path}, falling back to default search")

# ============================================================================
# EMBEDDER IMPORT
# ============================================================================
# Fallback embedder if API is unavailable
# try:
#     from api.tools.embedder import get_embedder
# except ImportError:
#     def get_embedder(embedder_type: str = "google"):
#         """Fallback embedder returning zero vectors when API unavailable."""
#         logger.warning(
#             "Using fallback embedder - embeddings may not work correctly")
#         return lambda x: [0.1] * 1536

try:
    from api.tools.embedder import get_embedder
except ImportError as e:
    logger.critical(
        f"CRITICAL: Could not import embedder. The application cannot function without it. Error: {e}")
    # Force the application to stop
    sys.exit(1)

# Database imports
try:
    from database import get_supabase_client, get_qdrant_client
    DATABASE_AVAILABLE = True
    logger.info("✅ Database clients available (Supabase + Qdrant)")
except ImportError as e:
    logger.warning(
        f"Database clients not available: {e}. Data will not be persisted.")
    DATABASE_AVAILABLE = False


# ============================================================================
# HELPER FUNCTIONS - Same as agent_workflow.py
# ============================================================================

def qdrant_retrieve(
    query: str,
    candidate_id: Optional[str] = None,
    project_id: Optional[str] = None,
    top_k: int = 5,
    score_threshold: float = 0.5,
    file_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieve relevant documents from Qdrant using semantic similarity.

    Uses Qant's built-in cosine similarity search for efficient retrieval.

    Args:
        query: Query string to search for
        candidate_id: Filter by candidate ID
        project_id: Filter by project ID
        top_k: Number of top results to return
        score_threshold: Minimum similarity score (0.0 to 1.0)
        file_type: Filter by file type (py, js, etc.)

    Returns:
        List of matching documents with scores from Qdrant
    """
    try:
        if not DATABASE_AVAILABLE:
            logger.warning(
                "Qdrant not available, falling back to empty results")
            return []

        # Get embedder and create query embedding
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(
                query_vec.data[0], 'embedding') else query_vec.data

        # Get Qdrant client and search
        qdrant = get_qdrant_client()
        results = qdrant.search_repo_documents(
            query_embedding=query_vec,
            limit=top_k,
            score_threshold=score_threshold,
            candidate_id=candidate_id,
            project_id=project_id,
            file_type=file_type
        )

        logger.debug(
            f"Qdrant retrieved {len(results)} documents for query: {query[:50]}...")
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
    """Retrieve relevant documents using semantic similarity.

    Primary method: Uses Qdrant's built-in cosine similarity search
    Fallback: Local in-memory similarity computation

    Args:
        documents: List of documents (used as fallback if Qdrant unavailable)
        query: Query string to match against documents
        top_k: Number of top results to return
        candidate_id: Filter by candidate in Qdrant
        project_id: Filter by project in Qdrant
        use_qdrant: Whether to use Qdrant (default True)

    Returns:
        List of most relevant documents (up to top_k)
    """
    # If no documents provided, return empty list
    if not documents:
        return []

    # Try Qdrant first (preferred - uses built-in cosine similarity)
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
                # Convert Qdrant results to Document-like objects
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
                logger.debug(
                    f"Qdrant semantic search returned {len(docs)} results")
                return docs

        except Exception as e:
            logger.warning(
                f"Qdrant retrieval failed, falling back to local: {e}")

    # Fallback: Local in-memory similarity search
    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(
                query_vec.data[0], 'embedding') else query_vec.data

        scored = []
        for doc in documents:
            if hasattr(doc, 'vector') and doc.vector:
                # Local cosine similarity computation
                q, d = np.array(query_vec).flatten(
                ), np.array(doc.vector).flatten()
                norm = np.linalg.norm(q) * np.linalg.norm(d)
                similarity = np.dot(q, d) / norm if norm != 0 else 0.0
                scored.append((doc, similarity))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]
    except Exception as e:
        logger.error(f"Local retrieval error: {e}")
        return []


def search_similar_code(
    query: str,
    top_k: int = 10,
    score_threshold: float = 0.6,
    file_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Search for similar code across ALL candidates in Qdrant.

    Useful for finding candidates who have worked on similar problems.

    Args:
        query: Natural language query or code snippet
        top_k: Number of results
        score_threshold: Minimum similarity score
        file_type: Optional file type filter (py, js, etc.)

    Returns:
        List of matching code snippets with candidate info
    """
    if not DATABASE_AVAILABLE:
        logger.warning("Qdrant not available for cross-candidate search")
        return []

    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(
                query_vec.data[0], 'embedding') else query_vec.data

        qdrant = get_qdrant_client()
        return qdrant.search_repo_documents(
            query_embedding=query_vec,
            limit=top_k,
            score_threshold=score_threshold,
            file_type=file_type
            # No candidate_id filter = search ALL candidates
        )
    except Exception as e:
        logger.error(f"Cross-candidate code search failed: {e}")
        return []


def find_candidates_by_skills(
    skill_query: str,
    top_k: int = 10,
    min_score: float = 0.7,
    tech_stack: Optional[List[str]] = None,
    domains: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """Find candidates matching skill requirements using Qdrant.

    Args:
        skill_query: Natural language description of required skills
        top_k: Number of candidates to return
        min_score: Minimum similarity score
        tech_stack: Optional filter by technologies
        domains: Optional filter by domains

    Returns:
        List of matching candidates with scores
    """
    if not DATABASE_AVAILABLE:
        logger.warning("Qdrant not available for skill matching")
        return []

    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(skill_query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(
                query_vec.data[0], 'embedding') else query_vec.data

        qdrant = get_qdrant_client()
        return qdrant.search_candidates_by_skills(
            query_embedding=query_vec,
            limit=top_k,
            score_threshold=min_score,
            tech_stack_filter=tech_stack,
            domains_filter=domains
        )
    except Exception as e:
        logger.error(f"Candidate skill search failed: {e}")
        return []


def log_agent_execution(agent_name: str, project_id: str, status: str, details: str = "") -> str:
    """Log structured agent execution information.

    Args:
        agent_name: Name of the agent executing
        project_id: Project being analyzed
        status: Execution status (starting/completed/error)
        details: Additional details about execution

    Returns:
        Formatted log entry string
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{timestamp}] Agent={agent_name} | Project={project_id} | Status={status}"
    if details:
        log_entry += f" | Details={details}"
    logger.info(log_entry)
    return log_entry


# ============================================================================
# STATE SCHEMA - Defines the data flow through the graph
# ============================================================================

class ProjectAnalysisState(BaseModel):
    """State schema for per-project analysis.

    Attributes:
        project_id: Unique project identifier
        repo_url: Repository URL for code analysis
        docs: List of retrieved documents for semantic search
        blueprint: Technical architecture blueprint
        questions: Assessment questions for detective node
        evidence: Gathered evidence from code analysis
        report: Client-facing project report
        files_used: Set of files analyzed
        metadata: Additional metadata tracking
    """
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
    """State schema for complete candidate assessment.

    Attributes:
        candidate_id: Unique candidate identifier
        repo_urls: List of repository URLs to analyze
        projects: List of ProjectAnalysisState for each project
        biography: Professional biography synthesis
        encoded_data: Structured JSON representation
        final_report: Comprehensive assessment report
        current_phase: Current workflow phase
        error: Error message if any
        metadata: Additional metadata for tracking
    """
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
# LANGGRAPH AGENT NODES - Each node represents an agent
# ============================================================================

class LangGraphAgents:
    """LangGraph-based multi-agent orchestration system using LangChain LLMs.

    Uses OpenRouter API for flexible LLM selection with fallback support.
    Implements 6-agent pipeline: Architect → Detective → Analyst → Reporter → Biographer → Encoder
    """

    def __init__(self) -> None:
        """Initialize LangGraph agents with configured LLM models.

        Detection priority for LLM providers: OpenRouter -> Groq -> Ollama (local)
        """

        # Read env keys (may be None)
        self.openrouter_key = os.getenv("OPENROUTER_API_KEY")
        self.groq_key = os.getenv("GROQ_API_KEY")
        # Local Ollama URL can be overridden via env
        self.ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")

        # Decide provider priority: OpenRouter -> Groq -> Ollama
        if self.openrouter_key:
            self.provider = "openrouter"
        elif self.groq_key:
            self.provider = "groq"
        else:
            self.provider = "ollama"

        logger.info(f"LLM provider selection: {self.provider}")

        # Model configuration - choose models per provider
        # Defaults for OpenRouter (kept as before)
        if self.provider == "openrouter":
            self.model = "openai/gpt-oss-120b"
            self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
            self.supported_model = "meta-llama/llama-3.3-70b-instruct:free"
            self.fallback_model = "mistralai/devstral-2512:free"
        elif self.provider == "groq":
            # For Groq prefer openai/gpt-oss-120b and llama-3.3-70b-versatile
            self.model = "openai/gpt-oss-120b"
            self.reasoning_model = "llama-3.3-70b-versatile"
            self.supported_model = "llama-3.3-70b-versatile"
            self.fallback_model = "mistralai/devstral-2512:free"
        else:
            # Ollama (local) defaults
            # Use local Llama 3.1 as primary and DeepSeek R1 for reasoning
            self.model = "llama3.1"
            self.reasoning_model = "deepseek-r1"
            self.supported_model = "llama3.1"
            self.fallback_model = "deepseek-r1"

        # Initialize LLMs with provider-specific config
        # Initialize client set and provider index for runtime switching
        self.provider_order = ["openrouter", "groq", "ollama"]
        self.provider_index = self.provider_order.index(self.provider) if self.provider in self.provider_order else 0
        self._init_llm_clients()

    def _init_llm_clients(self):
        """Initialize ChatOpenAI clients for the current `self.provider`."""
        # Ensure model names match the active provider when switching at runtime
        if self.provider == "openrouter":
            self.model = "openai/gpt-oss-120b"
            self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
            self.supported_model = "meta-llama/llama-3.3-70b-instruct:free"
            self.fallback_model = "mistralai/devstral-2512:free"
        elif self.provider == "groq":
            self.model = "openai/gpt-oss-120b"
            self.reasoning_model = "llama-3.3-70b-versatile"
            self.supported_model = "llama-3.3-70b-versatile"
            self.fallback_model = "mistralai/devstral-2512:free"
        else:
            self.model = "llama3.1"
            self.reasoning_model = "deepseek-r1"
            self.supported_model = "llama3.1"
            self.fallback_model = "deepseek-r1"
        if self.provider == "openrouter":
            base_url = "https://openrouter.ai/api/v1"
            api_key = self.openrouter_key
        elif self.provider == "groq":
            base_url = "https://api.groq.com/openai/v1"
            api_key = self.groq_key
        else:  # ollama (local)
            base_url = self.ollama_url
            api_key = "ollama"

        # Create ChatOpenAI clients for each agent type using the selected provider
        self.llm_primary = ChatOpenAI(
            model=self.model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.1,
        )

        self.llm_reasoning = ChatOpenAI(
            model=self.reasoning_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.2,
        )

        self.llm_supported = ChatOpenAI(
            model=self.supported_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.1,
        )

        self.llm_fallback = ChatOpenAI(
            model=self.fallback_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.1,
        )

    def _switch_to_next_provider(self) -> bool:
        """Switch to the next provider in priority order. Returns True if switched."""
        current = self.provider_index
        for i in range(current + 1, len(self.provider_order)):
            candidate = self.provider_order[i]
            # Only switch to providers that are applicable (keys present or ollama)
            if candidate == "openrouter" and not self.openrouter_key:
                continue
            if candidate == "groq" and not self.groq_key:
                continue
            # Switch
            self.provider = candidate
            self.provider_index = i
            logger.warning(f"Switching LLM provider to: {self.provider}")
            self._init_llm_clients()
            return True
        logger.warning("No alternate LLM provider available to switch to.")
        return False

    def _invoke_llm(self, agent_type: str, messages, config: dict = None):
        """Invoke the selected llm for `agent_type` with automatic fallback on common API errors.

        Returns the model response object or raises the last exception.
        """
        # Helper to actually call the underlying ChatOpenAI instance
        def call_once():
            # pick attribute name
            attr = {
                "primary": "llm_primary",
                "reasoning": "llm_reasoning",
                "supported": "llm_supported",
                "fallback": "llm_fallback",
            }.get(agent_type, "llm_primary")

            llm = getattr(self, attr)
            if config and hasattr(llm, "with_config"):
                llm_call = llm.with_config(config)
            else:
                llm_call = llm
            return llm_call.invoke(messages)

        try:
            return call_once()
        except Exception as e:
            msg = str(e).lower()
            # Detect quota/credit/max_tokens/rate-limit style errors and try fallback
            if any(k in msg for k in ("402", "credits", "max_tokens", "insufficient", "rate limit", "429")):
                logger.warning(f"LLM provider {self.provider} failed with '{e}'. Attempting fallback.")
                switched = self._switch_to_next_provider()
                if switched:
                    try:
                        return call_once()
                    except Exception as e2:
                        logger.error(f"Fallback provider {self.provider} also failed: {e2}")
                        raise
            # Not a fallback-able error or no provider available
            raise

    class LLMProxy:
        """A small proxy that exposes `.invoke()` and `.with_config()` to match ChatOpenAI API.

        It delegates actual calls to the parent LangGraphAgents._invoke_llm so fallback logic is centralized.
        """

        def __init__(self, parent, agent_type: str):
            self.parent = parent
            self.agent_type = agent_type
            self._config = None

        def with_config(self, cfg: dict):
            proxy = LangGraphAgents.LLMProxy(self.parent, self.agent_type)
            proxy._config = cfg
            return proxy

        def invoke(self, messages):
            return self.parent._invoke_llm(self.agent_type, messages, config=self._config)


    def _get_llm(self, agent_type: str = "primary", temperature: float = None) -> ChatOpenAI:
        """Get appropriate LLM for agent type with temperature override.

        Args:
            agent_type: Type of agent ("primary", "reasoning", "supported", "fallback")
            temperature: Optional temperature override

        Returns:
            Configured ChatOpenAI LLM instance
        """
        # Return a proxy that will call through to _invoke_llm to enable fallback behavior
        proxy = LangGraphAgents.LLMProxy(self, agent_type if agent_type in ("reasoning", "supported", "fallback") else "primary")
        # If caller expects to override temperature via with_config, honor it by returning a proxy with config
        if temperature is not None:
            return proxy.with_config({"temperature": temperature})
        return proxy

    # =========================================================================
    # AGENT 1: ARCHITECT (Phase 2.2)
    # =========================================================================
    def architect_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """Architect Agent: Analyzes repository structure and creates technical blueprint.

        Phase: Analysis & Understanding
        Responsible for: Repository structure analysis, technology assessment

        Args:
            state: Current project analysis state

        Returns:
            Updated state with blueprint field populated

        Raises:
            Exception: Captured and logged, with graceful degradation
        """
        start_time = time.time()
        logger.info(f"🏗️ Agent 1: Architect - Processing {state.repo_url}")

        try:
            # Prepare context from documents
            file_tree = "\n".join([d.meta_data.get('file_path', '')
                                  for d in state.docs])
            config_files = [d for d in state.docs if d.meta_data.get('type') in [
                'json', 'yaml', 'yml']]
            config_text = "\n".join(
                [f"--- {d.meta_data.get('file_path')} ---\n{d.text[:500]}" for d in config_files])
            readme = next((d.text for d in state.docs if 'README' in d.meta_data.get(
                'file_path', '')), "No README found")

            system_prompt = """You are a Senior Technical Recruiter and Portfolio Analyst for a freelance talent platform.

Your goal: Analyze this candidate's portfolio project to assess their technical skills and readiness for freelance work.

Evaluate the project as a complete portfolio artifact, not as a code review.

Focus on:
- What technologies and frameworks they've used (frontend, backend, database, etc.)
- Project complexity and scope
- Architecture decisions they made
- Quality of their implementation
- Real-world applicability of the project

Output a "Technical Skills Profile" in markdown with:
- **Tech Stack Identified**: List all technologies found
- **Project Complexity**: Simple / Intermediate / Advanced
- **Domain Expertise**: What problem domain does this show (e.g., e-commerce, data processing, etc.)
- **Architecture Quality**: Assessment of how well the project is structured
- **Notable Strengths**: What stands out positively
- **First Impressions**: Is this someone who can deliver client work?

Be objective and constructive. This will help clients decide if this candidate fits their needs."""

            user_prompt = f"""PORTFOLIO PROJECT STRUCTURE:
{file_tree}

CONFIGURATION FILES:
{config_text}

PROJECT README:
{readme}

Analyze this candidate's portfolio project and create their Technical Skills Profile."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            llm = self._get_llm(agent_type="primary")
            response = llm.invoke(messages)
            state.blueprint = response.content

            duration = time.time() - start_time
            logger.info(
                f"✅ Blueprint generated in {duration:.2f}s ({len(response.content)} chars)")

            return state

        except Exception as e:
            logger.error(f"❌ Architect node failed: {str(e)}", exc_info=True)
            state.metadata['architect_error'] = str(e)
            raise

    # =========================================================================
    # AGENT 2: DETECTIVE (Phase 2.3)
    # =========================================================================
    def detective_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Skill Detective: Generates targeted questions to assess the graduate's capabilities
        """
        logger.info(f"🕵️ Agent 2: Detective - Analyzing {state.project_id}")

        system_prompt = """You are a Portfolio Evaluation Reasoning Engine.

Your task is to DERIVE assessment questions by logically analyzing the given Technical Skills Profile.

Rules:
- Think step by step internally before producing output.
- Each question must map to observable signals in the portfolio project.
- Avoid generic, opinion-based, or purely theoretical questions.
- Prefer questions that assess real-world project readiness.
- YOU DECIDE how many questions are needed based on the project complexity and architecture - could be 5, 10, 15, or more depending on what you see.

Question categories (strict):
1. Portfolio & Project Quality
2. Technical Depth & Understanding
3. Professional Engineering Practices
4. Problem Solving, Scalability & Decision-Making

Output rules:
- Return ONLY a JSON array of strings.
- No markdown.
- No explanations.
- No numbering.
- Generate AS MANY questions as needed to thoroughly assess the candidate based on what you see in the architecture.
"""

        user_prompt = f"""TECHNICAL SKILLS PROFILE:
{state.blueprint}

Generate questions to assess this candidate's skill level.
Decide how many questions are appropriate based on the project complexity you see.
Return ONLY a JSON array of strings."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        llm = self._get_llm(agent_type="reasoning")
        response = llm.invoke(messages)

        try:
            # Extract JSON from response
            import re
            json_match = re.search(r'\[.*\]', response.content, re.DOTALL)
            if json_match:
                state.questions = json.loads(json_match.group())
            else:
                state.questions = [response.content]
        except:
            state.questions = [response.content]

        logger.info(f"✅ Generated {len(state.questions)} questions")

        return state

    # =========================================================================
    # AGENT 3: ANALYST (Phase 2.4)
    # =========================================================================
    def analyst_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Analyst Agent: Finds evidence in code for assessment questions using semantic retrieval.

        Uses Qdrant's built-in cosine similarity search for efficient document retrieval.
        Falls back to local in-memory search if Qdrant unavailable.
        """
        start_time = time.time()
        logger.info(
            f"👨‍⚖️ Agent 3: Analyst - Evidence gathering for {state.project_id}")

        try:
            # Extract candidate_id and project_id from state for Qdrant filtering
            candidate_id = state.metadata.get('candidate_id')
            project_id = state.project_id

            # Search through documents for relevant evidence using Qdrant semantic similarity
            context_parts = []
            seen_files = set()
            evidence_count = 0

            for i, question in enumerate(state.questions, 1):
                logger.debug(
                    f"Analyzing question {i}/{len(state.questions)}: {question[:50]}...")

                # Use Qdrant-powered semantic retrieval (cosine similarity done by Qdrant)
                results = semantic_retrieve(
                    documents=state.docs,  # Fallback if Qdrant unavailable
                    query=question,
                    top_k=2,
                    candidate_id=candidate_id,
                    project_id=project_id,
                    use_qdrant=True  # Prefer Qdrant for cosine similarity
                )

                if not results:
                    logger.debug(f"No semantic evidence found for Q{i}")
                    continue

                for doc in results:
                    path = doc.meta_data.get('file_path', '')
                    score = doc.meta_data.get('score', 'N/A')
                    if path not in seen_files:
                        seen_files.add(path)
                        state.files_used.add(path)
                        # Limit text to avoid token overflow
                        context_parts.append(
                            f"<file path='{path}' relevance='{score}'>\n{doc.text[:2500]}\n</file>")
                        evidence_count += 1
                    else:
                        state.files_used.add(path)

            full_context = "\n".join(context_parts)

            system_prompt = """You are a Portfolio Evidence Reasoning Model.

Your role is to evaluate the OVERALL PROJECT QUALITY and readiness for client delivery.

Process:
1. For each question, identify concrete portfolio signals.
2. Classify as Strength, Concern, or Missing (missing - only if it is important).
3. Base conclusions on observable evidence only.
4. Translate findings into client-facing readiness impact.

For EACH question, provide:

## Question
<question text>

Status: ✅ STRENGTH | ⚠️ CONCERN | ❌ MISSING(Missing - Only if it is important)

Portfolio Evidence:
- File/Area: <path or component>
- Observation: <what the project demonstrates>

Project Interpretation:
- What this says about project maturity and execution quality

Freelance Impact:
- What this means for delivering real client projects

Be specific, no speculation, only evidence-based."""

            user_prompt = f"""ASSESSMENT QUESTIONS:
{json.dumps(state.questions, indent=2)}

EVIDENCE FROM PORTFOLIO:
{full_context}

Analyze and answer each question with evidence. Focus on project quality and delivery readiness."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            llm = self._get_llm(agent_type="reasoning")
            response = llm.invoke(messages)
            state.evidence = response.content

            duration = time.time() - start_time
            logger.info(
                f"✅ Evidence collected from {len(state.files_used)} files in {duration:.2f}s")

            return state

        except Exception as e:
            logger.error(f"❌ Analyst node failed: {str(e)}", exc_info=True)
            state.metadata['analyst_error'] = str(e)
            raise

    # =========================================================================
    # AGENT 4: REPORTER (Phase 2.5)
    # =========================================================================
    def reporter_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
        """
        Skill Reporter: Creates the final client-facing assessment report
        ✨ Enhanced with timing and better error handling
        """
        start_time = time.time()
        logger.info(
            f"📋 Agent 4: Reporter - Generating report for {state.project_id}")

        try:
            system_prompt = """You are a Hiring Manager writing a Candidate Assessment Report for clients.

Do NOT use the phrase "code quality".
Frame all evaluations in terms of project quality, portfolio maturity, and delivery readiness.

Structure your report for CLIENT DECISION-MAKING:

# 📊 SKILL SUMMARY
- Overall Skill Level: Beginner / Intermediate / Advanced
- Freelance Readiness: Ready / Needs Guidance / Not Ready
- 2-3 sentence summary of their capabilities

# 💪 CORE STRENGTHS
What they're GOOD at (with evidence):
- Technical skills they've demonstrated
- Technologies they know well
- Project types they can handle

ONLY include the following sections IF NEEDED ELSE OMIT THEM: (SKILL GAPS & LEARNING AREAS)
# ⚠️ SKILL GAPS & LEARNING AREAS (Optional, only if applicable)
What they need to IMPROVE (be constructive):
- Missing skills or knowledge
- Areas where they need more practice
- Recommended courses or learning paths

# 🎯 BEST FIT FOR
What kind of CLIENT PROJECTS match their skills:
- Project types they're ready for
- Industries/domains they understand
- Team roles they can fill

# 💼 FREELANCE PROJECT OPPORTUNITIES
Based on the candidate's demonstrated skills and portfolio, dynamically identify:
- What specific types of freelancing projects or work can this candidate realistically take on?
- Analyze their tech stack, domain expertise, and project complexity to determine suitable freelance opportunities
- Consider the full spectrum: bug fixes, feature development, full applications, consulting, code reviews, etc.
- Be specific about the scope and complexity level they can handle
- Indicate whether they can work independently or need client guidance for each project type
- DO NOT use generic examples - derive project types directly from their actual skills and portfolio evidence

# �🚨 HIRING CONSIDERATIONS
What clients should KNOW before hiring:
- Will they need supervision? How much?
- Can they work independently?
- Timeline expectations (fast vs needs time)
- Any red flags or concerns?

Be honest, specific, and helpful."""

            user_prompt = f"""TECHNICAL SKILLS PROFILE:
{state.blueprint}

SKILL EVIDENCE REPORT:
{state.evidence}

Write the final client-facing Candidate Assessment Report. Remember: Clients need to decide if this candidate can deliver their project."""

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            llm = self._get_llm(agent_type="primary")
            response = llm.invoke(messages)
            state.report = response.content

            duration = time.time() - start_time
            logger.info(
                f"✅ Project report generated in {duration:.2f}s ({len(response.content)} chars)")

            return state

        except Exception as e:
            logger.error(f"❌ Reporter node failed: {str(e)}", exc_info=True)
            state.metadata['reporter_error'] = str(e)
            raise

    # =========================================================================
    # AGENT 5: BIOGRAPHER (Phase 3.1)
    # =========================================================================
    def biographer_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        """
        The Biographer (The Ghostwriter): Synthesizes all project reports into a compelling unified narrative 
        that reveals the candidate's engineering identity and value as a professional.

        This agent takes polished per-project reports from the Reporter and weaves them into a cohesive 
        professional profile that showcases consistent patterns, growth, and unique strengths across projects.
        """
        logger.info(
            "✍️ Agent 5: Biographer - Synthesizing professional narrative")

        # Compile all project reports
        project_reports = "\n\n---\n\n".join([
            f"## Project {i+1}: {project.repo_url}\n\n{project.report}"
            for i, project in enumerate(state.projects)
        ])

        system_prompt = """You are a Senior Executive Recruiter synthesizing multiple project assessments into ONE compelling professional narrative.

Your mission: Read the individual project reports and weave them into a COHESIVE STORY about who this engineer is.

This is the EXECUTIVE SUMMARY that hiring managers will use to decide if they want this person on their team.

Key principles:
1. FIND THE PATTERNS: What themes emerge across all projects?
2. REVEAL THE IDENTITY: Beyond individual projects, who IS this engineer?
3. SHOWCASE GROWTH: How have they evolved across projects?
4. HIGHLIGHT UNIQUENESS: What makes them distinctive?
5. PAINT A PICTURE: Make clients see this person thriving on their team

Your analysis should answer:
- What consistent strengths appear across all projects?
- How do their projects complement and reinforce each other?
- What's their engineering philosophy (revealed through their work patterns)?
- What's their ideal project type and team structure?
- Why should a client hire THIS person over others?

OUTPUT STRUCTURE (Required):

## Executive Summary (3-4 sentences)
The hook that captures their essence. This is what hiring managers will remember.
Example: "Jane is a full-stack engineer who combines strong frontend sensibilities with solid backend architecture skills. Across her projects, she consistently prioritizes clean code, scalability, and user experience—she's not just shipping features, she's building products."

## Engineering Philosophy & Approach
What do their projects reveal about HOW they think?
- Common patterns in their technical decisions
- Their approach to code quality and architecture
- How they balance pragmatism with best practices
- What their work reveals about their values

## Cross-Project Themes
Patterns and strengths that emerge when looking at ALL projects together:
- Technical strengths demonstrated repeatedly
- Problem-solving approach (e.g., systematic, creative, pragmatic)
- Technology choices and why they matter
- Maturity and growth trajectory

## Ideal Engagement Profile
Concrete guidance for hiring managers:
- **Best suited for**: [Type of projects/problems they excel at]
- **Ideal role**: [Specific position: Lead, IC contributor, specialist, etc.]
- **Team environment**: [What brings out their best work]
- **Project types**: [What matches their strengths]

## Freelance Project Opportunities
Based on their demonstrated skills and portfolio patterns, dynamically identify:
- What specific types of freelancing projects or work can this candidate realistically deliver?
- Analyze their consistent tech stack usage, domain expertise, and architectural decisions to determine suitable opportunities
- Consider all possibilities: development work, consulting, code reviews, technical writing, mentoring, etc.
- For each identified opportunity, specify the complexity level they can handle
- Indicate independence level: can they deliver end-to-end or need client collaboration?
- DO NOT use generic placeholders - derive everything from their actual cross-project evidence

## Comprehensive Skill Assessment
Realistic view of their capabilities across major areas:
- Strengths (what they clearly excel at)
- Growth areas (what they're developing)
- Foundation skills (what they know but don't specialize in)

## Final Recommendation
Your professional judgment:
- **Readiness Level**: [Senior / Mid-level / Junior / Specialist]
- **Independence Level**: [Can lead / Can own features independently / Works best with guidance / Requires mentorship]
- **Supervision Needs**: [Minimal / Standard / Active / Intensive]
- **Best Client Match**: [Describe ideal hiring manager/team/company]
- **Honest Assessment**: Strengths, limitations, and what to watch for

---

CRITICAL INSTRUCTIONS:
- You're reading PRE-SYNTHESIZED reports, not raw data. Each project is already analyzed and narrativized.
- Your job is to SYNTHESIZE, not re-analyze. Find what connects them.
- Write with confidence—these are polished assessments.
- Be specific: reference their actual projects and decisions.
- Sound human and genuine. Hiring managers trust candid insights over corporate speak.
- Make the hiring decision EASY: clearly state if this person is right for the role.
"""

        user_prompt = f"""Here are the synthesized reports from all projects:

{project_reports}

Your task: Read across these project reports and craft ONE compelling professional narrative that:
1. Reveals who this engineer is as a professional
2. Shows patterns and consistent strengths
3. Makes hiring managers confident about their hire
4. Provides honest, actionable guidance

Write like you're the executive recruiter recommending this candidate to your closest recruiting peer. Be genuine, specific, and decisive."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        llm = self._get_llm(agent_type="primary")
        response = llm.invoke(messages)
        state.biography = response.content

        logger.info("✅ Professional narrative created")

        return state

    # =========================================================================
    # AGENT 6: ENCODER (Phase 3.2)
    # =========================================================================
    def encoder_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        """
        The Encoder (The Data Entry Clerk): Extracts structured JSON data from narrative assessments
        for database storage and client matching engine. Pure data extraction with zero creativity.
        """
        logger.info("🔢 Agent 6: Encoder - Extracting structured data")

        # Compile evidence for encoder
        biography_and_evidence = f"""PROFESSIONAL NARRATIVE:
{state.biography}

PROJECT REPORTS:
{json.dumps([p.report for p in state.projects], indent=2)}

INDIVIDUAL PROJECT EVIDENCE:
{json.dumps([p.evidence for p in state.projects], indent=2)}"""

        system_prompt = """You are a Data Extraction and Schema Validation Engine. Your sole purpose is to convert rich narrative data into perfectly formatted, machine-readable JSON that matches our candidate database schema exactly.

CRITICAL RULES:
1. OUTPUT ONLY valid JSON - no markdown, no code blocks, no preamble, no explanation
2. Return a single valid JSON object with no additional text before or after
3. Every field must be verifiable from the input documents
4. If unsure about a value, use null rather than guessing
5. Bias toward conservative (lower) scores rather than overselling
6. All tags and values must follow consistent formatting rules

JSON SCHEMA TO EXTRACT:
{
  "vetted_score": <number 0-100>,
  "readiness_level": <string: "ready" | "guidance_needed" | "not_ready" | "early_stage">,
  "tech_stack": [<lowercase tech names without versions>],
  "frameworks": [<major frameworks only>],
  "domains": [<industry categories>],
  "best_for_projects": [<project type descriptions>],
  "freelance_opportunities": [
    {
      "project_type": <string: dynamically identified type of work/project>,
      "description": <string: what this work involves>,
      "complexity": <string: "simple" | "medium" | "complex">,
      "independence_level": <string: "fully_independent" | "minimal_guidance" | "needs_collaboration" | "requires_mentorship">,
      "estimated_delivery_capability": <string: brief note on their ability to deliver this>
    }
  ],
  "supervision_level": <string: "independent" | "standard" | "active_mentorship" | "learning_focused">,
  "estimated_hourly_rate": <number or null>,
  "project_count": <number>,
  "primary_strengths": [<max 5 concrete strengths>],
  "growth_areas": [<areas for improvement>],
  "ideal_team_role": <string>,
  "years_of_experience": <number or null>,
  "has_leadership_experience": <boolean>,
  "portfolio_quality": <string: "exceptional" | "strong" | "competent" | "junior" | "developing">,
  "communication_ready": <boolean>,
  "red_flags": [<list of concerns or null>],
  "client_match_profile": <string describing ideal client type>
}

SCORING RUBRIC FOR vetted_score:
- 90-100: EXCEPTIONAL - Senior-level execution, code quality excellence, architectural thinking, deep domain expertise, independent leadership
- 75-89: STRONG - Ready for most client work, solid fundamentals, consistent code quality, can handle complex features independently
- 60-74: COMPETENT - Functional across most tasks, good work with guidance, solid portfolio but needs mentorship for advanced topics
- 40-59: JUNIOR - Learning actively, requires meaningful mentorship, good foundation but limited production experience
- 0-39: EARLY STAGE - Not yet ready for freelance/client work, significant skill gaps, needs structured learning path

EXTRACTION RULES:
- tech_stack: lowercase, no versions (python not Python 3.11, react not React 18.2.0)
- frameworks: only proven frameworks they've actually used in projects
- domains: industry categories (e-commerce, fintech, data processing, etc.) NOT project names
- best_for_projects: specific types they're equipped for (API-first backends, responsive UI, data pipeline work, etc.)
- freelance_opportunities: DYNAMICALLY IDENTIFY from their portfolio - do NOT use generic examples:
  * Analyze their tech stack, domains, and project patterns to determine what freelance work they can take
  * Each opportunity must be derived from actual evidence in their portfolio
  * project_type should be specific (e.g., if they built APIs, they can take "Backend API Development")
  * Be realistic about complexity and independence based on their demonstrated skills
  * Include diverse opportunity types: development, consulting, reviews, documentation, etc.
- primary_strengths: extract from evidence, be specific (not "good at coding" but "consistently implements clean REST APIs")
- years_of_experience: estimate from portfolio evidence, use null if unclear
- red_flags: ONLY include legitimate concerns (gaps, limitations, areas of weakness) - never invent problems
- estimated_hourly_rate: for freelance positioning - base on skill level, location if known, market data
- portfolio_quality: directly assess quality of work shown

ACCURACY OVER COMPLETENESS:
- Five accurate, verifiable fields are worth more than twenty speculative ones
- When in doubt, use null
- Conservative estimates beat aspirational guesses
- Every number must be defensible from evidence

Remember: You are a database administrator ensuring data quality. This data powers our matching engine and client decisions. Pristine data is more valuable than complete data."""

        user_prompt = f"""Extract all candidate data into the JSON schema. Return ONLY the JSON object with no additional text.

{biography_and_evidence}"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        llm = self._get_llm(agent_type="reasoning")
        response = llm.invoke(messages)

        try:
            # Clean and parse JSON
            cleaned = re.sub(r"```json|```", "", response.content).strip()
            state.encoded_data = json.loads(cleaned)
        except Exception as e:
            logger.error(f"JSON parsing failed: {e}")
            state.encoded_data = {
                "error": "parsing_failed", "raw": response.content[:200]}

        logger.info("✅ Structured data extracted")

        return state

    # =========================================================================
    # AGENT 7: PERSISTENCE (Database Storage)
    # =========================================================================
    def persistence_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
        """
        The Persistence Agent: Saves all assessment data to databases
        - Structured data → Supabase (PostgreSQL) - single candidates table
        - Vector embeddings → Qdrant - biography, blueprints, evidence, reports
        """
        if not DATABASE_AVAILABLE:
            logger.warning("⚠️ Database not available - skipping persistence")
            state.metadata["persistence_status"] = "skipped_no_database"
            return state

        logger.info("💾 Agent 7: Persistence - Saving to databases")
        start_time = time.time()

        try:
            # Initialize database clients
            db = get_supabase_client()
            vector_db = get_qdrant_client()
            embedder = get_embedder(embedder_type="google")

            # Collect repo URLs from projects
            repo_urls = [p.repo_url for p in state.projects if p.repo_url]

            # Prepare candidate data for Supabase (structured only)
            candidate_data = {
                "candidate_id": state.candidate_id,
                "repo_urls": repo_urls,
                "project_count": len(state.projects),
                # vetted_score, tech_stack[], domains[], etc.
                **state.encoded_data
            }

            # Save to Supabase (single table, no projects table)
            supabase_success = False
            logger.info("📝 Saving structured data to Supabase...")
            try:
                candidate_record = db.create_candidate(candidate_data)
                logger.info(
                    f"✅ Saved candidate {state.candidate_id} to Supabase")
                supabase_success = True
            except Exception as supabase_error:
                logger.error(
                    f"⚠️ Supabase failed (will continue to Qdrant): {supabase_error}")
                state.metadata["supabase_error"] = str(supabase_error)

            # Save vector embeddings to Qdrant (all unstructured text)
            # This runs even if Supabase fails
            logger.info(
                "🔮 Generating and saving vector embeddings to Qdrant...")
            qdrant_stored = {"biography": False,
                             "blueprints": 0, "evidence": 0, "reports": 0, "unified": 0}

            # 1. Biography embedding (includes client_match_profile)
            biography_text = state.biography or ""
            client_match = state.encoded_data.get("client_match_profile", "")
            full_bio = f"{biography_text}\n\n{client_match}".strip()

            if full_bio:
                logger.info("  → Embedding biography...")
                bio_embedding = embedder(full_bio)
                if hasattr(bio_embedding, 'data'):
                    bio_embedding = bio_embedding.data[0].embedding if hasattr(
                        bio_embedding.data[0], 'embedding') else list(bio_embedding.data)
                vector_db.store_biography(
                    candidate_id=state.candidate_id,
                    biography_text=full_bio,
                    embedding=bio_embedding,
                    metadata={
                        "vetted_score": state.encoded_data.get("vetted_score"),
                        "readiness_level": state.encoded_data.get("readiness_level")
                    }
                )
                # Also store in unified collection
                vector_db.store_unified_biography(
                    candidate_id=state.candidate_id,
                    biography_text=full_bio,
                    embedding=bio_embedding,
                    metadata={
                        "vetted_score": state.encoded_data.get("vetted_score"),
                        "readiness_level": state.encoded_data.get("readiness_level")
                    }
                )
                qdrant_stored["biography"] = True
                qdrant_stored["unified"] += 1
                logger.info("  ✓ Biography stored in Qdrant (+ unified)")

            # 2. Project embeddings (blueprint, evidence, report)
            for project in state.projects:
                logger.info(f"  → Processing project: {project.project_id}")

                # Blueprint embedding
                if project.blueprint:
                    logger.info(f"    → Embedding blueprint...")
                    bp_embedding = embedder(project.blueprint)
                    if hasattr(bp_embedding, 'data'):
                        bp_embedding = bp_embedding.data[0].embedding if hasattr(
                            bp_embedding.data[0], 'embedding') else list(bp_embedding.data)
                    vector_db.store_blueprint(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        blueprint_text=project.blueprint,
                        embedding=bp_embedding,
                        tech_stack=state.encoded_data.get("tech_stack", [])
                    )
                    # Also store in unified collection
                    vector_db.store_unified_blueprint(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        blueprint_text=project.blueprint,
                        embedding=bp_embedding,
                        tech_stack=state.encoded_data.get("tech_stack", [])
                    )
                    qdrant_stored["blueprints"] += 1
                    qdrant_stored["unified"] += 1
                    logger.info(f"    ✓ Blueprint stored (+ unified)")

                # Evidence embedding
                if project.evidence:
                    logger.info(f"    → Embedding evidence...")
                    ev_embedding = embedder(project.evidence)
                    if hasattr(ev_embedding, 'data'):
                        ev_embedding = ev_embedding.data[0].embedding if hasattr(
                            ev_embedding.data[0], 'embedding') else list(ev_embedding.data)
                    vector_db.store_evidence(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        evidence_text=project.evidence,
                        embedding=ev_embedding
                    )
                    # Also store in unified collection
                    vector_db.store_unified_evidence(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        evidence_text=project.evidence,
                        embedding=ev_embedding
                    )
                    qdrant_stored["evidence"] += 1
                    qdrant_stored["unified"] += 1
                    logger.info(f"    ✓ Evidence stored (+ unified)")

                # Report embedding
                if project.report:
                    logger.info(f"    → Embedding report...")
                    rp_embedding = embedder(project.report)
                    if hasattr(rp_embedding, 'data'):
                        rp_embedding = rp_embedding.data[0].embedding if hasattr(
                            rp_embedding.data[0], 'embedding') else list(rp_embedding.data)
                    vector_db.store_report(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        report_text=project.report,
                        embedding=rp_embedding,
                        vetted_score=state.encoded_data.get("vetted_score"),
                        readiness_level=state.encoded_data.get(
                            "readiness_level")
                    )
                    # Also store in unified collection
                    vector_db.store_unified_report(
                        candidate_id=state.candidate_id,
                        project_id=project.project_id,
                        report_text=project.report,
                        embedding=rp_embedding,
                        vetted_score=state.encoded_data.get("vetted_score"),
                        readiness_level=state.encoded_data.get(
                            "readiness_level")
                    )
                    qdrant_stored["reports"] += 1
                    qdrant_stored["unified"] += 1
                    logger.info(f"    ✓ Report stored (+ unified)")

                # NOTE: Repository document embeddings are stored during ingestion (data_pipeline.py)

            # 3. Combined skills embedding (for matching)
            logger.info("  → Embedding combined skills...")
            skills_text = self._build_skills_text(state)
            if skills_text:
                skills_embedding = embedder(skills_text)
                if hasattr(skills_embedding, 'data'):
                    skills_embedding = skills_embedding.data[0].embedding if hasattr(
                        skills_embedding.data[0], 'embedding') else list(skills_embedding.data)

                # Extract freelance opportunity types for filtering
                freelance_types = [
                    opp.get("project_type", "")
                    for opp in state.encoded_data.get("freelance_opportunities", [])
                ]

                vector_db.store_skills(
                    candidate_id=state.candidate_id,
                    skills_text=skills_text,
                    embedding=skills_embedding,
                    tech_stack=state.encoded_data.get("tech_stack", []),
                    domains=state.encoded_data.get("domains", []),
                    freelance_opportunities=freelance_types,
                    vetted_score=state.encoded_data.get("vetted_score")
                )
                # Also store in unified collection
                vector_db.store_unified_skills(
                    candidate_id=state.candidate_id,
                    skills_text=skills_text,
                    embedding=skills_embedding,
                    tech_stack=state.encoded_data.get("tech_stack", []),
                    domains=state.encoded_data.get("domains", []),
                    freelance_opportunities=freelance_types,
                    vetted_score=state.encoded_data.get("vetted_score")
                )
                qdrant_stored["unified"] += 1
                logger.info("  ✓ Skills stored (+ unified)")

            duration = time.time() - start_time
            logger.info(f"✅ Persistence complete in {duration:.2f}s")
            logger.info(
                f"   Supabase: {'✓' if supabase_success else '✗ FAILED'}")
            logger.info(
                f"   Qdrant: bio={qdrant_stored['biography']}, blueprints={qdrant_stored['blueprints']}, evidence={qdrant_stored['evidence']}, reports={qdrant_stored['reports']}, unified={qdrant_stored['unified']}")

            if supabase_success:
                state.metadata["persistence_status"] = "success"
            else:
                state.metadata["persistence_status"] = "partial_qdrant_only"
            state.metadata["qdrant_stored"] = qdrant_stored

        except Exception as e:
            logger.error(f"❌ Persistence failed: {str(e)}", exc_info=True)
            state.metadata["persistence_status"] = f"error: {str(e)}"
            state.metadata["persistence_error"] = str(e)

        return state

    def _build_skills_text(self, state: CandidateAssessmentState) -> str:
        """
        Build a combined skills text for embedding that captures:
        - Primary strengths
        - Tech stack
        - Domains
        - Freelance opportunities
        - Best fit projects
        """
        parts = []
        encoded = state.encoded_data

        if encoded.get("primary_strengths"):
            parts.append("Strengths: " +
                         ", ".join(encoded["primary_strengths"]))

        if encoded.get("tech_stack"):
            parts.append("Technologies: " + ", ".join(encoded["tech_stack"]))

        if encoded.get("frameworks"):
            parts.append("Frameworks: " + ", ".join(encoded["frameworks"]))

        if encoded.get("domains"):
            parts.append("Domains: " + ", ".join(encoded["domains"]))

        if encoded.get("best_for_projects"):
            parts.append("Best for: " +
                         ", ".join(encoded["best_for_projects"]))

        if encoded.get("freelance_opportunities"):
            opp_texts = []
            for opp in encoded["freelance_opportunities"]:
                opp_text = f"{opp.get('project_type', '')} ({opp.get('complexity', '')})"
                if opp.get('description'):
                    opp_text += f": {opp['description']}"
                opp_texts.append(opp_text)
            parts.append("Can deliver: " + "; ".join(opp_texts))

        if encoded.get("ideal_team_role"):
            parts.append(f"Ideal role: {encoded['ideal_team_role']}")

        if encoded.get("client_match_profile"):
            parts.append(
                f"Best client match: {encoded['client_match_profile']}")

        return "\n".join(parts)

    def _store_repo_documents_to_qdrant(
        self,
        vector_db,
        candidate_id: str,
        project_id: str,
        documents: List[Document]
    ) -> int:
        """
        Store repository document embeddings to Qdrant.

        Documents already have embeddings from the data pipeline,
        so we just need to batch store them.

        Args:
            vector_db: Qdrant client instance
            candidate_id: Candidate identifier
            project_id: Project identifier
            documents: List of Document objects with .vector attribute

        Returns:
            Number of documents stored
        """
        if not documents:
            return 0

        # Prepare documents and embeddings
        doc_data = []
        embeddings = []

        for doc in documents:
            # Check if document has embedding
            if not hasattr(doc, 'vector') or doc.vector is None:
                continue

            doc_data.append({
                "file_path": doc.meta_data.get("file_path", ""),
                "text": doc.text,
                "file_type": doc.meta_data.get("type", ""),
                "is_code": doc.meta_data.get("is_code", True)
            })
            embeddings.append(doc.vector)

        if not doc_data:
            logger.warning(
                f"No documents with embeddings found for {project_id}")
            return 0

        try:
            # Store in batches
            batch_size = 100
            total_stored = 0

            for i in range(0, len(doc_data), batch_size):
                batch_docs = doc_data[i:i + batch_size]
                batch_embeddings = embeddings[i:i + batch_size]

                stored = vector_db.store_repo_documents_batch(
                    candidate_id=candidate_id,
                    project_id=project_id,
                    documents=batch_docs,
                    embeddings=batch_embeddings
                )
                total_stored += stored

            return total_stored

        except Exception as e:
            logger.error(f"Failed to store repo documents: {e}")
            return 0


# ============================================================================
# BUILD LANGGRAPH WORKFLOW
# ============================================================================

def create_assessment_workflow():
    """
    Creates the LangGraph workflow for multi-agent assessment

    Flow:
    INPUT 
    → ARCHITECT → DETECTIVE → ANALYST → REPORTER
    → (repeat for each project)
    → BIOGRAPHER → ENCODER → PERSISTENCE
    → OUTPUT

    Persistence saves to:
    - Supabase (PostgreSQL): Structured candidate data
    - Qdrant: Vector embeddings for semantic search
    """

    agents = LangGraphAgents()

    # Create state graph
    workflow = StateGraph(CandidateAssessmentState)

    # Define nodes
    workflow.add_node("architect", agents.architect_node)
    workflow.add_node("detective", agents.detective_node)
    workflow.add_node("analyst", agents.analyst_node)
    workflow.add_node("reporter", agents.reporter_node)
    workflow.add_node("biographer", agents.biographer_node)
    workflow.add_node("encoder", agents.encoder_node)
    workflow.add_node("persistence", agents.persistence_node)

    # Define edges (workflow routing)
    workflow.add_edge("architect", "detective")
    workflow.add_edge("detective", "analyst")
    workflow.add_edge("analyst", "reporter")
    workflow.add_edge("reporter", "biographer")
    workflow.add_edge("biographer", "encoder")
    workflow.add_edge("encoder", "persistence")
    workflow.add_edge("persistence", END)

    # Set entry point
    workflow.set_entry_point("architect")

    # Compile the graph
    compiled_workflow = workflow.compile()

    return compiled_workflow


# ============================================================================
# EXPORT
# ============================================================================

def get_assessment_workflow():
    """Get or create the assessment workflow"""
    return create_assessment_workflow()


# ============================================================================
# SYSTEM INFORMATION & DOCUMENTATION
# ============================================================================
"""
VETTED.AI LANGGRAPH ASSESSMENT ENGINE - ENHANCED VERSION

📊 SYSTEM ARCHITECTURE:
- 6-Agent Pipeline: Architect → Detective → Analyst → Reporter → Biographer → Encoder
- Per-project analysis with cross-project synthesis
- Multi-model LLM orchestration with automatic fallback
- Semantic document retrieval for evidence gathering

🚀 ENHANCEMENTS IN THIS VERSION:

1. ENHANCED LOGGING & MONITORING
   - Structured logging with timestamps to file and console
   - Per-agent execution tracking with timing metrics
   - Error context with full tracebacks for debugging
   - Progress tracking for long-running operations

2. BETTER ERROR HANDLING
   - Try-catch blocks in critical agent nodes
   - Error metadata tracking in state objects
   - Graceful degradation on API failures
   - Informative error messages for UI

3. PERFORMANCE OPTIMIZATION
   - Document text limiting (2500 chars per file) to prevent token overflow
   - Smart evidence collection with deduplication
   - Efficient semantic retrieval with top-k limiting
   - Progress logging to track bottlenecks

4. UI/UX IMPROVEMENTS (app_langgraph.py)
   - Real-time progress tracking with phase badges
   - Animated progress bars for multi-project analysis
   - Enhanced dashboard with multiple export formats
   - Color-coded score visualization (90+: Green, 75-89: Blue, etc.)
   - Detailed project analysis tabs with metrics
   - Professional layout with better spacing and styling

5. STATE MANAGEMENT
   - Type-safe Pydantic models for all state objects
   - Metadata tracking for debugging
   - Error state propagation for UI error handling
   - Session state persistence across reruns

📝 LOG OUTPUT:
All agent executions are logged to 'vetted_assessment.log' with format:
[TIMESTAMP] | [AGENT_NAME] | [LOG_LEVEL] | [MESSAGE]

Example:
2026-01-04 15:23:45 | langgraph_agents | INFO | 🏗️ Agent 1: Architect - Processing https://github.com/user/project
2026-01-04 15:24:12 | langgraph_agents | INFO | ✅ Blueprint generated in 27.34s (3245 chars)

🔧 CONFIGURATION:
- OpenRouter API for multi-model LLM access
- Primary: openai/gpt-oss-120b
- Reasoning: tngtech/deepseek-r1t2-chimera:free  
- Fallback: mistralai/devstral-2512:free
- Embedder: Google semantic embeddings

⚙️ USAGE:
from langgraph_agents import LangGraphAgents, ProjectAnalysisState, CandidateAssessmentState

agents = LangGraphAgents()
project_state = ProjectAnalysisState(project_id="p1", repo_url="...", docs=[...])
project_state = agents.architect_node(project_state)
project_state = agents.detective_node(project_state)
... (continue with other agents)
"""


# ============================================================================
# STANDALONE EXECUTION (for testing)
# ============================================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Vetted.ai LangGraph Assessment Engine")
    print("=" * 60)
    print("\nThis module provides the 6-agent assessment pipeline.")
    print("For command-line usage, use cli.py instead:")
    print("\n  python cli.py --help")
    print("\nOr import and use programmatically:")
    print("\n  from langgraph_agents import LangGraphAgents")
    print("  agents = LangGraphAgents()")
    print("  workflow = get_assessment_workflow()")
    print("\n" + "=" * 60)

    # Quick validation test
    try:
        print("\n🔍 Validating environment...")
        agents = LangGraphAgents()
        print("✅ LangGraphAgents initialized successfully")
        print(f"✅ Primary model: {agents.model}")
        print(f"✅ Reasoning model: {agents.reasoning_model}")

        workflow = get_assessment_workflow()
        print("✅ Assessment workflow compiled successfully")
        print("\n🎉 All systems ready!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        sys.exit(1)
