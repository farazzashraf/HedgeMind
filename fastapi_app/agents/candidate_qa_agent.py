"""Candidate Q&A Agent - Rewritten

Provides a conversational agent that uses vector search to answer client
questions about specific candidates. Uses tool-calling for retrieval.
"""
import logging
import os
from typing import List, Dict, Any, Optional
from datetime import datetime

from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from database.supabase_client import SupabaseClient
from dotenv import load_dotenv

try:
    from api.tools.embedder import get_embedder
    from database.qdrant_client import QdrantVectorDB
    from api.config import get_embedder_type
except Exception as e:
    get_embedder = None
    QdrantVectorDB = None
    get_embedder_type = None

logger = logging.getLogger(__name__)
# logger diagnostics for clients will be emitted after initialization

load_dotenv()

class CandidateQnAAgent:
    """Conversational Q&A agent for candidate-specific queries.
    
    Uses vector search over unified candidate profiles to answer questions.
    Designed for natural conversation, not formal reports.
    """

    def __init__(self):
        self._qdrant = None
        self._embedder = None
        self._llm = None
        # persisted diagnostic attributes
        self._embedder_type = None
        self._llm_provider = None
        self._llm_model = None
        self._llm_base_url = None
    def _init_clients(self):
        """Lazy initialization of clients"""
        if self._qdrant is None:
            if QdrantVectorDB is None:
                raise RuntimeError("QdrantVectorDB not available")
            self._qdrant = QdrantVectorDB()

        if self._embedder is None:
            if get_embedder is None or get_embedder_type is None:
                raise RuntimeError("Embedder not available")
            e_type = get_embedder_type() or os.getenv("EMBEDDER_TYPE", "google")
            self._embedder = get_embedder(embedder_type=e_type)
            self._embedder_type = e_type
            logger.info(f"Embedder initialized: type={e_type}")
        if self._llm is None:
            # Provider priority: OpenRouter > Groq > Ollama
            openrouter_key = os.getenv("OPENROUTER_API_KEY")
            groq_key = os.getenv("GROQ_API_KEY")
            ollama_url = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
            if openrouter_key:
                api_key = openrouter_key
                base_url = "https://openrouter.ai/api/v1"
                model = "meta-llama/llama-3.3-70b-instruct:free"
                provider = "openrouter"
            if groq_key:
                api_key = groq_key
                base_url = "https://api.groq.com/openai/v1"
                model = os.getenv("CANDIDATE_QA_MODEL", "openai/gpt-oss-120b")
                provider = "groq"
            else:
                api_key = "ollama"
                base_url = ollama_url
                model = os.getenv("CANDIDATE_QA_MODEL", "llama3.2")
                provider = "ollama"

            # persist diagnostic info before creating client
            self._llm_provider = provider
            self._llm_model = model
            self._llm_base_url = base_url

            self._llm = ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url=base_url,
                temperature=0.3,  # Slightly creative but mostly factual
                max_tokens=800,   # Keep responses concise
                timeout=30
            )

            try:
                logger.info(f"LLM initialized: provider={self._llm_provider}, model={self._llm_model}, base_url={self._llm_base_url}")
                logger.debug(f"LLM settings: temperature=0.3, max_tokens=800, timeout=30")
            except Exception:
                logger.debug("LLM initialized (could not stringify provider/model)")

    def _embed(self, text: str) -> List[float]:
        """Generate embedding for text"""
        out = self._embedder(text, model_kwargs={"task_type": "RETRIEVAL_QUERY"})
        
        # Handle different embedder output formats
        if hasattr(out, 'data') and out.data:
            maybe = out.data[0]
            return maybe.embedding if hasattr(maybe, 'embedding') else maybe
        if isinstance(out, list):
            return out
        if hasattr(out, 'embedding'):
            return out.embedding
            
        raise RuntimeError(f"Unknown embedder output format: {type(out)}")

    def _validate_candidate(self, candidate_id: str) -> bool:
        """Check if candidate exists in database"""
        try:
            db = SupabaseClient()
            
            # Try profiles_candidate first (primary source)
            result = db.client.from_("profiles_candidate")\
                .select("id")\
                .eq("id", candidate_id)\
                .maybe_single()\
                .execute()
            
            if result.data:
                return True
            
            # Fallback to candidates table
            result = db.client.from_("candidates")\
                .select("id")\
                .eq("id", candidate_id)\
                .maybe_single()\
                .execute()
            
            return bool(result.data)
            
        except Exception as e:
            logger.error(f"Candidate validation failed: {e}")
            raise ValueError(f"Failed to validate candidate: {e}")
        
    def _get_candidate_context(self, candidate_id: str) -> Dict[str, Any]:
        """Fetch candidate metadata for prompt context"""
        db = SupabaseClient()
        # Try `candidates` table first — some rows use `name`, others use `first_name`/`last_name`.
        fields = "id, name, first_name, last_name, email, designation, vetted_score, primary_strengths, portfolio_quality"
        try:
            res = db.client.from_("candidates").select(fields).eq("id", candidate_id).maybe_single().execute()
        except Exception as e:
            logger.debug(f"candidates table query failed for {candidate_id}: {e}")
            res = None

        data = None
        if res and getattr(res, 'data', None):
            data = res.data

        # Fallback to profiles_candidate if no data found in candidates
        if not data:
            try:
                pres = db.client.from_("profiles_candidate").select("id, first_name, last_name, email, designation").eq("id", candidate_id).maybe_single().execute()
            except Exception as e:
                logger.debug(f"profiles_candidate query failed for {candidate_id}: {e}")
                pres = None

            if pres and getattr(pres, 'data', None):
                data = pres.data

        if not data:
            # No metadata available — return empty dict (handled by caller)
            logger.debug(f"No candidate metadata found for {candidate_id}")
            return {}

        # Build a display name from available fields
        name = data.get('name') or ((data.get('first_name') or '') + ' ' + (data.get('last_name') or '')).strip() or data.get('email') or 'Unknown'

        return {
            "name": name,
            "designation": data.get('designation', 'Not specified'),
            "vetted_score": data.get('vetted_score'),
            "primary_strengths": data.get('primary_strengths') or [],
            "portfolio_quality": data.get('portfolio_quality')
        }

    def answer_question(
        self,
        candidate_id: str,
        question: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        job_id: Optional[str] = None,
        preloaded_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Answer a client question about a candidate.
        
        Args:
            candidate_id: UUID of the candidate
            question: User's question
            conversation_history: Optional list of {"role": "user/assistant", "content": "..."}
        
        Returns:
            {
                "answer": str,
                "sources": List[Dict],  # Files/docs used
                "search_count": int     # Number of vector searches performed
            }
        """
        # Validate inputs
        if not question or not question.strip():
            raise ValueError("Question cannot be empty")
        if not candidate_id:
            raise ValueError("candidate_id is required")

        # Initialize clients
        self._init_clients()

        # Log resolved provider/model/embedder for diagnostics (ensure visible on each request)
        try:
            provider = getattr(self, '_llm_provider', None)
            model = getattr(self, '_llm_model', None)
            base_url = getattr(self, '_llm_base_url', None)
            embedder_type = getattr(self, '_embedder_type', None) or (get_embedder_type() if get_embedder_type else os.getenv('EMBEDDER_TYPE'))

            # Fallback to env detection if attributes missing
            if not provider:
                if os.getenv('OPENROUTER_API_KEY'):
                    provider = 'openrouter'
                elif os.getenv('GROQ_API_KEY'):
                    provider = 'groq'
                else:
                    provider = 'ollama'

            if not model:
                model = os.getenv('CANDIDATE_QA_MODEL') or (getattr(self._llm, 'model', None) if self._llm else None)

            if not base_url and getattr(self._llm, 'base_url', None):
                base_url = getattr(self._llm, 'base_url')

            logger.info(f"Agent runtime: embedder={embedder_type or 'unknown'}, provider={provider}, model={model}, base_url={base_url}")
        except Exception as e:
            logger.debug(f"Failed to log runtime client info: {e}")

        # Validate candidate exists (skip if preloaded candidate context provided)
        if not preloaded_context or not preloaded_context.get('candidate'):
            if not self._validate_candidate(candidate_id):
                raise ValueError(f"Candidate '{candidate_id}' not found in database")

        # Track searches for diagnostics
        search_log: List[Dict[str, Any]] = []
        sources_used: Dict[str, Dict] = {}  # file_path -> metadata

        # Define vector search tool
        @tool
        def search_candidate_documents(query: str, limit: int = 5) -> str:
            """Search the candidate's documents using semantic search.
            
            Use this when you need specific information about the candidate's:
            - Skills, technologies, or frameworks
            - Work experience or projects
            - Education or certifications
            - Code samples or technical work
            
            Args:
                query: Natural language search query (be specific)
                limit: Max number of results (default: 5)
                content_types: Optional list like ["skills", "report", "blueprint"]
            
            Returns:
                Formatted text snippets from matching documents
            """
            try:
                logger.info(f"Vector search: '{query}' (candidate={candidate_id[:8]}...)")
                
                # Generate embedding
                emb = self._embed(query)
                
                # Search unified collection with candidate filter
                results = self._qdrant.search_unified(
                    query_embedding=emb,
                    limit=20,  # No over-fetching
                    score_threshold=0.0,  # Higher threshold for quality
                    candidate_id=candidate_id,
                )

                logger.info(f"All results for candidate {candidate_id[:8]}:")
                for r in results:
                    preview = r.get('text', '')[:100].replace('\n', ' ')
                    logger.info(f"  Score: {r.get('score'):.3f} | {preview}")

                if not results:
                    logger.info(f"No matches for: '{query}'")
                    search_log.append({
                        "query": query,
                        "found": False,
                        "count": 0,
                        "timestamp": datetime.now().isoformat()
                    })
                    return "No matching documents found for this query."

                # Format results
                logger.info(f"Found {len(results)} matches")
                formatted_parts = []
                
                for idx, r in enumerate(results, 1):
                    file_path = r.get('file_path', 'unknown')
                    content_type = r.get('content_type', 'unknown')
                    score = r.get('score', 0.0)
                    text = (r.get('text') or '').strip()
                    
                    # Track source
                    if file_path not in sources_used:
                        sources_used[file_path] = {
                            "path": file_path,
                            "score": score,
                            "content_type": content_type
                        }
                    
                    # Format snippet (keep it readable)
                    snippet = text[:600] + "..." if len(text) > 600 else text
                    formatted_parts.append(
                        f"[Source {idx}: {file_path}]\n{snippet}"
                    )

                search_log.append({
                    "query": query,
                    "found": True,
                    "count": len(results),
                    "files": [r.get('file_path') for r in results],
                    "timestamp": datetime.now().isoformat()
                })

                return "\n\n---\n\n".join(formatted_parts)

            except Exception as e:
                logger.error(f"Search tool error: {e}")
                return f"Search failed: {str(e)}"

        # Build conversation with tool binding
        try:
            llm_with_tools = self._llm.bind_tools([search_candidate_documents])
        except Exception as e:
            logger.error(f"Failed to bind tools: {e}")
            raise RuntimeError(f"Tool binding failed: {e}")

        # Fetch candidate metadata for prompt context (name, strengths)
        if preloaded_context and preloaded_context.get('candidate'):
            cand_ctx = preloaded_context.get('candidate')
        else:
            cand_ctx = self._get_candidate_context(candidate_id)
        candidate_display_name = cand_ctx.get('name') or candidate_id

        # If preloaded_context provided, use it for job context; otherwise resolve from DB
        job_ctx: Dict[str, Any] = {}
        if preloaded_context and preloaded_context.get('job'):
            job_ctx = preloaded_context.get('job')
        else:
            try:
                db = SupabaseClient()
                resolved_job_id = job_id

                if not resolved_job_id:
                    # Find most recent match for this candidate
                    try:
                        mc = db.client.from_("job_candidates").select("job_id, match_reasoning, ai_match_score, ai_matched_at").eq("candidate_id", candidate_id).order("ai_matched_at", desc=True).limit(1).maybe_single().execute()
                        if getattr(mc, 'data', None):
                            resolved_job_id = mc.data.get('job_id')
                            match_data = {
                                'match_reasoning': mc.data.get('match_reasoning'),
                                'ai_match_score': mc.data.get('ai_match_score')
                            }
                            logger.debug(f"Found recent job_candidates entry for candidate={candidate_id}: job_id={resolved_job_id}")
                        else:
                            match_data = None
                    except Exception as e:
                        logger.debug(f"Error querying job_candidates for candidate={candidate_id}: {e}")
                        resolved_job_id = None
                        match_data = None

                if resolved_job_id:
                    # Fetch job details
                    try:
                        job_res = db.client.from_("jobs").select("id, title, description, required_skills, client_id").eq("id", resolved_job_id).maybe_single().execute()
                        if getattr(job_res, 'data', None):
                            job = job_res.data
                        else:
                            job = None
                    except Exception as e:
                        logger.debug(f"Error fetching job {resolved_job_id}: {e}")
                        job = None

                    client_info = None
                    if job and job.get('client_id'):
                        try:
                            pc = db.client.from_("profiles_clients").select("id, company_name, first_name, last_name, email").eq("id", job.get('client_id')).maybe_single().execute()
                            if getattr(pc, 'data', None):
                                client_info = pc.data
                        except Exception as e:
                            logger.debug(f"Error fetching client profile {job.get('client_id')}: {e}")

                    job_ctx = {
                        "id": job.get('id') if job else resolved_job_id,
                        "title": job.get('title') if job else None,
                        "description": (job.get('description') or '')[:1000] if job else None,
                        "required_skills": job.get('required_skills') or [] if job else [],
                        "match_reasoning": (match_data.get('match_reasoning') if match_data else None),
                        "match_score": (match_data.get('ai_match_score') if match_data else None),
                        "client": client_info
                    }
            except Exception as e:
                logger.debug(f"Could not fetch job context: {e}\n{e}")

        # Logging: report whether job context was found for diagnostics
        if job_id or job_ctx.get('id'):
            logger.info(f"Job context resolved: job_id={job_ctx.get('id')} title={job_ctx.get('title')}")
            logger.debug(f"Job context details: {job_ctx}")
        else:
            logger.debug("No job context available for this request")

        # System prompt - CRITICAL for good responses
        job_section = ""
        if job_ctx:
            jr = job_ctx
            jr_title = jr.get('title') or jr.get('id')
            jr_desc = (jr.get('description') or '').replace('\n', ' ')[:400]
            jr_reason = jr.get('match_reasoning')
            jr_score = jr.get('match_score')
            job_section = f"\n\nJOB CONTEXT:\n- Job: {jr_title}\n- Description: {jr_desc}\n"
            if jr_reason:
                job_section += f"- Match Reason: {jr_reason}\n"
            if jr_score:
                job_section += f"- Match Score: {jr_score}%\n"

        # Candidate strengths and job required skills for prompt
        strengths_section = ""
        try:
            strengths = cand_ctx.get('primary_strengths') or []
            if strengths:
                strengths_section = "\n\nCANDIDATE STRENGTHS:\n- " + "\n- ".join([str(s) for s in strengths[:6]]) + "\n"
        except Exception:
            strengths_section = ""

        job_requirements_section = ""
        try:
            reqs = job_ctx.get('required_skills') if job_ctx else []
            if reqs:
                # ensure a concise list
                job_requirements_section = "\n\nJOB REQUIREMENTS (prioritized):\n- " + "\n- ".join([str(r) for r in (reqs if isinstance(reqs, list) else [reqs])][:8]) + "\n"
        except Exception:
            job_requirements_section = ""

        system_prompt = f"""You are a conversational assistant helping clients learn about the candidate: {candidate_display_name}.{job_section}{strengths_section}{job_requirements_section}
    When job context is provided, the user may ask questions about that job (e.g., 'what are the job requirements', 'how well does the candidate match the job'). In such cases, answer the user's question using the provided job context and candidate strengths.

YOUR COMMUNICATION STYLE:
- Be natural and conversational
- Keep responses concise (2-4 sentences unless more detail is needed)
- Use simple paragraphs - NO tables, NO excessive bullet points

WHEN TO USE TOOLS:
- If user asks anything about candidate specifics with their job they posted, use the tool to know it.
- User asks about skills/tech → search_candidate_documents("what technologies frameworks and programming languages")
- User asks about projects → search_candidate_documents("projects and applications built")
- User asks about education → search_candidate_documents("education degree university")
- User just greets you → respond WITHOUT using tools
- User asks unrelated questions → politely decline

CRITICAL: Always use descriptive natural language searches, NOT single keywords.
❌ search_candidate_documents("skills")
✅ search_candidate_documents("what programming languages and technologies does the candidate know")

HOW TO USE SEARCH RESULTS:
- Synthesize information naturally
- If info found: answer directly and briefly mention the source
- If nothing found: say so honestly
- NEVER make up information

Keep responses conversational and concise."""

        # Build message history
        messages = [SystemMessage(content=system_prompt)]
        
        # Add conversation history if provided
        if conversation_history:
            for msg in conversation_history[-6:]:  # Last 6 messages for context
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))
        
        # Add current question
        # If job context exists, prepend an explicit Job Context message so the LLM can reference it
        if job_ctx:
            try:
                jc = job_ctx
                job_ctx_text = f"JOB CONTEXT:\nTitle: {jc.get('title') or jc.get('id')}\nRequired skills: {', '.join(jc.get('required_skills') or [])}\nDescription: {(jc.get('description') or '')[:800]}"
            except Exception:
                job_ctx_text = "JOB CONTEXT: (details unavailable)"
            messages.append(HumanMessage(content=job_ctx_text))

        messages.append(HumanMessage(content=question))

        # Agent loop
        max_turns = 5  # Reduced from 10 - most queries resolve in 1-2 turns
        for turn in range(max_turns):
            try:
                ai_response = llm_with_tools.invoke(messages)
            except Exception as e:
                logger.error(f"LLM invocation failed: {e}")
                return {
                    "answer": f"Sorry, I encountered an error: {str(e)}",
                    "sources": [],
                    "search_count": len(search_log)
                }

            messages.append(ai_response)

            # Check if LLM wants to use tools
            if not hasattr(ai_response, 'tool_calls') or not ai_response.tool_calls:
                # No tools called - this is the final answer
                final_answer = ai_response.content if hasattr(ai_response, 'content') else str(ai_response)
                
                return {
                    "answer": final_answer,
                    "sources": list(sources_used.values()),
                    "search_count": len(search_log)
                }

            # Execute tool calls
            for tool_call in ai_response.tool_calls:
                tool_name = tool_call.get('name')
                tool_id = tool_call.get('id')
                
                if tool_name == 'search_candidate_documents':
                    try:
                        result = search_candidate_documents.invoke(tool_call)
                    except Exception as e:
                        logger.error(f"Tool execution failed: {e}")
                        result = f"Search error: {str(e)}"
                    
                    messages.append(ToolMessage(content=result, tool_call_id=tool_id))

        # Max turns exceeded - force final answer
        logger.warning(f"Max turns ({max_turns}) exceeded, forcing final answer")
        try:
            final_response = self._llm.invoke(messages + [
                HumanMessage(content="Please provide your final answer based on the information gathered.")
            ])
            final_answer = final_response.content if hasattr(final_response, 'content') else str(final_response)
        except Exception as e:
            logger.error(f"Final answer generation failed: {e}")
            final_answer = "I've gathered information but had trouble formulating a response. Please try rephrasing your question."

        return {
            "answer": final_answer,
            "sources": list(sources_used.values()),
            "search_count": len(search_log)
        }


# Singleton pattern
_agent_singleton: Optional[CandidateQnAAgent] = None

def get_candidate_qa_agent() -> CandidateQnAAgent:
    """Get or create the singleton agent instance"""
    global _agent_singleton
    if _agent_singleton is None:
        _agent_singleton = CandidateQnAAgent()
    return _agent_singleton