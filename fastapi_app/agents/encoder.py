import logging
import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from .state import CandidateAssessmentState

logger = logging.getLogger(__name__)

def encoder_node(self, state: CandidateAssessmentState) -> CandidateAssessmentState:
    logger.info("🔢 Agent 5: Encoder - Extracting structured data")
    context = f"BIO:\n{state.biography}\nREPORTS:\n{json.dumps([p.report for p in state.projects])}"
    
    # Valid enum values
    VALID_READINESS_LEVELS = ['ready', 'guidance_needed', 'not_ready', 'early_stage']
    VALID_SUPERVISION_LEVELS = ['independent', 'standard', 'active_mentorship', 'learning_focused']
    VALID_PORTFOLIO_QUALITY = ['exceptional', 'strong', 'competent', 'junior', 'developing']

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
