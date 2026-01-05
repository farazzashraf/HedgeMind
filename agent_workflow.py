import logging
import json
import re
import time
import numpy as np
from typing import List, Dict
from adalflow.core.types import Document

# Adjust import based on your actual structure
try:
    from api.tools.embedder import get_embedder
except ImportError:
    def get_embedder(embedder_type): return lambda x: [0.1] * 1536

logger = logging.getLogger(__name__)

# --- HELPERS ---

def compute_similarity(query_vec, doc_vec):
    """Cosine similarity calculation"""
    try:
        q, d = np.array(query_vec).flatten(), np.array(doc_vec).flatten()
        norm = np.linalg.norm(q) * np.linalg.norm(d)
        return np.dot(q, d) / norm if norm != 0 else 0.0
    except:
        logger.error(f"Similarity calculation failed: {e}")
        return 0.0


def semantic_retrieve(documents: List[Document], query: str, top_k: int = 5) -> List[Document]:
    """Retrieve relevant documents using in-memory vectors"""
    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'):
            query_vec = query_vec.data[0].embedding if hasattr(
                query_vec.data[0], 'embedding') else query_vec.data

        scored = []
        for doc in documents:
            if hasattr(doc, 'vector') and doc.vector:
                scored.append((doc, compute_similarity(query_vec, doc.vector)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return []
    
# --- CLASS DEFINITION ---


class AgentWorkflow:
    def __init__(self, client, model="llama-3.3-70b-versatile"):
        self.client = client
        self.model = model
        self.reasoning_model = "tngtech/deepseek-r1t2-chimera:free"
        self.supported_model = "openai/gpt-oss-120b"

        # 2. If #1 fails, use this (Mistral)
        self.fallback_model = "mistralai/devstral-2512:free"

    def _make_api_call(self, model_id, system_prompt, user_prompt, temperature, json_mode=False):
        """Helper to create the stream object"""

        # Prepare kwargs
        params = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "model": model_id,
            "temperature": temperature,
            "stream": True,
            # "max_tokens": 4096,
            "seed": 42  # 🟢 NEW: Ensures consistent grading
        }

        # 🟢 NEW: Enable JSON mode only for agents that need it
        # Note: Not all OSS models support this flag, so we wrap it safely
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        return self.client.chat.completions.create(**params)

    def stream_llm(self, system_prompt, user_prompt, status_placeholder, label="Thinking...", temperature=0.1, model_override=None):
        """
        Streams response with Automatic Fallback logic.
        """

        # Determine initial target model
        target_model = model_override if model_override else self.model

        # Debug Log
        print(f"🤖 AGENT: Attempting with {target_model}...")

        stream = None
        current_model_name = target_model

        try:
            # 🟢 ATTEMPT 1: Primary Model
            stream = self._make_api_call(
                target_model, system_prompt, user_prompt, temperature)

        except Exception as e:
            # 🔴 FAILURE: Primary failed
            error_msg = str(e)
            print(f"⚠️ Primary model {target_model} failed: {error_msg}")

            # Check if we should try fallback (only if we were using the reasoning model)
            if target_model == self.reasoning_model:
                print(f"🔄 Switching to Fallback: {self.fallback_model}")
                if status_placeholder:
                    status_placeholder.warning(
                        f"Primary AI busy. Switching to Mistral...")

                try:
                    # 🟢 ATTEMPT 2: Fallback Model (Mistral)
                    target_model = self.fallback_model
                    current_model_name = self.fallback_model
                    stream = self._make_api_call(
                        target_model, system_prompt, user_prompt, temperature)
                except Exception as e2:
                    # Double Failure
                    logger.error(f"Fallback failed: {e2}")
                    if status_placeholder:
                        status_placeholder.error(
                            "❌ Both AI models failed. Please try again.")
                    return "Error: AI Service Unavailable."
            else:
                # If it wasn't the reasoning model (e.g. Llama failed), just report error
                if status_placeholder:
                    status_placeholder.error(f"AI Error: {error_msg}")
                return f"Error: {error_msg}"

        # Process the valid stream (from either primary or fallback)
        try:
            full_response = ""
            for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    full_response += content
                    if status_placeholder:
                        # Update UI with current status
                        status_placeholder.info(
                            f"**{label}**\n*(Brain: {current_model_name})*\n\n{full_response}")

            if status_placeholder:
                status_placeholder.success(f"**{label}**\n\n{full_response}")
            return full_response

        except Exception as e:
            logger.error(f"Stream consumption error: {e}")
            return f"Error reading stream: {e}"

    
    # --- AGENT METHODS (REPURPOSED FOR SKILL ASSESSMENT) ---

    def agent_architect(self, file_tree: str, config_files: str, readme: str, ui_container):
        """
        Portfolio Architect: Analyzes the graduate's project to understand their technical capabilities
        """
        system = """You are a Senior Technical Recruiter and Portfolio Analyst for a freelance talent platform.

Your goal: Analyze this candidate's portfolio project to assess their technical skills and readiness for freelance work.

Evaluate the project as a complete portfolio artifact, not as a code review.

Focus on:
- What technologies and frameworks they've used (frontend, backend, database, etc.)
- Project complexity and scope (simple CRUD vs complex system)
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

        prompt = f"""PORTFOLIO PROJECT STRUCTURE:
{file_tree}

CONFIGURATION FILES:
{config_files}

PROJECT README:
{readme}

Analyze this candidate's portfolio project and create their Technical Skills Profile."""

        return self.stream_llm(system, prompt, ui_container, label="🏗️ Analyzing portfolio project...", temperature=0.0, model_override=self.supported_model)

    def agent_detective(self, blueprint: str, ui_container):
        """
        Skill Detective: Generates targeted questions to assess the graduate's capabilities
        """
        system = """You are a Portfolio Evaluation Reasoning Engine.

Your task is to DERIVE assessment questions by logically analyzing the given Technical Skills Profile.

Rules:
- Think step by step internally before producing output.
- Each question must map to observable signals in the portfolio project.
- Avoid generic, opinion-based, or purely theoretical questions.
- Prefer questions that assess real-world project readiness.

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
"""

        prompt = f"""TECHNICAL SKILLS PROFILE:
{blueprint}

Generate questions to assess this candidate
's skill level and freelance readiness.
Return ONLY a JSON array of strings."""

        response = self.stream_llm(
            system,
            prompt,
            ui_container,
            label="🕵️ Generating skill assessment questions...",
            temperature=0.2,
            model_override=self.reasoning_model
        )

        try:
            cleaned = re.sub(r"```json|```", "", response).strip()
            return json.loads(cleaned)
        except:
            questions = [line.strip('- ').strip()
                         for line in response.split('\n') if '?' in line]
            return questions[:15]

    def agent_analyst(self, blueprint: str, questions: List[str], documents: List[Document], log_container, stream_container):
        """
        Evidence Analyst: Finds concrete proof of the graduate's skills in their code
        """
        context_parts = []
        seen_files = set()
        log_history = []

        def update_log(msg, log_type="info"):
            timestamp = time.strftime("%H:%M:%S")

            icons = {
                "info": "ℹ️",
                "search": "🔎",
                "found": "📄",
                "cached": "🔄",
                "warning": "⚠️",
                "success": "✅",
                "error": "❌"
            }
            icon = icons.get(log_type, "•")

            log_entry = f"[{timestamp}] {icon} {msg}"
            log_history.append(log_entry)

            display_logs = log_history[-20:]
            log_display = "\n".join(display_logs)

            if log_container:
                log_container.code(log_display, language="bash")

        # Evidence Collection
        total_q = len(questions)
        update_log("Starting skill evidence collection...", "success")

        for i, q in enumerate(questions):
            update_log(
                f"Examining skill area {i+1}/{total_q}: {q[:50]}...", "search")
            time.sleep(0.05)

            results = semantic_retrieve(documents, q, top_k=2)

            if not results:
                update_log(f"No code evidence for Q{i+1}", "warning")
                continue

            for doc in results:
                path = doc.meta_data['file_path']
                if path not in seen_files:
                    seen_files.add(path)
                    update_log(f"Found evidence in: {path}", "found")
                    context_parts.append(
                        f"<file path='{path}'>\n{doc.text[:2500]}\n</file>")
                else:
                    update_log(f"Additional evidence from: {path}", "cached")

        update_log(
            f"Evidence collection complete. Analyzed {len(seen_files)} files.", "success")

        full_context = "\n".join(context_parts)

        # Skill Analysis
        system = """You are a Portfolio Evidence Reasoning Model.

Your role is NOT to review code quality in isolation.
Your role is to evaluate the OVERALL PROJECT QUALITY and readiness for client delivery.

Process you MUST follow internally:
1. For each question, identify concrete portfolio signals.
2. Classify the signal as Strength, Concern, or Missing.
3. Base conclusions only on observable evidence.
4. Translate findings into client-facing readiness impact.

Output format for EACH question:

## Question
<question text>

Status: ✅ STRENGTH | ⚠️ CONCERN | ❌ MISSING

Portfolio Evidence:
- File / Area: <path or component>
- Observation: <what the project demonstrates>

Project Interpretation:
- What this says about project maturity and execution quality

Freelance Impact:
- What this means for delivering real client projects

Rules:
- No speculation.
- No assumptions beyond evidence.
- Missing evidence must be clearly labeled.
"""

        prompt = f"""TECHNICAL SKILLS PROFILE:
{blueprint}

ASSESSMENT QUESTIONS:
{json.dumps(questions, indent=2)}

EVIDENCE FROM PORTFOLIO:
{full_context}

Analyze the portfolio and answer each question with evidence. Focus on what this tells us about their ability to deliver for clients."""

        analysis = self.stream_llm(
            system,
            prompt,
            stream_container,
            label="👨‍⚖️ Analyzing portfolio quality and skill evidence...",
            model_override=self.reasoning_model,
            temperature=0.0
        )

        return analysis, seen_files

    def agent_biographer(self, project_reports: str, ui_container):
        """
        The Biographer (The Ghostwriter): Synthesizes all project reports into a compelling unified narrative 
        that reveals the candidate's engineering identity and value as a professional.

        This agent takes polished per-project reports from the Reporter and weaves them into a cohesive 
        professional profile that showcases consistent patterns, growth, and unique strengths across projects.
        """
        system = """You are a Senior Executive Recruiter synthesizing multiple project assessments into ONE compelling professional narrative.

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

        prompt = f"""Here are the synthesized reports from all projects:

{project_reports}

Your task: Read across these project reports and craft ONE compelling professional narrative that:
1. Reveals who this engineer is as a professional
2. Shows patterns and consistent strengths
3. Makes hiring managers confident about their hire
4. Provides honest, actionable guidance

Write like you're the executive recruiter recommending this candidate to your closest recruiting peer. Be genuine, specific, and decisive."""

        return self.stream_llm(
            system,
            prompt,
            ui_container,
            model_override=self.supported_model,
            label="✍️ Synthesizing professional narrative across projects...",
            temperature=0.3  # Slightly elevated for more creative, human prose
        )

    def agent_reporter(self, blueprint: str, evidence_report: str, ui_container):
        """
        Skill Reporter: Creates the final client-facing assessment report
        """
        system = """You are a Hiring Manager writing a Candidate Assessment Report for clients.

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
- Recommended courses or learning paths (mention specific skills like "Learn Docker", "Study REST API security", etc.)

# 🎯 BEST FIT FOR
What kind of CLIENT PROJECTS match their skills:
- Project types they're ready for
- Industries/domains they understand
- Team roles they can fill (solo dev, team member, specific role)

# 🚨 HIRING CONSIDERATIONS
What clients should KNOW before hiring:
- Will they need supervision? How much?
- Can they work independently?
- Timeline expectations (fast vs needs time)
- Any red flags or concerns?

Be honest, specific, and helpful."""

        prompt = f"""TECHNICAL SKILLS PROFILE:
{blueprint}

SKILL EVIDENCE REPORT:
{evidence_report}

Write the final client-facing Candidate Assessment Report. Remember: Clients need to decide if this candidate can deliver their project."""

        return self.stream_llm(
            system,
            prompt,
            ui_container,
            model_override=self.supported_model,
            label="📊 Generating client-facing assessment report...",
            temperature=0.05
        )

    def agent_encoder(self, biography: str, evidence: str, ui_container):
        """
        The Encoder (The Data Entry Clerk): Extracts structured JSON data from narrative assessments
        for database storage and client matching engine. Pure data extraction with zero creativity.
        """
        system = """You are a Data Extraction and Schema Validation Engine. Your sole purpose is to convert rich narrative data into perfectly formatted, machine-readable JSON that matches our candidate database schema exactly.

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

EXAMPLE OUTPUT (structure only - DO NOT copy values):
{"vetted_score": 78, "readiness_level": "guidance_needed", "tech_stack": ["python", "javascript", "postgresql"], ...}

Remember: You are a database administrator ensuring data quality. This data powers our matching engine and client decisions. Pristine data is more valuable than complete data."""

        prompt = f"""PROFESSIONAL NARRATIVE FROM BIOGRAPHER:
{biography}

DETAILED EVIDENCE AND ASSESSMENT:
{evidence}

Extract all candidate data into the JSON schema. Return ONLY the JSON object with no additional text."""

        response = self.stream_llm(
            system,
            prompt,
            ui_container,
            model_override=self.supported_model,
            label="🔢 Extracting structured candidate data...",
            temperature=0.0  # Deterministic - no creativity
        )

        # Parse and validate JSON
        try:
            # Remove any markdown code blocks if present (belt and suspenders)
            cleaned = re.sub(r"```json|```", "", response).strip()
            extracted_data = json.loads(cleaned)
            return extracted_data
        except json.JSONDecodeError:
            logger.error(f"JSON parsing failed. Response: {response}")
            # Return minimal valid structure if parsing fails
            return {
                "vetted_score": None,
                "readiness_level": "unknown",
                "tech_stack": [],
                "frameworks": [],
                "domains": [],
                "error": "JSON parsing failed",
                "raw_response": response[:500]
            }
