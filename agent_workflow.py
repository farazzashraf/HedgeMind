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
    except: return 0.0

def semantic_retrieve(documents: List[Document], query: str, top_k: int = 5) -> List[Document]:
    """Retrieve relevant documents using in-memory vectors"""
    try:
        embedder = get_embedder(embedder_type="google")
        query_vec = embedder(query)
        if hasattr(query_vec, 'data'): 
            query_vec = query_vec.data[0].embedding if hasattr(query_vec.data[0], 'embedding') else query_vec.data
        
        scored = []
        for doc in documents:
            if hasattr(doc, 'vector') and doc.vector:
                scored.append((doc, compute_similarity(query_vec, doc.vector)))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored[:top_k]]
    except Exception as e:
        logger.error(f"Retrieval error: {e}")
        return []

# --- SKILL SCORING SYSTEM ---

# def calculate_skill_score(analysis: Dict) -> int:
#     """
#     Calculate a skill score from 0-100 based on the analysis.
#     This is a simplified scoring system - enhance based on your criteria.
#     """
#     # This would be more sophisticated in production
#     # For now, return a placeholder that clients can see
#     return 85  # TODO: Implement actual scoring logic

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
            "max_tokens": 4096,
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
            stream = self._make_api_call(target_model, system_prompt, user_prompt, temperature)
            
        except Exception as e:
            # 🔴 FAILURE: Primary failed
            error_msg = str(e)
            print(f"⚠️ Primary model {target_model} failed: {error_msg}")
            
            # Check if we should try fallback (only if we were using the reasoning model)
            if target_model == self.reasoning_model:
                print(f"🔄 Switching to Fallback: {self.fallback_model}")
                if status_placeholder:
                    status_placeholder.warning(f"Primary AI busy. Switching to Mistral...")
                
                try:
                    # 🟢 ATTEMPT 2: Fallback Model (Mistral)
                    target_model = self.fallback_model
                    current_model_name = self.fallback_model
                    stream = self._make_api_call(target_model, system_prompt, user_prompt, temperature)
                except Exception as e2:
                    # Double Failure
                    logger.error(f"Fallback failed: {e2}")
                    if status_placeholder:
                        status_placeholder.error("❌ Both AI models failed. Please try again.")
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
                        status_placeholder.info(f"**{label}**\n*(Brain: {current_model_name})*\n\n{full_response}")
            
            if status_placeholder:
                status_placeholder.success(f"**{label}**\n\n{full_response}")
            return full_response
            
        except Exception as e:
            logger.error(f"Stream consumption error: {e}")
            return f"Error reading stream: {e}"

    # def stream_llm(self, system_prompt, user_prompt, status_placeholder, label="Thinking...", temperature=0.1, model_override=None):
    #     """Streams response to the UI in real-time with clean formatting"""
        
    #     target_model = model_override if model_override else self.model
        
    #     print(f"Using model: {target_model}")
        
    #     try:
    #         stream = self.client.chat.completions.create(
    #             messages=[
    #                 {"role": "system", "content": system_prompt},
    #                 {"role": "user", "content": user_prompt}
    #             ],
    #             model=target_model,
    #             temperature=temperature,
    #             seed=42,
    #             stream=True,
    #             # max_tokens=4096
    #         )
            
    #         full_response = ""
    #         for chunk in stream:
    #             content = chunk.choices[0].delta.content
    #             if content:
    #                 full_response += content
    #                 if status_placeholder:
    #                     status_placeholder.info(f"**{label}**\n\n{full_response}")
            
    #         if status_placeholder:
    #             status_placeholder.success(f"**{label}**\n\n{full_response}")
    #         return full_response
            
        # except Exception as e:
        #     logger.error(f"Stream error: {e}")
        #     if status_placeholder:
        #         status_placeholder.error(f"⚠️ Stream Error: {e}")
        #     return f"⚠️ Stream Error: {e}"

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
            questions = [line.strip('- ').strip() for line in response.split('\n') if '?' in line]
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
            update_log(f"Examining skill area {i+1}/{total_q}: {q[:50]}...", "search")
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
                    context_parts.append(f"<file path='{path}'>\n{doc.text[:2500]}\n</file>")
                else:
                    update_log(f"Additional evidence from: {path}", "cached")
        
        update_log(f"Evidence collection complete. Analyzed {len(seen_files)} files.", "success")
        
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