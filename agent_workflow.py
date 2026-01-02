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
        
        self.supported_models = "openai/gpt-oss-120b"

    def stream_llm(self, system_prompt, user_prompt, status_placeholder, label="Thinking...", temperature=0.1, model_override=None):
        """Streams response to the UI in real-time with clean formatting"""
        
        target_model = model_override if model_override else self.model
        
        print(f"Using model: {target_model}")
        
        try:
            stream = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=target_model,
                temperature=temperature,
                seed=42,
                stream=True,
                max_tokens=4096
            )
            
            full_response = ""
            for chunk in stream:
                content = chunk.choices[0].delta.content
                if content:
                    full_response += content
                    if status_placeholder:
                        status_placeholder.info(f"**{label}**\n\n{full_response}")
            
            if status_placeholder:
                status_placeholder.success(f"**{label}**\n\n{full_response}")
            return full_response
            
        except Exception as e:
            logger.error(f"Stream error: {e}")
            if status_placeholder:
                status_placeholder.error(f"⚠️ Stream Error: {e}")
            return f"⚠️ Stream Error: {e}"

    # --- AGENT METHODS (REPURPOSED FOR SKILL ASSESSMENT) ---

    def agent_architect(self, file_tree: str, config_files: str, readme: str, ui_container):
        """
        Portfolio Architect: Analyzes the graduate's project to understand their technical capabilities
        """
        system = """You are a Senior Technical Recruiter and Portfolio Analyst for a freelance talent platform.

Your goal: Analyze this graduate's portfolio project to assess their technical skills and readiness for freelance work.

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

Be objective and constructive. This will help clients decide if this graduate fits their needs."""
        
        prompt = f"""PORTFOLIO PROJECT STRUCTURE:
{file_tree}

CONFIGURATION FILES:
{config_files}

PROJECT README:
{readme[:5000]}

Analyze this graduate's portfolio project and create their Technical Skills Profile."""
        
        return self.stream_llm(system, prompt, ui_container, label="🏗️ Analyzing portfolio project...")

    def agent_detective(self, blueprint: str, ui_container):
        """
        Skill Detective: Generates targeted questions to assess the graduate's capabilities
        """
        system = """You are a Technical Interviewer assessing a graduate's freelance readiness.

Based on their portfolio project analysis, generate questions that needed to evaluate:

1. **Code Quality** (3-4 questions):
   - Error handling, validation, edge cases
   - Code organization and maintainability
   - Best practices and design patterns

2. **Technical Depth** (3-4 questions):
   - Understanding of chosen frameworks/libraries
   - Database design and optimization
   - API design and security

3. **Professional Skills** (3-4 questions):
   - Testing and quality assurance
   - Documentation and code comments
   - Version control and collaboration
   - Deployment and production readiness

4. **Problem-Solving** (2-3 questions):
   - How they handle complex requirements
   - Scalability considerations
   - Performance optimization

Return ONLY a JSON array of question strings. No markdown, no explanations.
Example: ["How does this project handle authentication errors?", "What testing approach was used?"]"""
        
        prompt = f"""TECHNICAL SKILLS PROFILE:
{blueprint}

Generate questions to assess this graduate's skill level and freelance readiness.
Return ONLY a JSON array of strings."""
        
        response = self.stream_llm(
            system, 
            prompt, 
            ui_container, 
            label="🕵️ Generating skill assessment questions...", 
            temperature=0.0,
            model_override=self.supported_models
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
        system = """You are a Reviewer evaluating a graduate's portfolio for client-facing work.

Your job: Answer the assessment questions with CONCRETE EVIDENCE from their portfolio.

For each question, provide:
1. ✅ STRENGTH or ⚠️ CONCERN or ❌ MISSING
2. Evidence from the portfolio (cite file names and show examples)
3. Brief explanation of what this means for their skill level
4. Impact on freelance readiness (Can they handle client projects?)

Be honest but constructive. If something is missing, note it as a learning opportunity.
Format as a "Skill Evidence Report" with clear sections."""
        
        prompt = f"""TECHNICAL SKILLS PROFILE:
{blueprint}

ASSESSMENT QUESTIONS:
{json.dumps(questions, indent=2)}

EVIDENCE FROM PORTFOLIO:
{full_context[:20000]}

Analyze the portfolio and answer each question with evidence. Focus on what this tells us about their ability to deliver for clients."""
        
        analysis = self.stream_llm(
            system, 
            prompt, 
            stream_container, 
            label="👨‍⚖️ Analyzing portfolio quality and skill evidence..."
        )
        
        return analysis, seen_files

    def agent_reporter(self, blueprint: str, evidence_report: str, ui_container):
        """
        Skill Reporter: Creates the final client-facing assessment report
        """
        system = """You are a Hiring Manager writing a Candidate Assessment Report for clients.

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

Write the final client-facing Candidate Assessment Report. Remember: Clients need to decide if this graduate can deliver their project."""
        
        return self.stream_llm(
            system, 
            prompt, 
            ui_container, 
            model_override=self.supported_models,
            label="📊 Generating client-facing assessment report..."
        )