import time
import logging
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from .state import ProjectAnalysisState
from .utils import qdrant_retrieve

logger = logging.getLogger(__name__)

def investigator_node(self, state: ProjectAnalysisState) -> ProjectAnalysisState:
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
        
        import json
        import re
        content = question_response.content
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

    state.metadata["interview_questions"] = phase_results["interview_questions"]
    state.metadata["authenticity_raw"] = phase_results["authenticity"]
    state.metadata["red_flags_raw"] = phase_results["red_flags"]

    duration = time.time() - start_time
    total_searches = len(search_log)
    successful = sum(1 for s in search_log if s["found"])

    logger.info(f"✅ Investigator v2 complete in {duration:.2f}s")
    logger.info(f"   📊 {total_searches} total searches | {successful} found results")
    logger.info(f"   📋 {len(phase_results['interview_questions'])} interview questions generated")
    logger.info(f"   🔍 Phases: authenticity ✓ | decisions ✓ | depth ✓ | red_flags ✓ | questions ✓")

    return state
